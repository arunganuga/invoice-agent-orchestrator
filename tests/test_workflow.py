import os
import unittest
from unittest.mock import MagicMock, patch

os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
os.environ.setdefault("DATABASE_URL", "postgresql://user:pass@localhost:5432/test")

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import api
from src.config import Settings, load_settings
from src.container import AppContainer
from src.domain import Decision, WorkflowStatus
from src.graph import (
    GraphDeps,
    build_graph,
    route_after_extract,
    route_after_human_review,
    route_after_validation,
)
from src.nodes import pay_node, validate_node
from src.prompts import EXTRACTION_RETRY_HINT, build_extraction_messages
from src.schemas import AuditResult, ExtractedInvoice, LineItem, PurchaseOrder
from src.state import ExtractedInvoiceDict, new_invoice_state


class FakeExtractor:
    def __init__(self, result: ExtractedInvoice) -> None:
        self.result = result
        self.calls: list[tuple[str, int]] = []

    def extract(self, raw_text: str, attempt: int) -> ExtractedInvoice:
        self.calls.append((raw_text, attempt))
        return self.result


class FakeAuditor:
    def __init__(self, result: AuditResult) -> None:
        self.result = result
        self.calls: list[tuple[ExtractedInvoiceDict, PurchaseOrder | None, list[str]]] = []

    def audit(
        self,
        invoice: ExtractedInvoiceDict,
        po_record: PurchaseOrder | None,
        clauses: list[str],
    ) -> AuditResult:
        self.calls.append((invoice, po_record, clauses))
        return self.result


class FakePORepo:
    def __init__(self, records: dict[str, PurchaseOrder] | None = None) -> None:
        self._records = records or {}

    def get(self, po_number: str | None) -> PurchaseOrder | None:
        return self._records.get(po_number) if po_number else None


class FakeContractSearch:
    def __init__(self, clauses: list[str] | None = None) -> None:
        self._clauses = clauses or ["Standard pricing is $350.00/unit."]

    def search(self, vendor_id: str, query: str, top_k: int) -> list[str]:
        return self._clauses[:top_k]


class FakePaymentLock:
    def __init__(self, *, allow: bool = True) -> None:
        self._allow = allow
        self.locked_keys: set[str] = set()

    def acquire(self, idempotency_key: str) -> bool:
        if not self._allow or idempotency_key in self.locked_keys:
            return False
        self.locked_keys.add(idempotency_key)
        return True


def make_fake_graph_deps(
    *,
    po: PurchaseOrder | None = None,
    allow_lock: bool = True,
    extracted: ExtractedInvoice | None = None,
    audit: AuditResult | None = None,
) -> tuple[GraphDeps, FakePaymentLock]:
    default_po = po or PurchaseOrder(
        po_number="PO-9002",
        vendor_id="VEND-101",
        max_amount=8000.0,
        status="OPEN",
    )
    lock = FakePaymentLock(allow=allow_lock)
    deps = GraphDeps(
        extractor=FakeExtractor(
            extracted
            or ExtractedInvoice(
                vendor_id="VEND-101",
                po_number="PO-9002",
                line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
                total=3500.0,
            )
        ),
        auditor=FakeAuditor(audit or AuditResult(contract_compliant=True, discrepancies=[])),
        po_repo=FakePORepo({default_po.po_number: default_po}),
        contract_search=FakeContractSearch(),
        payment_lock=lock,
    )
    return deps, lock


class TestPrompts(unittest.TestCase):
    def test_extraction_messages_add_retry_hint_only_after_first_attempt(self):
        first = build_extraction_messages("raw invoice", attempt=1)
        second = build_extraction_messages("raw invoice", attempt=2)
        self.assertNotIn(EXTRACTION_RETRY_HINT, first[0][1])
        self.assertIn(EXTRACTION_RETRY_HINT, second[0][1])
        self.assertIn("<raw_invoice>", first[1][1])


class TestRouters(unittest.TestCase):
    def test_route_after_extract(self):
        self.assertEqual(
            route_after_extract({"extracted_data": {"po_number": "PO-1"}, "retry_count": 1}),
            ["audit", "risk"],
        )
        self.assertEqual(
            route_after_extract({"extracted_data": {"po_number": None}, "retry_count": 1}, max_retries=2),
            ["extract"],
        )
        self.assertEqual(
            route_after_extract({"extracted_data": {"po_number": None}, "retry_count": 2}, max_retries=2),
            "validate",
        )

    def test_route_after_validation(self):
        self.assertEqual(route_after_validation({"status": WorkflowStatus.APPROVED}), "pay")
        self.assertEqual(route_after_validation({"status": WorkflowStatus.ESCALATE}), "escalate")

    def test_route_after_human_review(self):
        self.assertEqual(route_after_human_review({"status": WorkflowStatus.HUMAN_APPROVED}), "pay")
        self.assertEqual(route_after_human_review({"status": WorkflowStatus.REJECTED}), "end")


class TestNodesAndGraph(unittest.TestCase):
    def test_validate_node_handles_missing_extracted_data(self):
        out = validate_node(
            {"run_id": "r1", "extracted_data": None, "audit_result": None},
            max_risk_score=20,
            max_total=10000.0,
        )
        self.assertEqual(out["status"], WorkflowStatus.ESCALATE)

    def test_validate_node_approves_valid_invoice(self):
        state = {
            "thread_id": "t-2",
            "run_id": "r2",
            "extracted_data": {"po_number": "PO-1", "total": 3500.0},
            "audit_result": {"contract_compliant": True, "discrepancies": []},
            "risk_result": {"risk_score": 12, "flags": []},
        }
        out = validate_node(state, max_risk_score=20, max_total=10000.0)
        self.assertEqual(out["status"], WorkflowStatus.APPROVED)

    def test_pay_node_blocks_duplicate(self):
        lock = FakePaymentLock(allow=False)
        state = {
            "thread_id": "t-dup",
            "run_id": "dup-1",
            "extracted_data": {"vendor_id": "VEND-101", "total": 100.0},
        }
        out = pay_node(state, payment_lock=lock)
        self.assertEqual(out["status"], WorkflowStatus.DUPLICATE_BLOCKED)

    def test_graph_auto_approve_flow(self):
        deps, lock = make_fake_graph_deps()
        graph = build_graph(deps, checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": "t-auto"}}
        initial = new_invoice_state("t-auto", "Invoice for VEND-101 PO-9002 $3500")
        self.assertEqual(initial["thread_id"], "t-auto")
        self.assertNotEqual(initial["run_id"], initial["thread_id"])
        result = graph.invoke(initial, config=config)
        self.assertEqual(result["status"], WorkflowStatus.PAID)
        self.assertIn("t-auto", lock.locked_keys)

    def test_graph_escalate_interrupt_and_resume(self):
        deps, lock = make_fake_graph_deps(
            audit=AuditResult(contract_compliant=False, discrepancies=["Rush surcharge exceeds $500 cap"])
        )
        graph = build_graph(deps, checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": "t-hitl"}}
        graph.invoke(
            new_invoice_state("t-hitl", "Invoice with rush surcharge"),
            config=config,
        )
        snap = graph.get_state(config)
        self.assertTrue(bool(snap.next))
        self.assertEqual(snap.tasks[0].interrupts[0].value["discrepancies"], ["Rush surcharge exceeds $500 cap"])

        resumed = graph.invoke(Command(resume=Decision.APPROVE.value), config=config)
        self.assertEqual(resumed["status"], WorkflowStatus.PAID)
        self.assertIn("t-hitl", lock.locked_keys)


class TestApiEndpoints(unittest.TestCase):
    def setUp(self):
        settings = Settings(database_url="postgresql://user:pass@localhost:5432/test")
        deps, _ = make_fake_graph_deps()

        cursor = MagicMock()
        cursor.fetchone.return_value = None
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        db_pool = MagicMock()
        db_pool.connection.return_value.__enter__.return_value = conn

        redis_client = MagicMock()
        redis_client.ping.return_value = True

        self.container = AppContainer(
            settings=settings,
            db_pool=db_pool,
            redis=redis_client,
            graph_deps=deps,
        )
        api.app.dependency_overrides[api.get_container] = lambda: self.container
        api.app.dependency_overrides[api.get_checkpointer] = lambda: MagicMock()
        api.app.dependency_overrides[api.get_graph] = lambda: MagicMock()
        self.client = TestClient(api.app, raise_server_exceptions=False)

    def tearDown(self):
        api.app.dependency_overrides.clear()

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"status": "ok"})

    def test_ready_ok(self):
        self.container.db_pool.connection.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value.fetchone.return_value = (1,)
        r = self.client.get("/ready")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ready")

    def test_get_missing_thread_returns_404(self):
        r = self.client.get("/threads/does-not-exist")
        self.assertEqual(r.status_code, 404)

    def test_resume_invalid_decision_returns_422(self):
        r = self.client.post("/threads/t-1/resume", json={"decision": "maybe"})
        self.assertEqual(r.status_code, 422)

    def test_run_exceeding_max_invoice_chars_returns_422(self):
        self.container.settings.max_invoice_chars = 10
        r = self.client.post("/threads/t-1/run", json={"raw_invoice_text": "x" * 11})
        self.assertEqual(r.status_code, 422)


class TestSettings(unittest.TestCase):
    def test_parses_comma_separated_cors_and_env_types(self):
        env = {
            "DATABASE_URL": "postgresql://user:pass@localhost:5432/test",
            "CORS_ORIGINS": "http://localhost:5173, https://app.example.com",
            "LOG_LEVEL": "debug",
            "LLM_TIMEOUT_SECONDS": "30",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = load_settings()
        self.assertEqual(cfg.cors_origins, ["http://localhost:5173", "https://app.example.com"])
        self.assertEqual(cfg.log_level, "DEBUG")
        self.assertEqual(cfg.llm_timeout_seconds, 30)

    def test_invalid_int_env_raises_runtime_error(self):
        env = {
            "DATABASE_URL": "postgresql://user:pass@localhost:5432/test",
            "LLM_TIMEOUT_SECONDS": "not-a-number",
        }
        with patch.dict(os.environ, env, clear=False):
            with self.assertRaises(RuntimeError):
                load_settings()


if __name__ == "__main__":
    unittest.main()
