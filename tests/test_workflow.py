import os
import unittest
from unittest.mock import MagicMock

os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import api
from src.config import Settings
from src.graph import (
    build_graph,
    route_after_extract,
    route_after_human_review,
    route_after_validation,
)
from src.nodes import pay_node, validate_node
from src.resources import AppResources
from src.schemas import AuditResult, ExtractedInvoice, LineItem


def make_mock_resources(
    *,
    po_row=("PO-9002", "VEND-101", 8000.0, "OPEN"),
    lock_acquired: bool = True,
    extracted: ExtractedInvoice | None = None,
    audit: AuditResult | None = None,
) -> AppResources:
    settings = Settings(database_url="postgresql://user:pass@localhost:5432/test")

    cursor = MagicMock()
    cursor.fetchone.return_value = po_row
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cursor
    db_pool = MagicMock()
    db_pool.connection.return_value.__enter__.return_value = conn

    redis_client = MagicMock()
    redis_client.set.return_value = lock_acquired
    redis_client.ping.return_value = True

    pinecone_index = MagicMock()
    pinecone_index.query.return_value = {
        "matches": [{"metadata": {"text": "Standard pricing is $350.00/unit."}}]
    }

    embeddings = MagicMock()
    embeddings.embed_query.return_value = [0.1, 0.2, 0.3]

    extractor_llm = MagicMock()
    extractor_llm.invoke.return_value = extracted or ExtractedInvoice(
        vendor_id="VEND-101",
        po_number="PO-9002",
        line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
        total=3500.0,
    )

    auditor_llm = MagicMock()
    auditor_llm.invoke.return_value = audit or AuditResult(po_match=True, discrepancies=[])

    return AppResources(
        settings=settings,
        db_pool=db_pool,
        redis=redis_client,
        pinecone_index=pinecone_index,
        embeddings=embeddings,
        extractor_llm=extractor_llm,
        auditor_llm=auditor_llm,
    )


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
        self.assertEqual(route_after_validation({"status": "APPROVED"}), "pay")
        self.assertEqual(route_after_validation({"status": "ESCALATE"}), "escalate")

    def test_route_after_human_review(self):
        self.assertEqual(route_after_human_review({"status": "HUMAN_APPROVED"}), "pay")
        self.assertEqual(route_after_human_review({"status": "REJECTED"}), "end")


class TestNodesAndGraph(unittest.TestCase):
    def test_validate_node_handles_missing_extracted_data(self):
        res = make_mock_resources()
        out = validate_node({"run_id": "r1", "extracted_data": None, "audit_result": None}, res)
        self.assertEqual(out["status"], "ESCALATE")

    def test_validate_node_approves_valid_invoice(self):
        res = make_mock_resources()
        state = {
            "run_id": "r2",
            "extracted_data": {"po_number": "PO-1", "total": 3500.0},
            "audit_result": {"po_match": True, "discrepancies": []},
            "risk_result": {"risk_score": 12, "flags": []},
        }
        out = validate_node(state, res)
        self.assertEqual(out["status"], "APPROVED")

    def test_pay_node_blocks_duplicate(self):
        res = make_mock_resources(lock_acquired=False)
        state = {"run_id": "dup-1", "extracted_data": {"vendor_id": "VEND-101", "total": 100.0}}
        out = pay_node(state, res)
        self.assertEqual(out["status"], "DUPLICATE_BLOCKED")

    def test_graph_auto_approve_flow(self):
        res = make_mock_resources()
        graph = build_graph(res, checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": "t-auto"}}
        result = graph.invoke(
            {
                "run_id": "t-auto",
                "raw_invoice_text": "Invoice for VEND-101 PO-9002 $3500",
                "extracted_data": None,
                "audit_result": None,
                "risk_result": None,
                "status": "NEW",
                "escalation_reason": None,
                "retry_count": 0,
            },
            config=config,
        )
        self.assertEqual(result["status"], "PAID")

    def test_graph_escalate_interrupt_and_resume(self):
        res = make_mock_resources(
            audit=AuditResult(po_match=False, discrepancies=["Rush surcharge exceeds $500 cap"])
        )
        graph = build_graph(res, checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": "t-hitl"}}
        graph.invoke(
            {
                "run_id": "t-hitl",
                "raw_invoice_text": "Invoice with rush surcharge",
                "extracted_data": None,
                "audit_result": None,
                "risk_result": None,
                "status": "NEW",
                "escalation_reason": None,
                "retry_count": 0,
            },
            config=config,
        )
        snap = graph.get_state(config)
        self.assertTrue(bool(snap.next))
        self.assertEqual(snap.tasks[0].interrupts[0].value["discrepancies"], ["Rush surcharge exceeds $500 cap"])

        resumed = graph.invoke(Command(resume="approve"), config=config)
        self.assertEqual(resumed["status"], "PAID")


class TestApiEndpoints(unittest.TestCase):
    def setUp(self):
        self.res = make_mock_resources(po_row=None)
        api.app.dependency_overrides[api.get_resources] = lambda: self.res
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
        self.res.db_pool.connection.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value.fetchone.return_value = (1,)
        r = self.client.get("/ready")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ready")

    def test_get_missing_thread_returns_404(self):
        r = self.client.get("/threads/does-not-exist")
        self.assertEqual(r.status_code, 404)

    def test_resume_invalid_decision_returns_422(self):
        r = self.client.post("/threads/t-1/resume", json={"decision": "maybe"})
        self.assertEqual(r.status_code, 422)


if __name__ == "__main__":
    unittest.main()
