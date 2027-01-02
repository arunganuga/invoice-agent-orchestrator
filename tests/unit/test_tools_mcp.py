from contextlib import asynccontextmanager
from hashlib import sha256
import time

import httpx2
from langgraph.checkpoint.memory import MemorySaver
import pytest

from src.adapters.mcp_client import (
    MCPContractSearch,
    MCPPurchaseOrderRepository,
    MCPStreamableHTTPTransport,
)
from src.core.config import Settings
from src.core.errors import ToolAuthorizationError, ToolTimeoutError
from src.domain.enums import WorkflowStatus
from src.domain.schemas import PurchaseOrder
from src.mcp_server import create_mcp_server
from src.tools import (
    InProcessToolTransport,
    ToolCallRecord,
    ToolGateway,
    ToolRegistry,
    ToolRiskTier,
    ToolSpec,
    build_default_tool_registry,
)
from src.workflow.graph import build_graph
from src.workflow.state import new_invoice_state
from tests.fakes import (
    FakeContractSearch,
    FakePORepo,
    FakeThreadRepository,
    make_fake_graph_deps,
)


def test_tool_registry_scoping_and_validation():
    registry = build_default_tool_registry()
    all_names = {s.name for s in registry.list_all()}
    assert all_names == {
        "check_duplicate_invoice",
        "execute_payment",
        "get_vendor_payment_history",
        "lookup_purchase_order",
        "search_vendor_contracts",
    }

    contract_tools = {s.name for s in registry.list_for_agent("contract_investigator")}
    assert contract_tools == {"lookup_purchase_order", "search_vendor_contracts"}

    risk_tools = {s.name for s in registry.list_for_agent("fraud_risk_agent")}
    assert risk_tools == {"check_duplicate_invoice", "get_vendor_payment_history"}

    # Autonomous investigation agents must never see mutating payment tools
    assert registry.is_allowed("execute_payment", "contract_investigator") is False
    assert registry.is_allowed("execute_payment", "fraud_risk_agent") is False
    assert registry.is_allowed("execute_payment", "settlement_agent") is True

    with pytest.raises(ValueError, match="already registered"):
        registry.register(registry.get("lookup_purchase_order"))

    # Coexisting versions: register 2.0.0 as new default alongside deprecated 1.0.0
    v1_deprecated = ToolSpec(
        name="lookup_purchase_order",
        version="0.9.0",
        description="Legacy PO lookup",
        input_schema={"type": "object"},
        allowed_agents=frozenset({"contract_investigator"}),
        deprecated=True,
    )
    registry.register(v1_deprecated, set_default=False)
    v2 = ToolSpec(
        name="lookup_purchase_order",
        version="2.0.0",
        description="PO lookup v2",
        input_schema={"type": "object"},
        allowed_agents=frozenset({"contract_investigator", "audit_node"}),
    )
    registry.register(v2, set_default=True)

    assert registry.get("lookup_purchase_order").version == "2.0.0"
    assert registry.get("lookup_purchase_order", version="1.0.0").version == "1.0.0"
    assert registry.get("lookup_purchase_order", version="0.9.0").deprecated is True
    assert len(registry.list_all(include_all_versions=False)) == 5
    assert len(registry.list_all(include_all_versions=True)) == 7

    # list_for_agent always yields at most 1 version per tool name (pinned or default)
    pinned = registry.list_for_agent(
        "contract_investigator",
        pinned_versions={"lookup_purchase_order": "1.0.0"},
    )
    by_name = {s.name: s.version for s in pinned}
    assert by_name == {"lookup_purchase_order": "1.0.0", "search_vendor_contracts": "1.0.0"}

    unpinned = registry.list_for_agent("contract_investigator")
    assert {s.name: s.version for s in unpinned} == {
        "lookup_purchase_order": "2.0.0",
        "search_vendor_contracts": "1.0.0",
    }

    with pytest.raises(ValueError, match="timeout_seconds must be > 0"):
        ToolRegistry(
            [
                ToolSpec(
                    name="bad_timeout",
                    version="1.0.0",
                    description="bad",
                    input_schema={},
                    timeout_seconds=0,
                )
            ]
        )


def test_tool_gateway_enforces_rbac_approval_timeout_and_records_calls():
    registry = build_default_tool_registry()
    registry.register(
        ToolSpec(
            name="slow_tool",
            version="1.0.0",
            description="Sleeps past timeout",
            input_schema={},
            risk_tier=ToolRiskTier.READ_ONLY,
            allowed_agents=frozenset({"contract_investigator"}),
            timeout_seconds=0.05,
        )
    )

    transport = InProcessToolTransport(
        {
            "lookup_purchase_order": lambda po_number: {"po_number": po_number, "status": "OPEN"},
            "execute_payment": lambda idempotency_key, vendor_id, total: {"paid": True, "key": idempotency_key},
            "slow_tool": lambda: time.sleep(0.25),
        }
    )
    records: list[ToolCallRecord] = []
    gateway = ToolGateway(registry=registry, transport=transport, recorder=records)

    # 1. Authorized read-only call succeeds & records
    po = gateway.invoke(
        "lookup_purchase_order",
        {"po_number": "PO-9002"},
        agent_role="contract_investigator",
    )
    assert po["po_number"] == "PO-9002"
    assert len(records) == 1
    assert records[0].tool_name == "lookup_purchase_order"
    assert records[0].error is None

    # 2. Unregistered tool -> denied
    with pytest.raises(ToolAuthorizationError, match="not registered"):
        gateway.invoke("drop_table", {}, agent_role="supervisor")

    # 3. Unauthorized agent -> denied
    with pytest.raises(ToolAuthorizationError, match="not authorized"):
        gateway.invoke("execute_payment", {"idempotency_key": "k", "vendor_id": "V", "total": 10}, agent_role="fraud_risk_agent")

    # 4. Mutating tool without approval_token -> denied; with approval_token -> allowed
    with pytest.raises(ToolAuthorizationError, match="approval_token"):
        gateway.invoke(
            "execute_payment",
            {"idempotency_key": "k1", "vendor_id": "VEND-101", "total": 3500.0},
            agent_role="settlement_agent",
        )

    paid = gateway.invoke(
        "execute_payment",
        {"idempotency_key": "k1", "vendor_id": "VEND-101", "total": 3500.0},
        agent_role="settlement_agent",
        approval_token="policy-gate:approved",
    )
    assert paid == {"paid": True, "key": "k1"}
    assert records[-1].approved is True

    # 5. Timeout enforced
    with pytest.raises(ToolTimeoutError, match="timed out"):
        gateway.invoke("slow_tool", {}, agent_role="contract_investigator")
    assert "Timed out" in (records[-1].error or "")


def test_mcp_streamable_http_server_and_client_end_to_end():
    # Seed a completed PAID thread into FakeThreadRepository + MemorySaver for history/duplicate tools
    deps, _ = make_fake_graph_deps()
    cp = MemorySaver()
    graph = build_graph(deps, checkpointer=cp)
    raw_invoice = "Invoice VEND-101 PO-9002 10x Racks @ $350 = $3,500.00"
    graph.invoke(
        new_invoice_state(thread_id="thread-paid-1", raw_invoice_text=raw_invoice),
        config={"configurable": {"thread_id": "thread-paid-1"}},
    )
    thread_repo = FakeThreadRepository()
    thread_repo.create("thread-paid-1", "Paid Invoice", WorkflowStatus.PAID)

    po_repo = FakePORepo(
        {
            "PO-9002": PurchaseOrder(
                po_number="PO-9002",
                vendor_id="VEND-101",
                max_amount=8000.0,
                status="OPEN",
            )
        }
    )
    contract_search = FakeContractSearch(
        ["Standard pricing for Cloud Server Racks is $350.00 per unit."]
    )

    # Connect real MCPStreamableHTTPTransport to the real MCPServer ASGI app in-memory (no sockets!)
    # Each stateless test call creates a fresh session_manager lifespan mirroring uvicorn.
    @asynccontextmanager
    async def _asgi_client():
        server = create_mcp_server(
            po_repo=po_repo,
            contract_search=contract_search,
            thread_repo=thread_repo,
            checkpointer=cp,
        )
        asgi_app = server.streamable_http_app(
            streamable_http_path="/mcp",
            stateless_http=True,
            json_response=True,
        )
        async with server.session_manager.run():
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=asgi_app),
                base_url="http://127.0.0.1:8001",
            ) as client:
                yield client

    transport = MCPStreamableHTTPTransport(
        "http://127.0.0.1:8001/mcp",
        http_client_factory=_asgi_client,
    )

    tools = transport.list_tools()
    tool_names = {t["name"] for t in tools}
    assert tool_names == {
        "lookup_purchase_order",
        "search_vendor_contracts",
        "get_vendor_payment_history",
        "check_duplicate_invoice",
    }

    records: list[ToolCallRecord] = []
    gateway = ToolGateway(
        registry=build_default_tool_registry(),
        transport=transport,
        recorder=records,
    )

    # Test Hexagonal adapters over live MCP Streamable HTTP
    mcp_po = MCPPurchaseOrderRepository(gateway)
    found = mcp_po.get("PO-9002")
    assert found is not None
    assert found.vendor_id == "VEND-101"
    assert found.max_amount == 8000.0
    assert mcp_po.get("PO-MISSING") is None

    mcp_search = MCPContractSearch(gateway)
    clauses = mcp_search.search("VEND-101", "Cloud Server Racks", top_k=2)
    assert clauses == ["Standard pricing for Cloud Server Racks is $350.00 per unit."]

    # Test risk/fraud MCP tools through ToolGateway
    history = gateway.invoke(
        "get_vendor_payment_history",
        {"vendor_id": "VEND-101", "limit": 5},
        agent_role="fraud_risk_agent",
    )
    assert len(history) == 1
    assert history[0]["thread_id"] == "thread-paid-1"
    assert history[0]["total"] == 3500.0

    dup_by_po = gateway.invoke(
        "check_duplicate_invoice",
        {"vendor_id": "VEND-101", "total": 3500.0, "po_number": "PO-9002"},
        agent_role="fraud_risk_agent",
    )
    assert dup_by_po["is_duplicate"] is True
    assert "thread-paid-1" in dup_by_po["matching_thread_ids"]

    dup_by_hash = gateway.invoke(
        "check_duplicate_invoice",
        {
            "vendor_id": "VEND-101",
            "total": 999.0,
            "content_sha256": sha256(raw_invoice.encode("utf-8")).hexdigest(),
        },
        agent_role="fraud_risk_agent",
    )
    assert dup_by_hash["is_duplicate"] is True
    assert len(records) == 6


def test_settings_orchestration_mode_and_mcp_fields():
    cfg = Settings(
        database_url="postgresql://u:p@localhost:5432/db",
        orchestration_mode="multi_agent",
        use_mcp_tools=True,
        mcp_server_url="http://127.0.0.1:8001/mcp",
    )
    assert cfg.orchestration_mode == "multi_agent"
    assert cfg.use_mcp_tools is True
    assert cfg.mcp_server_url == "http://127.0.0.1:8001/mcp"
