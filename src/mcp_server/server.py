from __future__ import annotations

from hashlib import sha256
from typing import Any

from mcp.server.mcpserver import MCPServer

from src.domain.ports import ContractSearch, PurchaseOrderRepository
from src.repositories.threads import ThreadRepository


def _load_thread_state(checkpointer: Any | None, thread_id: str) -> dict[str, Any]:
    if checkpointer is None:
        return {}
    try:
        tup = checkpointer.get_tuple({"configurable": {"thread_id": thread_id}})
        if tup is None:
            return {}
        return tup.checkpoint.get("channel_values") or {}
    except Exception:
        return {}


def create_mcp_server(
    *,
    po_repo: PurchaseOrderRepository,
    contract_search: ContractSearch,
    thread_repo: ThreadRepository | None = None,
    checkpointer: Any | None = None,
) -> MCPServer:
    """Creates the invoice-erp-tools MCPServer exposing read-only ERP, contract, and risk tools."""
    mcp = MCPServer(
        name="invoice-erp-tools",
        title="Invoice Agent ERP & Contract Tools",
        description="Read-only MCP tool server for PO lookup, vendor contract RAG, payment history, and duplicate checks.",
        version="1.0.0",
    )

    @mcp.tool()
    def lookup_purchase_order(po_number: str) -> dict[str, Any] | None:
        """Fetch a Purchase Order record from ERP PostgreSQL by PO number."""
        po = po_repo.get(po_number)
        return po.model_dump() if po is not None else None

    @mcp.tool()
    def search_vendor_contracts(vendor_id: str, query: str, top_k: int = 2) -> list[str]:
        """Semantically search vendor contract clauses in Pinecone."""
        return contract_search.search(vendor_id, query, top_k)

    @mcp.tool()
    def get_vendor_payment_history(vendor_id: str, limit: int = 10) -> list[dict[str, Any]]:
        """Return recent invoice threads and totals for a vendor to support anomaly detection."""
        if thread_repo is None:
            return []
        target = vendor_id.strip().upper()
        history: list[dict[str, Any]] = []
        for record in thread_repo.list_all():
            if len(history) >= max(1, min(limit, 50)):
                break
            state = _load_thread_state(checkpointer, record.thread_id)
            extracted = state.get("extracted_data") or {}
            rec_vendor = str(extracted.get("vendor_id") or "").strip().upper()
            if rec_vendor != target:
                continue
            history.append(
                {
                    "thread_id": record.thread_id,
                    "title": record.title,
                    "status": record.status,
                    "po_number": extracted.get("po_number"),
                    "total": extracted.get("total"),
                    "created_at": record.created_at.isoformat(),
                }
            )
        return history

    @mcp.tool()
    def check_duplicate_invoice(
        vendor_id: str,
        total: float,
        po_number: str | None = None,
        content_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Check recent processed threads for duplicate invoice submissions."""
        if thread_repo is None:
            return {"is_duplicate": False, "matching_thread_ids": [], "reason": None}

        target_vendor = vendor_id.strip().upper()
        target_po = po_number.strip().upper() if po_number else None
        matches: list[str] = []
        reasons: list[str] = []

        for record in thread_repo.list_all():
            if record.status not in ("PAID", "AWAITING_REVIEW", "HUMAN_APPROVED"):
                continue
            state = _load_thread_state(checkpointer, record.thread_id)
            extracted = state.get("extracted_data") or {}
            rec_vendor = str(extracted.get("vendor_id") or "").strip().upper()
            if rec_vendor != target_vendor:
                continue

            raw_text = state.get("raw_invoice_text")
            if content_sha256 and isinstance(raw_text, str):
                if sha256(raw_text.encode("utf-8")).hexdigest() == content_sha256:
                    matches.append(record.thread_id)
                    reasons.append(f"exact raw invoice hash match ({record.thread_id})")
                    continue

            rec_po = str(extracted.get("po_number") or "").strip().upper() or None
            rec_total = extracted.get("total")
            try:
                same_total = rec_total is not None and abs(float(rec_total) - float(total)) <= 0.01
            except (TypeError, ValueError):
                same_total = False

            if same_total and target_po and rec_po == target_po:
                matches.append(record.thread_id)
                reasons.append(
                    f"same vendor={target_vendor}, po={target_po}, total=${float(total):,.2f} ({record.thread_id})"
                )

        return {
            "is_duplicate": len(matches) > 0,
            "matching_thread_ids": matches,
            "reason": "; ".join(reasons) if reasons else None,
        }

    return mcp
