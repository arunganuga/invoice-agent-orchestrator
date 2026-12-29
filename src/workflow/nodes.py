from collections.abc import Sequence
import logging

from langgraph.types import interrupt

from src.domain.enums import Decision, WorkflowStatus
from src.domain.ports import (
    ContractAuditor,
    ContractSearch,
    InvoiceExtractor,
    PaymentLock,
    PurchaseOrderRepository,
)
from src.domain.rules import DEFAULT_RULES, Rule, ValidationContext
from src.workflow.state import InvoiceState

logger = logging.getLogger(__name__)


def extract_node(state: InvoiceState, *, extractor: InvoiceExtractor) -> dict:
    attempt = state.get("retry_count", 0) + 1
    run_id = state.get("run_id", "unknown")
    logger.info("Extracting invoice data (run_id=%s, attempt=%d)", run_id, attempt)

    result = extractor.extract(state["raw_invoice_text"], attempt)
    dumped = result.model_dump()
    logger.info(
        "Extraction complete (run_id=%s, vendor_id=%s, po_number=%s)",
        run_id,
        dumped.get("vendor_id"),
        dumped.get("po_number"),
    )
    return {
        "extracted_data": dumped,
        "retry_count": attempt,
        "status": WorkflowStatus.EXTRACTED.value,
    }


def audit_node(
    state: InvoiceState,
    *,
    po_repo: PurchaseOrderRepository,
    contract_search: ContractSearch,
    auditor: ContractAuditor,
    top_k: int,
) -> dict:
    run_id = state.get("run_id", "unknown")
    data = state["extracted_data"]
    vendor_id = data["vendor_id"]
    line_items = data["line_items"]
    po_number = data.get("po_number")

    logger.info(
        "Auditing invoice (run_id=%s, vendor_id=%s, po_number=%s)",
        run_id,
        vendor_id,
        po_number,
    )
    po_record = po_repo.get(po_number)

    retrieved_clauses: set[str] = set()
    for item in line_items:
        clauses = contract_search.search(vendor_id, item["description"], top_k=top_k)
        retrieved_clauses.update(clauses)

    result = auditor.audit(data, sorted(retrieved_clauses))
    dumped = result.model_dump()
    logger.info(
        "Audit complete (run_id=%s, contract_compliant=%s, discrepancies=%d, po_found=%s)",
        run_id,
        dumped.get("contract_compliant"),
        len(dumped.get("discrepancies", [])),
        po_record is not None,
    )
    return {
        "po_record": po_record.model_dump() if po_record else None,
        "audit_result": dumped,
    }


def risk_node(state: InvoiceState) -> dict:
    run_id = state.get("run_id", "unknown")
    vendor = state["extracted_data"]["vendor_id"]
    logger.info("Running risk checks (run_id=%s, vendor_id=%s)", run_id, vendor)
    return {
        "risk_result": {
            "risk_score": 12,
            "flags": [],
        }
    }


def validate_node(
    state: InvoiceState,
    *,
    rules: Sequence[Rule] = DEFAULT_RULES,
    ctx: ValidationContext | None = None,
) -> dict:
    run_id = state.get("run_id", "unknown")
    validation_ctx = ctx or ValidationContext()
    logger.info("Running deterministic validation gate (run_id=%s, rules=%d)", run_id, len(rules))

    failures: list[str] = []
    for rule in rules:
        outcome = rule.evaluate(state, validation_ctx)
        if not outcome.passed:
            failures.append(outcome.reason or f"Validation rule '{rule.name}' failed")

    if not failures:
        return {
            "status": WorkflowStatus.APPROVED.value,
            "escalation_reason": None,
            "validation_errors": [],
        }

    summary = "; ".join(failures)
    logger.info("Validation escalated (run_id=%s, failures=%d)", run_id, len(failures))
    return {
        "status": WorkflowStatus.ESCALATE.value,
        "escalation_reason": summary,
        "validation_errors": failures,
    }


def pay_node(state: InvoiceState, *, payment_lock: PaymentLock) -> dict:
    run_id = state["run_id"]
    idempotency_key = state.get("thread_id", run_id)
    if not payment_lock.acquire(idempotency_key):
        logger.warning(
            "Duplicate payment blocked by lock (thread_id=%s, run_id=%s)",
            idempotency_key,
            run_id,
        )
        return {"status": WorkflowStatus.DUPLICATE_BLOCKED.value}

    total = state["extracted_data"]["total"]
    vendor = state["extracted_data"]["vendor_id"]
    logger.info(
        "Scheduling payment of $%.2f to %s (thread_id=%s, run_id=%s)",
        total,
        vendor,
        idempotency_key,
        run_id,
    )
    return {"status": WorkflowStatus.PAID.value}


def escalate_node(state: InvoiceState) -> dict:
    run_id = state.get("run_id", "unknown")
    validation_errors = state.get("validation_errors") or []
    audit_discrepancies = (state.get("audit_result") or {}).get("discrepancies", [])
    reason = state.get("escalation_reason") or "Compliance check failed."
    discrepancies = validation_errors or audit_discrepancies or [reason]
    logger.info("Pausing workflow for human review (run_id=%s, reason=%s)", run_id, reason)

    decision = interrupt(
        {
            "message": reason,
            "vendor_id": (state.get("extracted_data") or {}).get("vendor_id", "Unknown"),
            "total": (state.get("extracted_data") or {}).get("total", 0.0),
            "discrepancies": discrepancies,
        }
    )

    if str(decision).strip().lower() == Decision.APPROVE:
        logger.info("Human approved override (run_id=%s)", run_id)
        return {"status": WorkflowStatus.HUMAN_APPROVED.value}

    logger.info("Human rejected invoice (run_id=%s)", run_id)
    return {"status": WorkflowStatus.REJECTED.value}
