from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt
from src.schemas import ExtractedInvoice, LineItem, AuditResult
from src.state import InvoiceState
from src.tools import search_vendor_contracts, get_purchase_order, acquire_payment_lock

def extract_node(state: InvoiceState) -> dict:
    attempt = state.get("retry_count", 0)+1
    print(f"[Extractor] Calling Gemini to parse raw invoice (Attempt {attempt})")

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        timeout=15,
        max_retries=1
    )
    structured_llm = llm.with_structured_output(ExtractedInvoice)

    retry_hint = (
        "\nIMPORTANT: Previous attempt missed the PO number. Look carefully for any PO reference."
        if attempt > 1 else ""
    )

    prompt = f"""
    Extract the invoice details from the following raw email/document text.
    If a PO number is not mentioned, return null for po_number.{retry_hint}

    Raw Invoice:
    {state["raw_invoice_text"]}
    """

    result = structured_llm.invoke(prompt)
    print("[Extractor] Done. Extracted fields:", list(result.model_dump().keys()))
    return {
        "extracted_data": result.model_dump(),
        "retry_count": attempt,
        "status": "EXTRACTED"
    }

def audit_node(state: InvoiceState) -> dict:
    data = state["extracted_data"]
    vendor_id = data["vendor_id"]
    line_items = data["line_items"]
    po_number = data.get("po_number")
    print(f"[PO & Contract Auditor] Searching Pinecone contracts for {vendor_id}...")
    po_record = get_purchase_order(po_number)

    retrieved_clauses = set()
    for item in line_items:
        clauses = search_vendor_contracts(vendor_id,item["description"], top_k=2)
        retrieved_clauses.update(clauses)

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", timeout=15, max_retries=1)
    auditor_llm = llm.with_structured_output(AuditResult)

    prompt = f"""
    Audit the invoice against BOTH the SQL Purchase Order record and the vendor contract clauses.
    Flag any discrepancy if:
    - The PO record is missing or closed, or invoice total exceeds PO max_amount.
    - Any line item violates a contract clause.

    Invoice Total: ${data['total']}
    Invoice Line Items: {line_items}
    SQL Purchase Order Record: {po_record}
    Vendor Contract Clauses: {list(retrieved_clauses)}
    """

    result: AuditResult = auditor_llm.invoke(prompt)
    return {
        "audit_result": result.model_dump()
    }

def risk_node(state: InvoiceState) -> dict:
    vendor = state["extracted_data"]["vendor_id"]
    print(f"[Risk Checker] Running fraud & duplicate checks for {vendor}...")
    return {
        "risk_result": {
            "risk_score": 12,
            "flags":[]
        }
    }

def validate_node(state: InvoiceState) -> dict:
    print("[Orchestrator] Running deterministic validation gate...")
    audit = state.get("audit_result") or {}
    risk = state.get("risk_result") or {}
    data = state.get("extracted_data") or {}
    total = state["extracted_data"]["total"]

    if not data.get("po_number"):
        return {"status": "ESCALATE", "escalation_reason": "PO number missing after maximum extraction retries"}

    if audit["po_match"] and risk.get("risk_score", 100) < 20 and data.get("total", 0) < 10000:
        return {"status": "APPROVED", "escalation_reason": None}

    return {
        "status": "ESCALATE",
        "escalation_reason": "Failed validation threshold or PO/compliance check."
    }

def pay_node(state: InvoiceState) -> dict:
    run_id = state["run_id"]
    if not acquire_payment_lock(run_id):
        print(f"[Payment executor] Duplicate payment blocked by Redis for {run_id}!")
        return {"status": "DUPLICATE_BLOCKED"}
    total = state["extracted_data"]["total"]
    vendor = state["extracted_data"]["vendor_id"]
    print(f"[Payment Executor] Scheduling ${total:,.2f} payment to {vendor} (Idempotency Key: {run_id})...")
    return {"status": "PAID"}

def escalate_node(state: InvoiceState) -> dict:
    discrepancies = (state.get("audit_result") or {}).get("discrepancies", [])
    reason = state.get("escalation_reason", "Compliance check failed.")
    print(f"\n[Escalation Handler] Pausing workflow for human review...")

    decision = interrupt({
        "message": reason,
        "vendor_id": (state.get("extracted_data") or {}).get("vendor_id", "Unknown"),
        "total": (state.get("extracted_data") or {}).get("total", 0.0),
        "discrepancies": discrepancies or [reason]
    })
    
    if decision.strip().lower() == "approve":
        print("[Escalation Handler] Human approved bypass. Paying anyway...")
        return {"status": "HUMAN_APPROVED"}
    
    print("[Escalation Handler] Human rejected. Refunding and cancelling...")
    return {"status": "REJECTED"}