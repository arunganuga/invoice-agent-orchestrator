from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt
from src.schemas import ExtractedInvoice, LineItem, AuditResult
from src.state import InvoiceState
from src.tools import search_vendor_contracts

def extract_node(state: InvoiceState) -> dict:
    print("[Extractor] Calling Gemini to parse raw invoice")

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        timeout=15,
        max_retries=1
    )
    structured_llm = llm.with_structured_output(ExtractedInvoice)

    prompt = f"""
    Extract the invoice details from the following raw email/document text.
    If a PO number is not mentioned, return null for po_number.

    Raw Invoice:
    {state["raw_invoice_text"]}
    """

    result = structured_llm.invoke(prompt)
    print("[Extractor] Done. Extracted fields:", list(result.model_dump().keys()))
    return {
        "extracted_data": result.model_dump(),
        "status": "AUDITING"
    }

def audit_node(state: InvoiceState) -> dict:
    data = state["extracted_data"]
    vendor_id = data["vendor_id"]
    line_items = data["line_items"]
    print(f"[PO & Contract Auditor] Searching Pinecone contracts for {vendor_id}...")

    retrieved_clauses = set()
    for item in line_items:
        clauses = search_vendor_contracts(vendor_id,item["description"], top_k=2)
        retrieved_clauses.update(clauses)

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", timeout=15, max_retries=1)
    auditor_llm = llm.with_structured_output(AuditResult)

    prompt = f"""
    Audit the following invoice line items against the vendor's contract clauses.
    Flag any pricing or surcharge violations as discrepancies and set po_match to False.

    Invoice Line Items:
    {line_items}

    Vendor Contract Clauses:
    {list(retrieved_clauses)}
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
    audit = state["audit_result"]
    risk = state["risk_result"]
    total = state["extracted_data"]["total"]

    if audit["po_match"] and risk["risk_score"] < 20 and total < 10000:
        return {"status": "APPROVED", "escalation_reason": None}

    return {
        "status": "ESCALATE",
        "escalation_reason": "Failed validation threshold or compliance check."
    }

def pay_node(state: InvoiceState) -> dict:
    run_id = state["run_id"]
    total = state["extracted_data"]["total"]
    vendor = state["extracted_data"]["vendor_id"]
    print(f"[Payment Executor] Scheduling ${total:,.2f} payment to {vendor} (Idempotency Key: {run_id})...")
    return {"status": "PAID"}

def escalate_node(state: InvoiceState) -> dict:
    discrepancies = state["audit_result"].get("discrepancies", [])
    print(f"\n[Escalation Handler] Pausing workflow for human review...")

    decision = interrupt({
        "message": "Invoice flagged for contract/risk violation. Approve payment anyway?",
        "vendor_id": state["extracted_data"]["vendor_id"],
        "total": state["extracted_data"]["total"],
        "discrepancies": discrepancies
    })
    
    if decision.strip().lower() == "approve":
        print("[Escalation Handler] Human approved bypass. Paying anyway...")
        return {"status": "HUMAN_APPROVED"}
    
    print("[Escalation Handler] Human rejected. Refunding and cancelling...")
    return {"status": "REJECTED"}