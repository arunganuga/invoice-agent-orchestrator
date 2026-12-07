from dotenv import load_dotenv
load_dotenv()

from src.graph import build_graph

if __name__ == "__main__":
    app = build_graph()

    messy_invoice = """
    Hi Finance Team,
    Please process payment for Acme Corp (Vendor ID: VEND-101) under PO-8841.
    Items delivered:
    - 10x Cloud Server Racks @ $350.00 each
    - 1x Rush Delivery Surcharge @ $1,000.00
    Total Due: $4,500.00 (Net-30). Thanks!
    """

    initial_state = {
        "run_id": "run-002",
        "raw_invoice_text": messy_invoice,
        "extracted_data": None,
        "audit_result": None,
        "risk_result": None,
        "status": "NEW",
        "escalation_reason": None,
        "retry_count": 0
    }
    

    print("---Starting Workflow---")
    for event in app.stream(initial_state):
        for node_name, state_update in event.items():
            print(f"\nNode '{node_name}' updated state -> \n{state_update}")
        