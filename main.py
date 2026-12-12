import os
import uuid
from dotenv import load_dotenv
load_dotenv()

from src.graph import build_graph
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command


if __name__ == "__main__":
    db_url = os.getenv("DATABASE_URL")
    with PostgresSaver.from_conn_string(db_url) as checkpointer:
        checkpointer.setup()
        app = build_graph(checkpointer = checkpointer)

        thread_id = f"run-{uuid.uuid4().hex[:6]}"
        config = {"configurable": {"thread_id": thread_id}}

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
        for event in app.stream(initial_state, config=config):
            for node_name, state_update in event.items():
                print(f"\nNode '{node_name}' updated state -> \n{state_update}")

        snapshot = app.get_state(config)
        if snapshot.next:
            interrupt_info = snapshot.tasks[0].interrupts[0].value
            print("\n==== HUMAN REVIEW REQUIRED====")
            print(f"Vendor: {interrupt_info['vendor_id']} | Total: ${interrupt_info['total']:,.2f}")
            print(f"Discrepancies: {interrupt_info['discrepancies']}")

            decision = input("Type 'approve' to override and pay, or 'reject' to cancel: ")

            print("\n----Resuming Workflow from Postgress Checkpoint----")
            for event in app.stream(Command(resume=decision), config=config):
                for node_name, state_update in event.items():
                    print(f"\nNode '{node_name}' updated state ->\n{state_update}")
        