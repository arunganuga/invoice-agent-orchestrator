import secrets

from dotenv import load_dotenv

load_dotenv()

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command

from src.config import configure_logging, load_settings
from src.container import create_container
from src.graph import build_graph
from src.state import new_invoice_state


def main() -> None:
    settings = load_settings()
    configure_logging(settings.log_level)

    with create_container(settings) as container, PostgresSaver.from_conn_string(settings.database_url) as checkpointer:
        checkpointer.setup()
        app = build_graph(deps=container.graph_deps, checkpointer=checkpointer)

        thread_id = f"run-{secrets.token_hex(settings.thread_id_bytes)}"
        config = {"configurable": {"thread_id": thread_id}}

        messy_invoice = """
        Hi Finance Team,
        Please process payment for Acme Corp (Vendor ID: VEND-101) under PO-8841.
        Items delivered:
        - 10x Cloud Server Racks @ $350.00 each
        - 1x Rush Delivery Surcharge @ $1,000.00
        Total Due: $4,500.00 (Net-30). Thanks!
        """

        initial_state = new_invoice_state(thread_id=thread_id, raw_invoice_text=messy_invoice)

        print("--- Starting Workflow ---")
        for event in app.stream(initial_state, config=config):
            for node_name, state_update in event.items():
                print(f"\nNode '{node_name}' updated state ->\n{state_update}")

        snapshot = app.get_state(config)
        if snapshot.next:
            interrupt_info = snapshot.tasks[0].interrupts[0].value
            print("\n==== HUMAN REVIEW REQUIRED ====")
            print(f"Vendor: {interrupt_info['vendor_id']} | Total: ${interrupt_info['total']:,.2f}")
            print(f"Discrepancies: {interrupt_info['discrepancies']}")

            decision = input("Type 'approve' to override and pay, or 'reject' to cancel: ")

            print("\n--- Resuming Workflow from Postgres Checkpoint ---")
            for event in app.stream(Command(resume=decision), config=config):
                for node_name, state_update in event.items():
                    print(f"\nNode '{node_name}' updated state ->\n{state_update}")


if __name__ == "__main__":
    main()
