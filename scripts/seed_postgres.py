from dotenv import load_dotenv
import psycopg

from src.core.config import load_settings


def main() -> None:
    load_dotenv()
    settings = load_settings()

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS purchase_orders (
                    po_number TEXT PRIMARY KEY,
                    vendor_id TEXT NOT NULL,
                    max_amount NUMERIC(10, 2) NOT NULL,
                    status TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                INSERT INTO purchase_orders (po_number, vendor_id, max_amount, status)
                VALUES
                    ('PO-8841', 'VEND-101', 4000.00, 'OPEN'),
                    ('PO-9002', 'VEND-101', 8000.00, 'OPEN')
                ON CONFLICT (po_number) DO NOTHING;
                """
            )
            conn.commit()

    print("Seeded purchase_orders table in PostgreSQL!")


if __name__ == "__main__":
    main()
