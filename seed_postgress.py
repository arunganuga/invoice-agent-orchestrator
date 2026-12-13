import os
import psycopg
from dotenv import load_dotenv

load_dotenv()

with psycopg.connect(os.getenv("DATABASE_URL")) as conn:
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS purchase_orders (
                po_number TEXT PRIMARY KEY,
                vendor_id TEXT NOT NULL,
                max_amount NUMERIC(10, 2) NOT NULL,
                status TEXT NOT NULL
            );
        """)
        
        cur.execute("""
            INSERT INTO purchase_orders (po_number, vendor_id, max_amount, status)
            VALUES
                ('PO-8841', 'VEND-101', 4000.00, 'OPEN'),
                ('PO-9002', 'VEND-101', 8000.00, 'OPEN')
            ON CONFLICT (po_number) DO NOTHING;
        """)

        conn.commit()

    print("Seeded purchase_orders table in PostgreSQL!")

    