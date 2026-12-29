from langfuse import observe
from psycopg_pool import ConnectionPool

from src.domain.schemas import PurchaseOrder


class PostgresPurchaseOrderRepository:
    def __init__(self, db_pool: ConnectionPool) -> None:
        self._db_pool = db_pool

    @observe(name="postgres_po_lookup", as_type="span")
    def get(self, po_number: str | None) -> PurchaseOrder | None:
        """Fetches a Purchase Order record from Postgres by PO number."""
        if not po_number:
            return None
        with self._db_pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT po_number, vendor_id, max_amount, status "
                    "FROM purchase_orders WHERE po_number = %s",
                    (po_number,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return PurchaseOrder(
                    po_number=row["po_number"],
                    vendor_id=row["vendor_id"],
                    max_amount=float(row["max_amount"]),
                    status=row["status"],
                )
