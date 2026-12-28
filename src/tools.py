from langfuse import observe

from src.resources import AppResources


@observe(name="pinecone_contract_search", as_type="retriever")
def search_vendor_contracts(
    resources: AppResources,
    vendor_id: str,
    query: str,
    top_k: int | None = None,
) -> list[str]:
    """Semantically searches Pinecone for contract clauses matching a vendor."""
    effective_top_k = top_k if top_k is not None else resources.settings.contract_search_top_k
    query_vec = resources.embeddings.embed_query(query)
    query_filter = {"vendor_id": {"$eq": vendor_id}}
    results = resources.pinecone_index.query(
        vector=query_vec,
        filter=query_filter,
        top_k=effective_top_k,
        include_metadata=True,
    )
    return [match["metadata"]["text"] for match in results["matches"]]


@observe(name="postgres_po_lookup", as_type="span")
def get_purchase_order(resources: AppResources, po_number: str | None) -> dict | None:
    """Fetches a Purchase Order record from Postgres by PO number."""
    if not po_number:
        return None
    with resources.db_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT po_number, vendor_id, max_amount, status FROM purchase_orders WHERE po_number = %s",
                (po_number,),
            )
            row = cur.fetchone()
            if not row:
                return None
            return {
                "po_number": row[0],
                "vendor_id": row[1],
                "max_amount": float(row[2]),
                "status": row[3],
            }


@observe(name="redis_idempotency_lock", as_type="span")
def acquire_payment_lock(resources: AppResources, idempotency_key: str) -> bool:
    """Atomic Redis idempotency lock. Returns True if lock acquired, False if already locked."""
    return bool(
        resources.redis.set(
            f"payment:idempotency:{idempotency_key}",
            "LOCKED",
            nx=True,
            ex=resources.settings.payment_lock_ttl_seconds,
        )
    )
