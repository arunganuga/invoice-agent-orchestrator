import os
from pinecone import Pinecone
import psycopg
import redis
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langfuse import observe

INDEX_NAME = "vendor-contracts"

@observe(name="pinecone_contract_search", as_type="retriever")
def search_vendor_contracts(vendor_id: str, query: str, top_k: int = 2) -> list[str]:
    """Semantically searches Pinecone Local for contract clauses matching a vendor."""
    pinecone_host = os.getenv("PINECONE_HOST", "http://localhost:5080")
    pc = Pinecone(
        api_key=os.getenv("PINECONE_API_KEY", "pclocal"),
        host=pinecone_host,
    )

    index_host = pc.describe_index(name=INDEX_NAME).host
    if not index_host.startswith(("http://", "https://")):
        scheme = "http://" if pinecone_host.startswith("http://") else "https://"
        index_host = f"{scheme}{index_host}"
    index = pc.Index(host=index_host)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    query_vec = embeddings.embed_query(query)

    query_filter = {"vendor_id": {"$eq": vendor_id}}
    results = index.query(vector=query_vec, filter=query_filter, top_k=top_k, include_metadata=True)

    clauses = [match["metadata"]["text"] for match in results["matches"]]
    return clauses


@observe(name="postgres_po_lookup", as_type="span")
def get_purchase_order(po_number: str) -> dict | None:
    """Fetches Purchase Order from Postgres and returns dict if PO is approved"""
    if not po_number:
        return None
    with psycopg.connect(os.getenv("DATABASE_URL")) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT po_number, vendor_id, max_amount, status FROM purchase_orders WHERE po_number = %s", (po_number,))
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
def acquire_payment_lock(run_id: str) -> bool:
    """Atomic Redis idempotency lock (24h TTL). Returns true if lock acquired , False if already paid."""
    r = redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    return bool(r.set(
        f"payment:idempotency:{run_id}", 
        "LOCKED",
        nx=True,
        ex=86400))