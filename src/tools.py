import os
from pinecone import Pinecone
from langchain_google_genai import GoogleGenerativeAIEmbeddings

INDEX_NAME = "vendor-contracts"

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