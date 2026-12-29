from typing import Any

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langfuse import observe
from pinecone import Pinecone

from src.core.errors import UpstreamUnavailableError
from src.core.metrics import UPSTREAM_ERRORS_TOTAL


def resolve_pinecone_index_host(pc: Pinecone, index_name: str, pinecone_host: str) -> str:
    index_host = pc.describe_index(name=index_name).host
    if not index_host.startswith(("http://", "https://")):
        scheme = "http://" if pinecone_host.startswith("http://") else "https://"
        index_host = f"{scheme}{index_host}"
    return index_host


class PineconeContractSearch:
    def __init__(self, index: Any, embeddings: GoogleGenerativeAIEmbeddings) -> None:
        self._index = index
        self._embeddings = embeddings

    @observe(name="pinecone_contract_search", as_type="retriever")
    def search(self, vendor_id: str, query: str, top_k: int) -> list[str]:
        """Semantically searches Pinecone for contract clauses matching a vendor."""
        try:
            query_vec = self._embeddings.embed_query(query)
            query_filter = {"vendor_id": {"$eq": vendor_id}}
            results = self._index.query(
                vector=query_vec,
                filter=query_filter,
                top_k=top_k,
                include_metadata=True,
            )
            return [match["metadata"]["text"] for match in results["matches"]]
        except Exception as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="pinecone").inc()
            raise UpstreamUnavailableError("pinecone", str(exc)) from exc
