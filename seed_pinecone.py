import os

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pinecone import Pinecone, ServerlessSpec

from src.config import resolve_pinecone_index_host

CLAUSES = [
    {
        "id": "vend-101-c1",
        "text": "Standard pricing for Cloud Server Racks is $350.00 per unit for orders under 50 units.",
        "vendor_id": "VEND-101",
    },
    {
        "id": "vend-101-c2",
        "text": "Rush delivery surcharges are strictly capped at $500.00 per shipment unless pre-approved in writing.",
        "vendor_id": "VEND-101",
    },
    {
        "id": "vend-101-c3",
        "text": "Standard payment terms are Net-30 from the date of invoice receipt.",
        "vendor_id": "VEND-101",
    },
]


def main() -> None:
    load_dotenv()

    index_name = os.getenv("PINECONE_INDEX_NAME", "vendor-contracts")
    pinecone_host = os.getenv("PINECONE_HOST", "http://localhost:5080")
    embedding_model = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")

    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY", "pclocal"), host=pinecone_host)
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)

    vectors_raw = embeddings.embed_documents([c["text"] for c in CLAUSES])
    dim = len(vectors_raw[0])

    existing = [idx["name"] for idx in pc.list_indexes()]
    if index_name not in existing:
        print(f"Creating index '{index_name}' (dim={dim})...")
        pc.create_index(
            name=index_name,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    index_host = resolve_pinecone_index_host(pc, index_name, pinecone_host)
    index = pc.Index(host=index_host)

    records = [
        {
            "id": c["id"],
            "values": vec,
            "metadata": {"vendor_id": c["vendor_id"], "text": c["text"]},
        }
        for c, vec in zip(CLAUSES, vectors_raw)
    ]

    index.upsert(vectors=records)
    print(f"Seeded {len(records)} contract clauses into Pinecone Local!")


if __name__ == "__main__":
    main()
