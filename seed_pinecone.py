import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

INDEX_NAME = "vendor-contracts"
PINECONE_HOST = os.getenv("PINECONE_HOST", "http://localhost:5080")

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY", "pclocal"), host=PINECONE_HOST)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Sample contract clauses for VEND-101 (Acme Corp)
clauses = [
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

vectors_raw = embeddings.embed_documents([c["text"] for c in clauses])
dim = len(vectors_raw[0])

# 3. Create index if it doesn't exist
existing = [idx["name"] for idx in pc.list_indexes()]
if INDEX_NAME not in existing:
    print(f"Creating index '{INDEX_NAME}' (dim={dim})...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=dim,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

# 4. Upsert contract clauses with metadata
index_host = pc.describe_index(INDEX_NAME).host
if not index_host.startswith(("http://", "https://")):
    scheme = "http://" if PINECONE_HOST.startswith("http://") else "https://"
    index_host = f"{scheme}{index_host}"
index = pc.Index(host=index_host)

records = [
    {
        "id": c["id"],
        "values": vec,
        "metadata": {"vendor_id": c["vendor_id"], "text": c["text"]},
    }
    for c, vec in zip(clauses, vectors_raw)
]

index.upsert(vectors=records)
print(f"Seeded {len(records)} contract clauses into Pinecone Local!")