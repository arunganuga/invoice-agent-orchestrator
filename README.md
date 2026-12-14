# Invoice Agent Orchestrator

An agentic invoice-processing workflow built with **LangGraph**, **Google Gemini**, **Pinecone Local**, **PostgreSQL**, **Redis**, and **FastAPI**.

It ingests unstructured invoice text, extracts structured fields with retries, audits line items against both SQL purchase orders and vector-indexed vendor contract clauses, runs a deterministic validation gate, pauses for human-in-the-loop review on discrepancies, and enforces idempotent payment execution.

---

## Workflow Architecture

```mermaid
flowchart TD
    START([START]) --> extract["extract\n(Gemini structured output)"]
    extract -->|"po_number missing & retry < 2"| extract
    extract -->|"po_number found"| audit["audit\n(Postgres PO + Pinecone RAG + Gemini)"]
    extract -->|"po_number found"| risk["risk\n(Fraud & duplicate check)"]
    extract -->|"retries exhausted"| validate["validate\n(Deterministic gate)"]
    audit --> validate
    risk --> validate
    validate -->|"APPROVED"| pay["pay\n(Redis NX EX lock)"]
    validate -->|"ESCALATE"| escalate["escalate\n(LangGraph interrupt)"]
    escalate -->|"HUMAN_APPROVED"| pay
    escalate -->|"REJECTED"| END([END])
    pay --> END
```

- **State & Checkpointing**: `PostgresSaver` persists graph state after each step under a `thread_id`, enabling pause/resume across separate CLI sessions or HTTP requests.
- **Idempotency**: `pay_node` acquires an atomic Redis lock (`SET payment:idempotency:{run_id} LOCKED NX EX 86400`) to prevent duplicate payments.
- **Human-in-the-Loop**: `escalate_node` calls LangGraph's `interrupt()`, suspending execution cleanly without blocking a thread until resumed with `Command(resume="approve" | "reject")`.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Orchestration | LangGraph (`StateGraph`, `interrupt`, `Command`, `PostgresSaver`) |
| LLM & Embeddings | Google Gemini (`gemini-3.5-flash-lite`, `models/gemini-embedding-001`) via `langchain-google-genai` |
| Vector Search | Pinecone Local (Docker) |
| Relational DB | PostgreSQL 16 (`psycopg[binary]`, `psycopg_pool.ConnectionPool`) |
| Idempotency Lock | Redis 7 (`redis-py`) |
| API Server | FastAPI + Pydantic |
| Observability | Langfuse (`langfuse.langchain.CallbackHandler`, `@observe`, `propagate_attributes`) |
| Frontend SPA | React 19 + Vite (`invoice-agent-ui`) |
| Package Manager | `uv` (Python >= 3.12), `npm` (Frontend) |

---

## Project Structure

```text
invoice-agent-orchestrator/
├── api.py               # FastAPI server with lifespan ConnectionPool & PostgresSaver
├── main.py              # CLI runner with interactive human-in-the-loop resume
├── docker-compose.yml   # Local Postgres, Redis, and Pinecone Local services
├── seed_postgress.py    # Seeds sample purchase_orders rows in PostgreSQL
├── seed_pinecone.py     # Embeds and upserts sample vendor contract clauses
├── test_gemini.py       # Quick Gemini connectivity smoke test
├── pyproject.toml       # Project dependencies (uv)
├── invoice-agent-ui/    # React + Vite SPA for managing invoice threads & reviews
│   ├── package.json     # Frontend dependencies & scripts (dev, build, lint, preview)
│   ├── vite.config.js   # Vite configuration
│   └── src/
│       ├── App.jsx      # Thread sidebar, invoice runner, state viewer, HITL approve/reject
│       └── main.jsx     # React entry point
└── src/
    ├── state.py         # InvoiceState TypedDict schema
    ├── schemas.py       # Pydantic models (LineItem, ExtractedInvoice, AuditResult)
    ├── tools.py         # Pinecone search, Postgres PO lookup, Redis lock
    ├── nodes.py         # Workflow nodes (extract, audit, risk, validate, pay, escalate)
    └── graph.py         # Graph builder and routing functions
```

---

## Setup & Usage

### 1. Prerequisites
- Python **3.12+**
- [`uv`](https://docs.astral.sh/uv/)
- **Node.js & npm** (for the `invoice-agent-ui` React SPA)
- Docker Desktop (or Docker Engine + Compose)
- A Google Gemini API key
- A [Langfuse](https://langfuse.com/) project (for LLM & tool tracing)

### 2. Configure environment variables
Create a `.env` file in the project root:

```env
DATABASE_URL=postgresql://admin:password123@localhost:5432/invoice_erp
REDIS_URL=redis://localhost:6379/0
GOOGLE_API_KEY=your-google-api-key

# Any dummy string works for Pinecone Local
PINECONE_API_KEY=pclocal
PINECONE_HOST=http://localhost:5080

# Langfuse Observability
LANGFUSE_PUBLIC_KEY=your-langfuse-public-key
LANGFUSE_SECRET_KEY=your-langfuse-secret-key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

### 3. Start local services
```bash
docker compose up -d
```

This starts:
- **PostgreSQL** on `localhost:5432`
- **Redis** on `localhost:6379`
- **Pinecone Local** on `localhost:5080` (index data ports `5080-5090`)

### 4. Install dependencies
```bash
uv sync
```

### 5. Seed sample data
```bash
# Seed PostgreSQL purchase_orders (PO-8841, PO-9002 for VEND-101)
uv run python seed_postgress.py

# Seed Pinecone Local vendor-contracts index with sample VEND-101 clauses
uv run python seed_pinecone.py
```

---

## Running the Project

### Option A: CLI demo (`main.py`)
Runs a sample invoice end-to-end, pauses at `interrupt()` if flagged, prompts for `approve` / `reject` in the terminal, and resumes from the Postgres checkpoint:

```bash
uv run python main.py
```

### Option B: FastAPI server (`api.py`)
Starts the API server using a shared `psycopg_pool.ConnectionPool` (`min_size=1, max_size=10`) and `PostgresSaver` managed in FastAPI's `lifespan`:

```bash
uv run uvicorn api:app --reload
```

CORS is preconfigured for `http://localhost:5173`.

### Option C: React SPA (`invoice-agent-ui`)
The `invoice-agent-ui` directory contains a React + Vite single-page application that connects to the FastAPI backend at `http://localhost:8000`.

1. Start the FastAPI server (Option B above) so the API is listening on `http://localhost:8000`.
2. Install frontend dependencies and start the Vite dev server:
   ```bash
   cd invoice-agent-ui
   npm install
   npm run dev
   ```
3. Open `http://localhost:5173` in your browser.

**UI capabilities (`src/App.jsx`):**
- Create, select, and delete invoice workflow threads in the left sidebar.
- Submit raw invoice text (pre-populated with a sample `VEND-101` / `PO-8841` invoice) to run the LangGraph pipeline.
- Inspect the live workflow state, extracted fields, and audit results.
- Approve or reject paused workflows when LangGraph triggers a human-in-the-loop `interrupt()`.

Other available npm scripts in `invoice-agent-ui/`:
- `npm run build` — build production assets
- `npm run preview` — preview the production build locally
- `npm run lint` — run ESLint

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/threads` | List all invoice workflow threads (newest first) |
| `POST` | `/threads` | Create a new thread (`{"title": "..."}`) |
| `GET` | `/threads/{thread_id}` | Get current state and pending interrupt payload from Postgres checkpoints |
| `DELETE` | `/threads/{thread_id}` | Delete a thread record |
| `POST` | `/threads/{thread_id}/run` | Run the workflow on `{"raw_invoice_text": "..."}` |
| `POST` | `/threads/{thread_id}/resume` | Resume a paused thread with `{"decision": "approve" \| "reject"}` |

---

## Database Tables

- **`workflow_threads`** (created by `api.py` on startup): lightweight metadata for listing threads (`thread_id`, `title`, `status`, `created_at`).
- **`purchase_orders`** (created by `seed_postgress.py`): sample ERP purchase orders (`po_number`, `vendor_id`, `max_amount`, `status`).
- **LangGraph checkpoint tables** (created by `checkpointer.setup()`): `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, and `checkpoint_migrations`.

---

## Observability (Langfuse)

Langfuse (`langfuse>=5.3.0`) traces both LangGraph/Gemini calls and custom tool executions:

- **Per-Request LangGraph Tracing (`api.py`)**:
  - `POST /threads/{thread_id}/run` and `POST /threads/{thread_id}/resume` initialize a per-request `CallbackHandler()` (from `langfuse.langchain`) and pass it via `config["callbacks"]`.
  - `with propagate_attributes(session_id=thread_id, tags=[...])` wraps `graph_app.invoke(...)` so initial runs (`["invoice-pipeline", "run"]`) and human-in-the-loop resumes (`["invoice-pipeline", "resume"]`) are grouped under the same `session_id` in Langfuse.
  - `get_client().flush()` is called after `/run` to flush buffered trace events.
- **Tool-Level Instrumentation (`src/tools.py`)**:
  - `search_vendor_contracts` → `@observe(name="pinecone_contract_search", as_type="retriever")`
  - `get_purchase_order` → `@observe(name="postgres_po_lookup", as_type="span")`
  - `acquire_payment_lock` → `@observe(name="redis_idempotency_lock", as_type="span")`
