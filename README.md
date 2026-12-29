# Invoice Agent Orchestrator

An agentic invoice-processing workflow built with **LangGraph**, **Google Gemini**, **Pinecone Local**, **PostgreSQL**, **Redis + Arq**, **Alembic**, and **FastAPI**.

It ingests unstructured invoice text, extracts structured fields with configurable retries, audits line items against vendor contract clauses via RAG while fetching SQL purchase orders, evaluates a pluggable deterministic validation rules engine, pauses durably for human-in-the-loop review on discrepancies, and executes payment asynchronously with idempotency protection.

---

## High-Level Component Architecture

```mermaid
flowchart LR
    UI["React SPA (Vite)"]

    subgraph API["FastAPI Process (src/api/)"]
        Routes["HTTP Routes (202 Async)"]
        ApiSvc["WorkflowService"]
        ApiRepo["PostgresThreadRepository"]
        QueueAdapter["ArqJobQueue"]
        Routes --> ApiSvc
        ApiSvc --> ApiRepo
        ApiSvc --> QueueAdapter
    end

    subgraph Worker["Arq Worker Process (src/worker/)"]
        ArqJobs["run / resume Jobs"]
        WorkerSvc["WorkflowService"]
        Graph["LangGraph StateGraph"]
        Rules["Validation Rules Engine (8 Rules)"]
        Ports["Protocol Ports (src/domain/ports.py)"]
        Adapters["Concrete Adapters (src/adapters/)"]
        ArqJobs --> WorkerSvc
        WorkerSvc --> Graph
        Graph --> Rules
        Graph --> Ports
        Ports -.-> Adapters
    end

    subgraph Infra["Infrastructure & External Services"]
        PG["PostgreSQL 16 (Shared ConnectionPool + PostgresSaver)"]
        Redis["Redis 7 (Arq Queue + Payment NX Lock)"]
        Pinecone["Pinecone Local (vendor-contracts)"]
        Gemini["Google Gemini API"]
        Langfuse["Langfuse (Traces & Spans)"]
    end

    UI -->|"REST + 1s Polling"| Routes
    ApiRepo --> PG
    ApiSvc -->|"Read Checkpoints"| PG
    QueueAdapter -->|"Enqueue Jobs"| Redis
    Redis -->|"Dequeue Jobs"| ArqJobs
    WorkerSvc --> PG
    Graph -->|"Superstep Checkpoints"| PG
    Adapters --> PG
    Adapters --> Redis
    Adapters --> Pinecone
    Adapters --> Gemini
    WorkerSvc -.->|"Flush per Job"| Langfuse
    Adapters -.->|"@observe Spans"| Langfuse
```

---

## LangGraph Workflow Architecture

```mermaid
flowchart TD
    START(["START"]) --> extract["extract\n(GeminiInvoiceExtractor)"]
    extract -->|"po_number missing & retry < max_retries"| extract
    extract -->|"po_number found (parallel fan-out)"| audit["audit\n(Postgres PO -> state.po_record +\nPinecone RAG + GeminiContractAuditor)"]
    extract -->|"po_number found (parallel fan-out)"| risk["risk\n(Fraud & duplicate check)"]
    extract -->|"retries exhausted"| validate["validate\n(Pluggable Rules Engine:\nPO, math, limits, contract, risk)"]
    audit --> validate
    risk --> validate
    validate -->|"APPROVED (all rules pass)"| pay["pay\n(RedisPaymentLock NX EX\nkeyed on thread_id)"]
    validate -->|"ESCALATE (aggregates all failures)"| escalate["escalate\n(LangGraph interrupt\nwith all validation_errors)"]
    escalate -->|"HUMAN_APPROVED"| pay
    escalate -->|"REJECTED"| END(["END"])
    pay -->|"PAID / DUPLICATE_BLOCKED"| END
```

- **Separation of Concerns (LLM vs. Deterministic Code)**: `GeminiContractAuditor` (`PROMPT_VERSION = "v2"`) evaluates **only** unstructured vendor contract clauses. All arithmetic and structured checks (`PoPresent`, `PoExistsAndOpen`, `PoVendorMatchesInvoice`, `TotalWithinPoMaxAmount`, `LineItemsSumToTotal`, `TotalBelowAutoApproveLimit`, `ContractCompliant`, `RiskBelowThreshold`) run deterministically in `src/domain/rules.py`, aggregating every failure reason for human reviewers.
- **Pooled Checkpointing**: `PostgresSaver(conn=db_pool)` shares the `psycopg_pool.ConnectionPool` (`autocommit=True`, `prepare_threshold=0`, `row_factory=dict_row`) and saves state after every graph superstep, powering both durable pause/resume and live UI step progress (`active_nodes`).
- **Idempotency**: `RedisPaymentLock` acquires an atomic Redis lock (`SET payment:idempotency:{thread_id} LOCKED NX EX <ttl>`) while `WorkflowService` enforces row-locked state-machine transitions (`409 Conflict` on duplicate runs).

---

## Sequence Diagrams

### 1. Happy Path — Async Auto-Approve & Live Step Polling

```mermaid
sequenceDiagram
    actor User
    participant UI as React UI
    participant API as FastAPI (src/api)
    participant PG as PostgreSQL
    participant Redis as Redis / Arq
    participant Worker as Arq Worker (src/worker)
    participant AI as Gemini & Pinecone

    User->>UI: Submit invoice
    UI->>API: POST /threads/{id}/run
    API->>PG: BEGIN / SELECT ... FOR UPDATE (NEW -> RUNNING)
    PG-->>API: Locked & updated
    API->>Redis: Enqueue run_invoice_job(id, raw_text)
    API-->>UI: 202 Accepted (status: RUNNING, active_nodes: ["extract"])

    par Live UI Polling (every 1s)
        loop While status == RUNNING
            UI->>API: GET /threads/{id}
            API->>PG: Read workflow_threads + latest LangGraph checkpoint
            API-->>UI: status: RUNNING, active_nodes, partial state cards
        end
    and Background Worker Execution
        Redis->>Worker: Deliver run_invoice_job
        Worker->>AI: extract_node (Gemini structured output)
        Worker->>PG: Checkpoint superstep 1 (next: audit, risk)
        Worker->>PG: audit_node: fetch purchase_orders -> po_record
        Worker->>AI: audit_node: Pinecone search + Gemini contract audit
        Worker->>PG: Checkpoint superstep 2 (next: validate)
        Worker->>Worker: validate_node: run all 8 deterministic rules -> APPROVED
        Worker->>Redis: pay_node: SET payment:idempotency:{id} NX EX
        Worker->>PG: Checkpoint final (PAID) & UPDATE workflow_threads = PAID
        Worker->>Worker: Flush Langfuse traces
    end

    UI->>API: GET /threads/{id}
    API-->>UI: 200 OK (status: PAID, full state)
    Note over UI: Polling stops and final PAID state is displayed
```

### 2. Escalation & Human-in-the-Loop Resume

```mermaid
sequenceDiagram
    actor Reviewer
    participant UI as React UI
    participant API as FastAPI (src/api)
    participant PG as PostgreSQL
    participant Redis as Redis / Arq
    participant Worker as Arq Worker (src/worker)

    Note over Worker: validate_node collects all rule failures (e.g. PO overrun + surcharge cap)
    Worker->>Worker: escalate_node calls LangGraph interrupt(discrepancies)
    Worker->>PG: Persist interrupt checkpoint & UPDATE status = AWAITING_REVIEW
    Worker->>Worker: Flush Langfuse traces

    UI->>API: GET /threads/{id} (poll)
    API->>PG: Read thread + checkpoint interrupt payload
    API-->>UI: status: AWAITING_REVIEW, interrupt: {vendor_id, total, discrepancies}
    Note over UI: Polling pauses and displays Human Review banner

    Reviewer->>UI: Click "Approve & Pay" (or "Reject Invoice")
    UI->>API: POST /threads/{id}/resume {"decision": "approve"}
    API->>PG: SELECT ... FOR UPDATE (AWAITING_REVIEW -> RUNNING)
    API->>PG: Verify active interrupt exists in checkpoint
    API->>Redis: Enqueue resume_invoice_job(id, "approve")
    API-->>UI: 202 Accepted (status: RUNNING, active_nodes: ["escalate"])

    Redis->>Worker: Deliver resume_invoice_job
    Worker->>Worker: graph.invoke(Command(resume="approve")) -> HUMAN_APPROVED -> pay_node
    Worker->>Redis: SET payment:idempotency:{id} NX EX
    Worker->>PG: Checkpoint final (PAID) & UPDATE status = PAID
    Worker->>Worker: Flush Langfuse traces

    UI->>API: GET /threads/{id} (poll)
    API-->>UI: 200 OK (status: PAID)
```

### 3. Concurrent Request Race Guard (`409`) & Stuck-Job Recovery

```mermaid
sequenceDiagram
    participant C1 as Client A
    participant C2 as Client B
    participant API as FastAPI (WorkflowService)
    participant PG as PostgreSQL

    par Concurrent POST /threads/{id}/run
        C1->>API: POST /threads/{id}/run
        C2->>API: POST /threads/{id}/run
    end

    API->>PG: (A) SELECT ... FOR UPDATE WHERE thread_id = id
    API->>PG: (B) SELECT ... FOR UPDATE (blocks waiting for A)
    PG-->>API: (A) status = NEW (allowed)
    API->>PG: (A) UPDATE status = RUNNING & COMMIT
    API-->>C1: 202 Accepted

    PG-->>API: (B) lock acquired, sees status = RUNNING (not allowed)
    API-->>C2: 409 Conflict ("Cannot transition from RUNNING to RUNNING")

    Note over API,PG: Later — if worker crashes and updated_at exceeds stuck_running_timeout_seconds
    C1->>API: GET /threads/{id}
    API->>PG: Detect stale RUNNING -> UPDATE status = FAILED, error_message = "Workflow timed out..."
    API-->>C1: 200 OK (status: FAILED, error: "Workflow timed out...")
    Note over C1: User can now retry POST /threads/{id}/run (FAILED -> RUNNING allowed)
```

### 4. Safe Idempotent Thread Deletion

```mermaid
sequenceDiagram
    participant UI as React UI
    participant API as FastAPI (WorkflowService)
    participant CP as PostgresSaver
    participant PG as PostgreSQL

    UI->>API: DELETE /threads/{id}
    API->>PG: Verify thread exists (else 404)
    API->>CP: delete_thread(id) [idempotent checkpoint cleanup first]
    CP->>PG: DELETE FROM checkpoints / checkpoint_blobs / checkpoint_writes
    API->>PG: DELETE FROM workflow_threads (cascades workflow_decisions)
    API-->>UI: 200 OK {"message": "Thread deleted", "thread_id": id}
    Note over API,PG: Deleting checkpoints before the row ensures partial failures are safely retryable
```

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Orchestration | LangGraph (`StateGraph`, `interrupt`, `Command`, pooled `PostgresSaver`) |
| LLM & Embeddings | Google Gemini (`gemini-3.5-flash-lite`, `models/gemini-embedding-001`) via `langchain-google-genai` |
| Vector Search | Pinecone Local (Docker) |
| Relational DB & Migrations | PostgreSQL 16 (`psycopg[binary]`, `psycopg_pool.ConnectionPool`, **Alembic**) |
| Job Queue & Idempotency | Redis 7 (**Arq** async worker + `redis-py` atomic `NX EX` lock) |
| API Server & Config | FastAPI + Pydantic v2 + `pydantic-settings` |
| Observability | Langfuse (`langfuse.langchain.CallbackHandler`, `@observe`, `propagate_attributes`) |
| Frontend SPA | React 19 + Vite (`invoice-agent-ui`) |
| Package Manager | `uv` (Python >= 3.12), `npm` (Frontend) |

---

## Project Structure

```text
invoice-agent-orchestrator/
├── alembic/
│   ├── env.py                  # Loads Settings.database_url for migrations
│   └── versions/               # 0001 workflow_threads, 0002 workflow_decisions, 0003 error_message
├── alembic.ini                 # Alembic migration config
├── docker-compose.yml          # Local Postgres, Redis, and Pinecone Local services
├── pyproject.toml              # Project dependencies (uv)
├── invoice-agent-ui/           # React + Vite SPA with live 1s polling & HITL UI
│   └── src/App.jsx
├── scripts/
│   ├── demo_cli.py             # Interactive CLI runner reusing create_container()
│   ├── seed_postgres.py        # Seeds sample purchase_orders rows in PostgreSQL
│   └── seed_pinecone.py        # Embeds and upserts sample vendor contract clauses
├── tests/
│   └── test_workflow.py        # Offline unit tests using in-memory fakes (33 tests)
└── src/
    ├── core/                   # App-wide config, DI container & errors
    │   ├── config.py           # pydantic-settings BaseSettings & logging setup
    │   ├── container.py        # Composition root (pooled clients, adapters, checkpointer, services)
    │   └── errors.py           # Domain exceptions (ThreadNotFoundError, InvalidTransitionError)
    ├── domain/                 # Pure domain layer (zero framework/DB imports)
    │   ├── enums.py            # WorkflowStatus & Decision StrEnums
    │   ├── schemas.py          # Pydantic models (LineItem, ExtractedInvoice, PurchaseOrder, AuditResult)
    │   ├── ports.py            # Narrow Protocol interfaces (Extractor, Auditor, PORepo, Search, Lock, JobQueue)
    │   └── rules.py            # Pluggable deterministic & compliance validation rules engine
    ├── workflow/               # LangGraph orchestration layer
    │   ├── state.py            # Typed InvoiceState, sub-dicts & new_invoice_state()
    │   ├── prompts.py          # Versioned system/human prompt templates (v2)
    │   ├── nodes.py            # Graph nodes receiving narrow protocol/rule dependencies
    │   └── graph.py            # GraphDeps & StateGraph builder/routers
    ├── adapters/               # Concrete Gemini, Postgres PO, Pinecone, Redis Lock, and Arq adapters
    ├── repositories/           # ThreadRepository protocol & PostgresThreadRepository (FOR UPDATE locking)
    ├── services/               # WorkflowService (lifecycle, guards, enqueue/execute, reconciliation)
    ├── api/                    # FastAPI transport layer (app, deps, DTOs, route modules)
    │   ├── app.py
    │   ├── deps.py
    │   ├── dto.py
    │   └── routes/             # health.py, threads.py
    └── worker/                 # Arq background worker entrypoint
        └── main.py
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

### 5. Run database migrations & seed sample data
```bash
# Apply Alembic migrations (workflow_threads, workflow_decisions, error_message)
uv run alembic upgrade head

# Seed PostgreSQL purchase_orders (PO-8841, PO-9002 for VEND-101)
uv run python -m scripts.seed_postgres

# Seed Pinecone Local vendor-contracts index with sample VEND-101 clauses
uv run python -m scripts.seed_pinecone
```

---

## Running the Project

### Option A: CLI demo (`scripts/demo_cli.py`)
Runs a sample invoice end-to-end, pauses at `interrupt()` if flagged, prompts for `approve` / `reject` in the terminal, and resumes from the Postgres checkpoint:

```bash
uv run python -m scripts.demo_cli
```

### Option B: FastAPI server (`src/api/app.py`) + Arq background worker (`src/worker/main.py`)
Starts the API server (`202 Accepted` async job dispatch) and the Arq worker process (executes LangGraph pipelines off the HTTP request path):

```bash
# Terminal 1: FastAPI API server
uv run uvicorn src.api.app:app --reload

# Terminal 2: Arq Redis background worker
uv run arq src.worker.main.WorkerSettings
```

CORS is preconfigured for `http://localhost:5173` (overridable via `CORS_ORIGINS`).

### Option C: React SPA (`invoice-agent-ui`)
The `invoice-agent-ui` directory contains a React + Vite single-page application that connects to the FastAPI backend at `http://localhost:8000`.

1. Start the FastAPI server and Arq worker (Option B above) so the API is listening on `http://localhost:8000` and background jobs are processed.
2. Install frontend dependencies and start the Vite dev server:
   ```bash
   cd invoice-agent-ui
   npm install
   npm run dev
   ```
3. Open `http://localhost:5173` in your browser.

**UI capabilities (`src/App.jsx`):**
- Create, select, and delete invoice workflow threads in the left sidebar.
- Submit raw invoice text (pre-populated with a sample `VEND-101` / `PO-8841` invoice) — returns `202 Accepted` and polls `GET /threads/{id}` every second showing live graph step progress (`active_nodes`) as checkpoints land.
- Inspect the live workflow state, extracted fields, PO record, contract audit, and risk results.
- Approve or reject paused workflows when LangGraph triggers a human-in-the-loop `interrupt()`, or retry `FAILED` runs.

Other available npm scripts in `invoice-agent-ui/`:
- `npm run build` — build production assets
- `npm run preview` — preview the production build locally
- `npm run lint` — run ESLint

---

## API Endpoints

| Method | Path | Status | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | `200` | Liveness probe |
| `GET` | `/ready` | `200` / `503` | Readiness probe verifying PostgreSQL (`SELECT 1`) and Redis (`PING`) |
| `GET` | `/threads` | `200` | List all invoice workflow threads (newest first) |
| `POST` | `/threads` | `200` | Create a new thread (`{"title": "..."}`) |
| `GET` | `/threads/{thread_id}` | `200` / `404` | Get live state, `active_nodes`, pending `interrupt`, and `error` (reconciles stale status & detects stuck `RUNNING` timeouts) |
| `DELETE` | `/threads/{thread_id}` | `200` / `404` | Idempotently delete LangGraph checkpoints first, then the thread row |
| `POST` | `/threads/{thread_id}/run` | `202` / `404` / `409` / `422` | Enqueue an async workflow run on `{"raw_invoice_text": "..."}` (allowed only from `NEW` or `FAILED`) |
| `POST` | `/threads/{thread_id}/resume` | `202` / `404` / `409` / `422` | Enqueue an async resume with `{"decision": "approve" \| "reject"}` (allowed only from `AWAITING_REVIEW`) |

---

## Database Tables

- **`workflow_threads`** (managed by Alembic migrations `0001` & `0003`): thread metadata (`thread_id`, `title`, `status`, `created_at`, `updated_at`, `error_message`).
- **`workflow_decisions`** (managed by Alembic migration `0002`): audit trail table for human review decisions (`id`, `thread_id`, `decision`, `reviewer`, `comment`, `decided_at`).
- **`purchase_orders`** (created by `scripts/seed_postgres.py`): sample ERP purchase orders (`po_number`, `vendor_id`, `max_amount`, `status`).
- **LangGraph checkpoint tables** (created by `checkpointer.setup()`): `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, and `checkpoint_migrations`.

---

## Observability (Langfuse)

Langfuse (`langfuse>=5.3.0`) traces both LangGraph/Gemini calls and adapter-level spans:

- **Worker Execution Tracing (`src/services/workflow.py` & `src/worker/main.py`)**:
  - `execute_run` and `execute_resume` attach a fresh `CallbackHandler()` (from `langfuse.langchain`) via `config["callbacks"]`.
  - `with propagate_attributes(session_id=thread_id, tags=[...])` groups initial runs (`["invoice-pipeline", "run"]`) and resumes (`["invoice-pipeline", "resume"]`) under the same `session_id`.
  - `src/worker/main.py` flushes Langfuse after each job completes (`get_client().flush()`) and on worker shutdown; `src/api/app.py` flushes on FastAPI `lifespan` shutdown.
- **Adapter-Level Instrumentation (`src/adapters/`)**:
  - `PineconeContractSearch.search` → `@observe(name="pinecone_contract_search", as_type="retriever")`
  - `PostgresPurchaseOrderRepository.get` → `@observe(name="postgres_po_lookup", as_type="span")`
  - `RedisPaymentLock.acquire` → `@observe(name="redis_idempotency_lock", as_type="span")`

---

## Testing

Run the offline unit test suite (uses lightweight in-memory fakes with `LANGFUSE_TRACING_ENABLED=false` and strict msgpack verification):

```bash
LANGGRAPH_STRICT_MSGPACK=true uv run python -m unittest discover -s tests -v
```
