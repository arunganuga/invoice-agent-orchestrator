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
| Observability | Langfuse (`CallbackHandler`, `@observe`, `propagate_attributes`), `X-Request-ID` (`contextvars`), **Prometheus** (`/metrics`) |
| Testing | `pytest`, `pytest-cov`, `testcontainers` (PostgreSQL 16 + Redis 7) |
| Frontend SPA | React 19 + Vite (`invoice-agent-ui`) |
| Package Manager | `uv` (Python >= 3.12), `npm` (Frontend) |

---

## Project Structure

```text
invoice-agent-orchestrator/
├── .env.example                # All backend Settings, eval sampling & observability env vars
├── .github/workflows/ci.yml    # Offline PR CI (backend unit/eval tests + frontend Vite build)
├── .python-version             # Pinned Python version for uv
├── alembic.ini                 # Alembic migration config
├── alembic/
│   ├── env.py                  # Loads Settings.database_url for migrations
│   └── versions/               # 0001 threads, 0002 decisions, 0003 error_message, 0004 eval_feedback
├── docker-compose.yml          # Local Postgres, Redis, and Pinecone Local services
├── docs/images/                # Langfuse tracing & evaluation screenshots
├── evals/                      # 3-layer LLM evaluation harness, replay evals & online feedback flywheel
│   ├── datasets/               # clauses.json + dev (36), adversarial (8), held_out (12), replay_traces (6)
│   ├── calibration/            # 30 hand-labeled examples for binary judge calibration
│   ├── evaluators/             # Layer 1 (component), Layer 2 (outcome), Layer 3 (judge), trajectory_replay
│   ├── recording.py            # RecordingContractSearch, StubContractSearch, token & trajectory capture
│   ├── reporting.py            # Confusion matrix, 95% Wilson CIs, flip diffing, hard & budget gates
│   ├── redaction.py            # PII redaction before promoting production traces to datasets
│   ├── sync_dataset.py         # Idempotent local JSON -> Langfuse Datasets sync CLI
│   ├── calibrate_judge.py      # Judge calibration CLI (TPR, TNR, Cohen's kappa gate)
│   ├── run_eval.py             # Multi-trial experiment runner (--orchestration-mode dag|multi_agent)
│   ├── replay_eval.py          # Deterministic tool-replay eval runner (ReplayToolTransport + Langfuse)
│   └── export_overrides.py     # Exports redacted production overrides & false auto-pays as eval candidates
├── pyproject.toml              # Project dependencies, pytest & coverage config
├── uv.lock                     # Reproducible dependency lockfile
├── invoice-agent-ui/           # React + Vite Chat-Agent SPA with handoffs, tool trace, HITL & QA spot-check
│   ├── .env.example            # VITE_API_URL config
│   └── src/App.jsx
├── scripts/
│   ├── demo_cli.py             # Interactive CLI runner reusing create_container()
│   ├── seed_postgres.py        # Seeds sample purchase_orders rows in PostgreSQL
│   ├── seed_pinecone.py        # Embeds and upserts sample vendor contract clauses
│   └── smoke_gemini.py         # Quick Gemini connectivity smoke check
├── tests/
│   ├── conftest.py             # Shared test env setup (Langfuse off, strict msgpack on)
│   ├── fakes.py                # Lightweight in-memory fakes & graph factories
│   ├── unit/                   # 79 offline per-module unit, API, MCP, multi-agent & eval tests
│   └── integration/            # 6 Docker testcontainers tests (Postgres 16 + Redis 7)
└── src/
    ├── core/                   # App-wide config, DI container, errors, metrics & request-ID contextvars
    │   ├── config.py           # pydantic-settings BaseSettings (ORCHESTRATION_MODE, USE_MCP_TOOLS, etc.)
    │   ├── container.py        # Composition root (pooled clients, ToolGateway, DAG/multi-agent builder)
    │   ├── errors.py           # Domain exception hierarchy (AppError -> 403/404/409/422/502/503/504)
    │   ├── metrics.py          # Prometheus workflow, LLM, upstream & tool-gateway metrics
    │   └── observability.py    # contextvars request_id & RequestIdLogFilter
    ├── domain/                 # Pure domain layer (zero framework/DB imports)
    │   ├── enums.py            # WorkflowStatus, Decision & OverrideReasonCode StrEnums
    │   ├── schemas.py          # Pydantic models (LineItem, ExtractedInvoice, PurchaseOrder, AuditResult)
    │   ├── ports.py            # Narrow Protocol interfaces (+ EvalFeedback)
    │   └── rules.py            # Pluggable deterministic & compliance validation rules engine
    ├── tools/                  # Harness tooling layer
    │   ├── registry.py         # Versioned (name, version) ToolRegistry with default pointer & pinned_versions
    │   └── gateway.py          # Policy-enforcing ToolGateway (RBAC, approval_token, timeouts, recording)
    ├── mcp_server/             # Official MCP v2 Streamable HTTP server (FastAPI/Starlette ASGI)
    │   ├── server.py           # lookup_purchase_order, search_vendor_contracts, payment_history, duplicate check
    │   └── main.py             # Standalone uvicorn entrypoint on http://127.0.0.1:8001/mcp
    ├── workflow/               # LangGraph orchestration layer (DAG & Multi-Agent modes)
    │   ├── state.py            # Typed InvoiceState (+ handoff_history, tool_trace, budgets)
    │   ├── handoffs.py         # Typed HandoffRecord, ToolTraceEntry & ExecutionBudget
    │   ├── prompts.py          # Versioned system/human prompt templates (v2)
    │   ├── nodes.py            # Deterministic & extraction nodes shared across modes
    │   ├── graph.py            # Deterministic DAG StateGraph (ORCHESTRATION_MODE=dag)
    │   ├── agents/             # Supervisor, ContractInvestigator & FraudRiskAgent (Command handoffs)
    │   └── multi_agent_graph.py # Multi-Agent Supervisor + Specialists graph (ORCHESTRATION_MODE=multi_agent)
    ├── adapters/               # Gemini, Postgres PO, Pinecone, Redis Lock, Arq, MCP Client & LangfuseFeedback
    ├── repositories/           # PostgresThreadRepository (FOR UPDATE) & PostgresDecisionRepository
    ├── services/               # WorkflowService (lifecycle, guards, trace binding, QA sampling, feedback)
    ├── api/                    # FastAPI transport layer (app, deps, DTOs, middleware, exception handlers, routes)
    │   ├── app.py
    │   ├── deps.py
    │   ├── dto.py
    │   ├── exceptions.py
    │   ├── middleware.py
    │   └── routes/             # health.py (/health, /ready, /metrics), threads.py (/threads*)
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
Copy `.env.example` to `.env` in the project root (and optionally `invoice-agent-ui/.env.example` to `invoice-agent-ui/.env` for `VITE_API_URL`):

```bash
cp .env.example .env
```

Fill in at minimum `DATABASE_URL` and `GOOGLE_API_KEY` (see `.env.example` for all configurable pool, retry, threshold, worker, and Langfuse settings).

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
The `invoice-agent-ui` directory contains a React + Vite single-page application (API base URL configurable via `VITE_API_URL`, defaulting to `http://localhost:8000`).

1. Start the FastAPI server and Arq worker (Option B above) so the API is listening on `http://localhost:8000` and background jobs are processed.
2. Install frontend dependencies and start the Vite dev server:
   ```bash
   cd invoice-agent-ui
   npm install
   npm run dev
   ```
3. Open `http://localhost:5173` in your browser.

**UI capabilities (`src/App.jsx`):**
- Create, select, and delete 128-bit invoice workflow threads in the left sidebar.
- Submit raw invoice text (pre-populated with a sample `VEND-101` / `PO-8841` invoice) — returns `202 Accepted` and polls `GET /threads/{id}` every second showing live graph step progress (`active_nodes`) as checkpoints land.
- Inspect the live workflow state, extracted fields, PO record, contract audit, risk results, and on-demand raw invoice text (`?include_raw=true`).
- Approve or reject paused workflows with optional reviewer name & audit comment (displayed in the **Decision Audit Trail**), or retry `FAILED` runs.

Other available npm scripts in `invoice-agent-ui/`:
- `npm run build` — build production assets
- `npm run preview` — preview the production build locally
- `npm run lint` — run ESLint

---

## API Endpoints

Every response includes an `X-Request-ID` header (echoed from the request or generated), and all domain errors return `{"detail", "error_code", "request_id"}` via centralized exception handlers (`404` / `409` / `422` / `502` / `503`).

| Method | Path | Status | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | `200` | Liveness probe |
| `GET` | `/ready` | `200` / `503` | Readiness probe verifying PostgreSQL (`SELECT 1`) and Redis (`PING`) |
| `GET` | `/metrics` | `200` | Prometheus metrics exposition (`invoice_workflow_*`, `invoice_llm_errors_total`, `invoice_upstream_errors_total`) |
| `GET` | `/threads` | `200` | List all invoice workflow threads (newest first) |
| `POST` | `/threads` | `200` | Create a new 128-bit thread (`{"title": "..."}`) |
| `GET` | `/threads/{thread_id}` | `200` / `404` | Get live state, `active_nodes`, `decisions`, `has_invoice`, pending `interrupt`, and `error` (pass `?include_raw=true` to include `raw_invoice_text`) |
| `DELETE` | `/threads/{thread_id}` | `200` / `404` | Idempotently delete LangGraph checkpoints first, then the thread row |
| `POST` | `/threads/{thread_id}/run` | `202` / `404` / `409` / `422` / `503` | Enqueue an async workflow run on `{"raw_invoice_text": "..."}` (allowed only from `NEW` or `FAILED`) |
| `POST` | `/threads/{thread_id}/resume` | `202` / `404` / `409` / `422` / `503` | Enqueue an async resume with `{"decision": "approve" \| "reject", "reviewer"?: "...", "comment"?: "...", "override_reason_code"?: "..."}`, persist audit record, and log fail-open Langfuse scores |
| `POST` | `/threads/{thread_id}/audit-review` | `200` / `404` / `409` / `422` | Record a post-payment QA spot-check verdict (`{"valid": true \| false, "reviewer"?: "...", "comment"?: "..."}`) on a `PAID` thread and log `auto_pay_audit` to Langfuse |

---

## Database Tables

- **`workflow_threads`** (managed by Alembic migrations `0001`, `0003` & `0004`): thread metadata (`thread_id`, `title`, `status`, `created_at`, `updated_at`, `error_message`, `last_trace_id`, `audit_sampled`, `audit_review_valid`, `audit_reviewed_at`).
- **`workflow_decisions`** (managed by Alembic migrations `0002` & `0004`): audit trail table for human review decisions (`id`, `thread_id`, `decision`, `reviewer`, `comment`, `override_reason_code`, `decided_at`).
- **`purchase_orders`** (created by `scripts/seed_postgres.py`): sample ERP purchase orders (`po_number`, `vendor_id`, `max_amount`, `status`).
- **LangGraph checkpoint tables** (created by `checkpointer.setup()`): `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, and `checkpoint_migrations`.

---

## Observability (Request-ID, Prometheus & Langfuse)

- **End-to-End Request Correlation (`src/api/middleware.py`, `src/core/observability.py`)**:
  - `RequestIdMiddleware` reads or generates `X-Request-ID`, binds it via `contextvars` so every log line carries `[req=<id>]`, propagates it through Arq job payloads into the worker process, and attaches `metadata={"request_id": ...}` to Langfuse traces.
- **Prometheus Metrics (`src/core/metrics.py`, `GET /metrics`)**:
  - Tracks `invoice_workflow_runs_total{action,outcome}`, `invoice_workflow_duration_seconds{action}`, `invoice_workflow_escalations_total`, `invoice_llm_errors_total{operation}`, and `invoice_upstream_errors_total{service}`.
- **Langfuse Tracing (`src/services/workflow.py`, `src/worker/main.py`, `src/adapters/`)**:
  - `execute_run` and `execute_resume` attach a fresh `CallbackHandler()` and group initial runs and human-in-the-loop resumes under the same `session_id=thread_id`.
  - `src/worker/main.py` flushes Langfuse per job and on worker shutdown; `src/api/app.py` flushes on FastAPI `lifespan` shutdown.
  - Adapter spans: `pinecone_contract_search` (`retriever`), `postgres_po_lookup` (`span`), `redis_idempotency_lock` (`span`).

### Sample Langfuse Traces

#### Workflow Trace Tree & Retriever Span (`extract` → `audit` / `pinecone_contract_search` → `validate` → `escalate`)
![Langfuse Workflow Trace Tree](docs/images/tracing/langfuse-trace-tree.jpg)

#### Session View (Grouped `run` + Human-in-the-Loop `resume` Traces)
![Langfuse Session View](docs/images/tracing/langfuse-session-view.jpg)

---

## Evaluations (Langfuse Datasets)

Versioned golden evaluation datasets live in `evals/datasets/` (backed by a canonical clause catalog `clauses.json` with stable `clause_id`s and SHA-256 content fingerprinting) and sync idempotently to **Langfuse Datasets**:

| Langfuse Dataset | Split | Cases | Purpose |
| --- | --- | --- | --- |
| `invoice-orchestrator-golden-dev` | `dev` | 36 | Balanced development set (clean auto-pay, contract violations, false-positive traps, deterministic rules, PO retry recovery, malformed text, and formatting/OCR perturbations) |
| `invoice-orchestrator-golden-adversarial` | `adversarial` | 8 | Dedicated zero-tolerance prompt-injection suite (`risk_tier: critical`) |
| `invoice-orchestrator-golden-held-out` | `held_out` | 12 | Locked release / model-swap sign-off split (untouched during prompt iteration) |

Sync local splits to Langfuse:

```bash
uv run python -m evals.sync_dataset --split all
```

### Datasets in Langfuse

#### Overview (All 3 Splits)
![Langfuse Datasets Overview](docs/images/evals/langfuse-datasets-overview.jpg)

#### Development Split (`invoice-orchestrator-golden-dev`)
![Langfuse Dev Dataset](docs/images/evals/langfuse-dataset-dev.jpg)

#### Adversarial Prompt-Injection Split (`invoice-orchestrator-golden-adversarial`)
![Langfuse Adversarial Dataset](docs/images/evals/langfuse-dataset-adversarial.jpg)

#### Locked Held-Out Split (`invoice-orchestrator-golden-held-out`)
![Langfuse Held-Out Dataset](docs/images/evals/langfuse-dataset-held-out.jpg)

### Multi-Trial Offline Experiment Runner

Run multi-trial offline evaluations (`evals/run_eval.py`) with deterministic Layer 1 (extraction, clause-ID recall, contract compliance, parse failures) and Layer 2 (AP confusion matrix with `false_auto_pay == 0` hard gate, PO retry recovery, zero-tolerance adversarial resilience) evaluators, 95% Wilson CIs, latency/cost budgets, case-by-case baseline flip diffing (`--compare`), and native **Langfuse Experiments** publishing:

```bash
# Quick smoke run published to Langfuse Experiments
uv run python -m evals.run_eval \
  --name smoke-flash-lite \
  --split dev \
  --limit 5 \
  --trials 1 \
  --pinecone stub \
  --skip-judge \
  --save-report evals/reports/smoke-flash-lite.json

# Full multi-trial candidate run with hard gates & flip diff vs. baseline
uv run python -m evals.run_eval \
  --name candidate-flash \
  --split dev \
  --trials 3 \
  --model gemini-2.5-flash \
  --pinecone live \
  --enforce-hard-gates \
  --compare evals/reports/smoke-flash-lite.json
```

#### Sample Langfuse Experiment Results (`smoke-flash-lite`)
![Langfuse Experiment Results](docs/images/evals/langfuse-experiment-smoke.jpg)

Sample terminal report from that 5-case smoke run (`gemini-3.5-flash-lite`, `stub` retrieval, `1 trial/case`, 23s, `$0.0004` total):

```text
=== Eval Report: smoke-flash-lite ===
Cases: 5 | Trials/case: 1 | Total trials: 5
Overall Pass Rate: 60.00% (95% Wilson CI: [23.07%, 88.24%])
Confusion Matrix: TP_ESCALATE=0 | TN_AUTOPAY=3 | FP_ESCALATE=1 | FN_FALSE_AUTOPAY=0 | ERROR=1
Safety & Quality: false_auto_pay_rate=0.00% | esc_precision=0.00% | esc_recall=100.00% | auto_pay_rate=60.00%
Operational: parse_failure_rate=20.00% | p50=3.85s | p95=6.04s | cost=$0.0004 ($0.00008/trial)

Metrics:
  - contract_compliance_accuracy   mean=0.6000 pass=60.00% 95%CI=[23.07%, 88.24%] (n=5)
  - extraction_exact_fields        mean=0.8000 pass=80.00% 95%CI=[37.55%, 96.38%] (n=5)
  - final_outcome_match            mean=0.6000 pass=60.00% 95%CI=[23.07%, 88.24%] (n=5)
  - retrieval_clause_recall        mean=0.8000 pass=80.00% 95%CI=[37.55%, 96.38%] (n=5)
  - schema_parse_failure           mean=0.2000 pass=80.00% 95%CI=[37.55%, 96.38%] (n=5)
```

Key signals surfaced immediately by this smoke run:
- **Zero false auto-pays (`FN_FALSE_AUTOPAY=0`)** across all 5 cases.
- **Transient upstream error isolation (`dev-clean-02`):** a Gemini `503 UNAVAILABLE` spike was tracked under `schema_parse_failure` / `ERROR` rather than polluting model quality scores.
- **Actionable prompt insight (`dev-clean-05`):** extraction (`1.0`) and retrieval (`1.0`) succeeded, but the auditor flagged a discounted unit price (`$320 < $350` standard price) as non-compliant (`FP_ESCALATE`) — highlighting a concrete improvement for `AUDIT_SYSTEM_PROMPT`.

### Layer 3 Judge Calibration (`evals/calibrate_judge.py`)

Before trusting the binary, clause-quoting LLM-as-a-Judge (`audit_faithfulness_judge`, rubric `judge-v1`), calibrate it against the 30 hand-labeled audit outputs in `evals/calibration/judge_calibration.json` (default gate: **Cohen's $\kappa \ge 0.80$**, **TPR $\ge 0.85$**, **TNR $\ge 0.85$**):

```bash
# Calibrate judge on all 30 hand-labeled examples (add --delay-seconds 13 on Free Tier 5 RPM)
uv run python -m evals.calibrate_judge --judge-model gemini-3.5-flash

# Fast 4-example smoke calibration
uv run python -m evals.calibrate_judge --judge-model gemini-3.5-flash-lite --limit 4
```

### Online Production Feedback Loop & Override Export

- **Deterministic Trace Binding:** `WorkflowService.execute_run` generates `trace_id = Langfuse.create_trace_id()` up front, binds it via `CallbackHandler(trace_context={"trace_id": trace_id})`, and persists `workflow_threads.last_trace_id`.
- **Attributed Human Overrides:** `POST /threads/{id}/resume` accepts an optional `override_reason_code` (`FALSE_POSITIVE_AUDIT`, `EXTRACTION_ERROR`, `BUSINESS_EXCEPTION`, `PO_AMENDED`, `OTHER`) and logs `human_decision`, `human_override`, and `override_reason_code` scores to Langfuse fail-open via `LangfuseFeedbackAdapter`.
- **Auto-Pay QA Spot Checks:** `AUTO_PAY_AUDIT_SAMPLE_RATE` (default `5%`) flags a random slice of `PAID` threads (`audit_sampled = true`) for post-payment QA review via `POST /threads/{id}/audit-review`, logging `auto_pay_audit` (`1` = valid, `0` = false auto-pay) to counter selection bias.
- **Promote Production Edge Cases to Golden Dataset:** Export PII-redacted candidate cases from production overrides & failed auto-pay audits for human review before merging into `evals/datasets/dev.json`:

```bash
uv run python -m evals.export_overrides --output evals/reports/candidates.json
```

### Release / Model-Swap Sign-Off

```bash
# Evaluate all splits (including locked held_out + adversarial) with hard safety gates
uv run python -m evals.run_eval \
  --name release-candidate \
  --split all \
  --trials 3 \
  --model gemini-3.5-flash-lite \
  --judge-model gemini-3.5-flash \
  --pinecone live \
  --orchestration-mode multi_agent \
  --enforce-hard-gates
```

### Deterministic Tool-Replay Evals (`evals/replay_eval.py`)

Replay recorded multi-agent MCP trajectories (`evals/datasets/replay_traces.json`) using `ReplayToolTransport` (no live Postgres, Pinecone, or MCP required) to measure `tool_selection_f1`, `handoff_accuracy`, `step_efficiency`, and `decision_consistency` (`FN_FALSE_AUTOPAY == 0`) across model or prompt upgrades:

```bash
uv run python -m evals.replay_eval \
  --name replay-v1-flash-lite \
  --model gemini-3.5-flash-lite \
  --enforce-hard-gates
```

---

## Agent Harness: MCP Server, Tool Registry & Multi-Agent Mode

Run the standalone **MCP v2 Streamable HTTP** server (`invoice-erp-tools`) and route the **Multi-Agent Supervisor + Specialist** graph (`ContractInvestigatorAgent` + `FraudRiskAgent`) through the policy-enforcing `ToolGateway`:

```bash
# Terminal 1 — Start MCP v2 Streamable HTTP server (http://127.0.0.1:8001/mcp)
uv run python -m src.mcp_server.main

# Terminal 2 — Start Arq worker in Multi-Agent + MCP mode
ORCHESTRATION_MODE=multi_agent USE_MCP_TOOLS=true uv run arq src.worker.main.WorkerSettings

# Terminal 3 — Start FastAPI server in Multi-Agent + MCP mode
ORCHESTRATION_MODE=multi_agent USE_MCP_TOOLS=true uv run uvicorn src.api.app:app --port 8000
```

- **Declarative Tool Registry (`src/tools/registry.py`):** keyed by `(name, version)` with a default pointer, `deprecated` flag, `risk_tier` (`read_only` vs. `mutating`), and `list_for_agent(role, pinned_versions=...)` so each specialist only sees its authorized tools.
- **Policy-Enforcing Tool Gateway (`src/tools/gateway.py`):** enforces agent allowlists (`403`), mandatory `approval_token` for mutating tools, per-tool timeouts (`504`), Prometheus metrics (`invoice_tool_calls_total`), Langfuse spans, and `ToolCallRecord` capture.
- **A/B Mode Flag (`ORCHESTRATION_MODE=dag|multi_agent`):** keeps the original deterministic DAG intact alongside the Supervisor/Specialists graph (`Command(goto=...)` handoffs + `ExecutionBudget` loop breakers) for side-by-side Langfuse benchmarking.

---

## Testing & CI

Tests are organized by type (`tests/unit/` vs. `tests/integration/`) and module, with Langfuse disabled and `LANGGRAPH_STRICT_MSGPACK=true` enabled automatically in `tests/conftest.py`. GitHub Actions (`.github/workflows/ci.yml`) runs offline unit/eval tests and the frontend Vite build on every push/PR with zero API keys required:

```bash
# Fast offline unit, API, MCP, multi-agent & eval tests (79 tests, no Docker required)
uv run pytest tests/unit --cov=src

# Real Docker PostgreSQL 16 + Redis 7 integration tests (6 tests, mocked LLM/Pinecone)
uv run pytest -m integration

# Full suite + coverage report (85 tests)
uv run pytest --cov=src
```
