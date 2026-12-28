from contextlib import asynccontextmanager
import logging
import secrets

from dotenv import load_dotenv

load_dotenv()

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from langfuse import get_client, propagate_attributes
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from pydantic import BaseModel, Field, field_validator

from src.config import configure_logging, load_settings
from src.container import AppContainer, create_container
from src.domain import Decision, WorkflowStatus
from src.graph import build_graph
from src.state import new_invoice_state

logger = logging.getLogger(__name__)
settings = load_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level)

    with create_container(settings) as container:
        with container.db_pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """CREATE TABLE IF NOT EXISTS workflow_threads (
                        thread_id VARCHAR(50) PRIMARY KEY,
                        title TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'NEW',
                        created_at TIMESTAMP DEFAULT NOW()
                    );"""
                )
            conn.commit()

        with PostgresSaver.from_conn_string(settings.database_url) as checkpointer:
            checkpointer.setup()
            app.state.container = container
            app.state.checkpointer = checkpointer
            app.state.graph_app = build_graph(
                deps=container.graph_deps,
                checkpointer=checkpointer,
            )
            logger.info("Invoice Agent Orchestrator API started.")
            try:
                yield
            finally:
                logger.info("Shutting down API and flushing Langfuse...")
                get_client().flush()


app = FastAPI(title="Invoice Agent Orchestrator", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_checkpointer(request: Request) -> PostgresSaver:
    return request.app.state.checkpointer


def get_graph(request: Request):
    return request.app.state.graph_app


class CreateThreadReq(BaseModel):
    title: str = Field(default="New Invoice Review", min_length=1, max_length=200)


class RunInvoiceReq(BaseModel):
    raw_invoice_text: str = Field(..., min_length=1)


class ResumeReq(BaseModel):
    decision: Decision

    @field_validator("decision", mode="before")
    @classmethod
    def normalize_decision(cls, value: str) -> str:
        if isinstance(value, str):
            return value.strip().lower()
        return value


def _ensure_thread_exists(container: AppContainer, thread_id: str) -> None:
    with container.db_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM workflow_threads WHERE thread_id=%s", (thread_id,))
            if cur.fetchone() is None:
                raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found")


def _update_thread_status(container: AppContainer, thread_id: str, status: str) -> None:
    with container.db_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE workflow_threads SET status=%s WHERE thread_id=%s",
                (status, thread_id),
            )
        conn.commit()


def _get_thread_snapshot(graph_app, thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph_app.get_state(config)
    interrupt_data = None

    if snapshot.next and snapshot.tasks and snapshot.tasks[0].interrupts:
        interrupt_data = snapshot.tasks[0].interrupts[0].value

    values = snapshot.values or {}
    status = (
        WorkflowStatus.AWAITING_REVIEW.value
        if interrupt_data
        else values.get("status", WorkflowStatus.NEW.value)
    )
    return {
        "thread_id": thread_id,
        "status": status,
        "state": values,
        "interrupt": interrupt_data,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready(container: AppContainer = Depends(get_container)):
    checks = {"postgres": False, "redis": False}
    try:
        with container.db_pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                checks["postgres"] = cur.fetchone() == (1,)
    except Exception:
        logger.exception("Postgres readiness check failed")

    try:
        checks["redis"] = bool(container.redis.ping())
    except Exception:
        logger.exception("Redis readiness check failed")

    if not all(checks.values()):
        raise HTTPException(status_code=503, detail={"status": "degraded", "checks": checks})

    return {"status": "ready", "checks": checks}


@app.get("/threads")
def list_threads(container: AppContainer = Depends(get_container)):
    with container.db_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT thread_id, title, status, created_at "
                "FROM workflow_threads ORDER BY created_at DESC"
            )
            return [
                {
                    "thread_id": thread_id,
                    "title": title,
                    "status": status,
                    "created_at": created_at.isoformat(),
                }
                for (thread_id, title, status, created_at) in cur.fetchall()
            ]


@app.post("/threads")
def create_thread(req: CreateThreadReq, container: AppContainer = Depends(get_container)):
    thread_id = f"thread-{secrets.token_hex(container.settings.thread_id_bytes)}"
    with container.db_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO workflow_threads(thread_id, title, status) VALUES(%s, %s, %s)",
                (thread_id, req.title, WorkflowStatus.NEW.value),
            )
        conn.commit()

    return {"thread_id": thread_id, "title": req.title, "status": WorkflowStatus.NEW.value}


@app.delete("/threads/{thread_id}")
def delete_thread(
    thread_id: str,
    container: AppContainer = Depends(get_container),
    checkpointer: PostgresSaver = Depends(get_checkpointer),
):
    _ensure_thread_exists(container, thread_id)
    with container.db_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM workflow_threads WHERE thread_id=%s", (thread_id,))
        conn.commit()

    checkpointer.delete_thread(thread_id)
    return {"message": "Thread deleted", "thread_id": thread_id, "deleted": thread_id}


@app.get("/threads/{thread_id}")
def get_thread(
    thread_id: str,
    container: AppContainer = Depends(get_container),
    graph_app=Depends(get_graph),
) -> dict:
    _ensure_thread_exists(container, thread_id)
    return _get_thread_snapshot(graph_app, thread_id)


@app.post("/threads/{thread_id}/run")
def run_thread(
    thread_id: str,
    req: RunInvoiceReq,
    container: AppContainer = Depends(get_container),
    graph_app=Depends(get_graph),
):
    if len(req.raw_invoice_text) > container.settings.max_invoice_chars:
        raise HTTPException(
            status_code=422,
            detail=f"raw_invoice_text exceeds max length of {container.settings.max_invoice_chars} characters",
        )
    _ensure_thread_exists(container, thread_id)
    langfuse_handler = CallbackHandler()
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [langfuse_handler],
    }

    initial_state = new_invoice_state(thread_id=thread_id, raw_invoice_text=req.raw_invoice_text)
    try:
        with propagate_attributes(session_id=thread_id, tags=["invoice-pipeline", "run"]):
            graph_app.invoke(initial_state, config=config)
    except Exception as exc:
        logger.exception("Workflow execution failed for thread_id=%s", thread_id)
        raise HTTPException(status_code=500, detail="Workflow execution failed") from exc

    result = _get_thread_snapshot(graph_app, thread_id)
    _update_thread_status(container, thread_id, result["status"])
    return result


@app.post("/threads/{thread_id}/resume")
def resume_thread(
    thread_id: str,
    req: ResumeReq,
    container: AppContainer = Depends(get_container),
    graph_app=Depends(get_graph),
):
    _ensure_thread_exists(container, thread_id)

    current = _get_thread_snapshot(graph_app, thread_id)
    if current["interrupt"] is None:
        raise HTTPException(status_code=409, detail="Thread is not awaiting human review")

    langfuse_handler = CallbackHandler()
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [langfuse_handler],
    }

    try:
        with propagate_attributes(session_id=thread_id, tags=["invoice-pipeline", "resume"]):
            graph_app.invoke(Command(resume=req.decision.value), config=config)
    except Exception as exc:
        logger.exception("Workflow resume failed for thread_id=%s", thread_id)
        raise HTTPException(status_code=500, detail="Workflow resume failed") from exc

    result = _get_thread_snapshot(graph_app, thread_id)
    _update_thread_status(container, thread_id, result["status"])
    return result
