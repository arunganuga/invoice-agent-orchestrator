from contextlib import asynccontextmanager
import logging

from arq import create_pool
from arq.connections import RedisSettings
from dotenv import load_dotenv

load_dotenv()

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from langfuse import get_client
from pydantic import BaseModel, Field, field_validator

from src.adapters import ArqJobQueue
from src.config import configure_logging, load_settings
from src.container import AppContainer, create_container
from src.domain import Decision, InvalidTransitionError, ThreadNotFoundError
from src.services import WorkflowService

logger = logging.getLogger(__name__)
settings = load_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level)

    arq_pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    try:
        with create_container(settings, job_queue=ArqJobQueue(arq_pool)) as container:
            app.state.container = container
            logger.info("Invoice Agent Orchestrator API started.")
            try:
                yield
            finally:
                logger.info("Shutting down API and flushing Langfuse...")
                get_client().flush()
    finally:
        await arq_pool.aclose()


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


def get_workflow_service(
    container: AppContainer = Depends(get_container),
) -> WorkflowService:
    return container.workflow_service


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


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready(container: AppContainer = Depends(get_container)):
    checks = {"postgres": False, "redis": False}
    try:
        with container.db_pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 AS ok")
                row = cur.fetchone()
                checks["postgres"] = bool(row and row["ok"] == 1)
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
def list_threads(service: WorkflowService = Depends(get_workflow_service)):
    return service.list_threads()


@app.post("/threads")
def create_thread(
    req: CreateThreadReq,
    service: WorkflowService = Depends(get_workflow_service),
):
    return service.create_thread(req.title)


@app.delete("/threads/{thread_id}")
def delete_thread(
    thread_id: str,
    service: WorkflowService = Depends(get_workflow_service),
):
    try:
        return service.delete_thread(thread_id)
    except ThreadNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/threads/{thread_id}")
def get_thread(
    thread_id: str,
    service: WorkflowService = Depends(get_workflow_service),
) -> dict:
    try:
        return service.get_snapshot(thread_id)
    except ThreadNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/threads/{thread_id}/run", status_code=status.HTTP_202_ACCEPTED)
async def run_thread(
    thread_id: str,
    req: RunInvoiceReq,
    service: WorkflowService = Depends(get_workflow_service),
):
    try:
        return await service.enqueue_run(thread_id, req.raw_invoice_text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ThreadNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to enqueue workflow run for thread_id=%s", thread_id)
        raise HTTPException(status_code=500, detail="Failed to enqueue workflow run") from exc


@app.post("/threads/{thread_id}/resume", status_code=status.HTTP_202_ACCEPTED)
async def resume_thread(
    thread_id: str,
    req: ResumeReq,
    service: WorkflowService = Depends(get_workflow_service),
):
    try:
        return await service.enqueue_resume(thread_id, req.decision)
    except ThreadNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to enqueue workflow resume for thread_id=%s", thread_id)
        raise HTTPException(status_code=500, detail="Failed to enqueue workflow resume") from exc
