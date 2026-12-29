import asyncio
from contextlib import ExitStack
import logging

from arq.connections import RedisSettings
from dotenv import load_dotenv
from langfuse import get_client

load_dotenv()

from src.core.config import configure_logging, load_settings
from src.core.container import create_container
from src.core.observability import reset_request_id, set_request_id
from src.domain.enums import Decision

logger = logging.getLogger(__name__)
settings = load_settings()


async def startup(ctx: dict) -> None:
    configure_logging(settings.log_level)
    stack = ExitStack()
    container = stack.enter_context(create_container(settings))
    ctx["exit_stack"] = stack
    ctx["container"] = container
    logger.info("Invoice Agent Arq worker started.")


async def shutdown(ctx: dict) -> None:
    logger.info("Shutting down Arq worker and flushing Langfuse...")
    try:
        await asyncio.to_thread(get_client().flush)
    finally:
        stack: ExitStack | None = ctx.get("exit_stack")
        if stack is not None:
            stack.close()


async def run_invoice_job(
    ctx: dict,
    thread_id: str,
    raw_invoice_text: str,
    request_id: str | None = None,
) -> dict:
    token = set_request_id(request_id or "-")
    service = ctx["container"].workflow_service
    logger.info("Worker executing run_invoice_job (thread_id=%s)", thread_id)
    try:
        return await asyncio.to_thread(service.execute_run, thread_id, raw_invoice_text)
    finally:
        try:
            await asyncio.to_thread(get_client().flush)
        finally:
            reset_request_id(token)


async def resume_invoice_job(
    ctx: dict,
    thread_id: str,
    decision: str,
    request_id: str | None = None,
) -> dict:
    token = set_request_id(request_id or "-")
    service = ctx["container"].workflow_service
    logger.info(
        "Worker executing resume_invoice_job (thread_id=%s, decision=%s)",
        thread_id,
        decision,
    )
    try:
        return await asyncio.to_thread(service.execute_resume, thread_id, Decision(decision))
    finally:
        try:
            await asyncio.to_thread(get_client().flush)
        finally:
            reset_request_id(token)


class WorkerSettings:
    functions = [run_invoice_job, resume_invoice_job]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    job_timeout = settings.worker_job_timeout_seconds
    max_tries = settings.worker_max_tries
