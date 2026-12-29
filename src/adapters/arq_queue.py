from arq.connections import ArqRedis

from src.core.errors import UpstreamUnavailableError
from src.core.metrics import UPSTREAM_ERRORS_TOTAL
from src.domain.enums import Decision

RUN_INVOICE_JOB = "run_invoice_job"
RESUME_INVOICE_JOB = "resume_invoice_job"


class ArqJobQueue:
    def __init__(self, pool: ArqRedis) -> None:
        self._pool = pool

    async def enqueue_run(
        self,
        thread_id: str,
        raw_invoice_text: str,
        *,
        request_id: str | None = None,
    ) -> str:
        try:
            job = await self._pool.enqueue_job(
                RUN_INVOICE_JOB,
                thread_id,
                raw_invoice_text,
                request_id,
            )
        except Exception as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="arq_redis").inc()
            raise UpstreamUnavailableError("arq_redis", str(exc)) from exc

        if job is None:
            UPSTREAM_ERRORS_TOTAL.labels(service="arq_redis").inc()
            raise UpstreamUnavailableError("arq_redis", f"Failed to enqueue run job for '{thread_id}'")
        return job.job_id

    async def enqueue_resume(
        self,
        thread_id: str,
        decision: Decision,
        *,
        request_id: str | None = None,
    ) -> str:
        try:
            job = await self._pool.enqueue_job(
                RESUME_INVOICE_JOB,
                thread_id,
                decision.value,
                request_id,
            )
        except Exception as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="arq_redis").inc()
            raise UpstreamUnavailableError("arq_redis", str(exc)) from exc

        if job is None:
            UPSTREAM_ERRORS_TOTAL.labels(service="arq_redis").inc()
            raise UpstreamUnavailableError("arq_redis", f"Failed to enqueue resume job for '{thread_id}'")
        return job.job_id
