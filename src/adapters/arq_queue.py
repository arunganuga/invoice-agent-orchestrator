from arq.connections import ArqRedis

from src.domain.enums import Decision

RUN_INVOICE_JOB = "run_invoice_job"
RESUME_INVOICE_JOB = "resume_invoice_job"


class ArqJobQueue:
    def __init__(self, pool: ArqRedis) -> None:
        self._pool = pool

    async def enqueue_run(self, thread_id: str, raw_invoice_text: str) -> str:
        job = await self._pool.enqueue_job(RUN_INVOICE_JOB, thread_id, raw_invoice_text)
        if job is None:
            raise RuntimeError(f"Failed to enqueue run job for thread '{thread_id}'")
        return job.job_id

    async def enqueue_resume(self, thread_id: str, decision: Decision) -> str:
        job = await self._pool.enqueue_job(RESUME_INVOICE_JOB, thread_id, decision.value)
        if job is None:
            raise RuntimeError(f"Failed to enqueue resume job for thread '{thread_id}'")
        return job.job_id
