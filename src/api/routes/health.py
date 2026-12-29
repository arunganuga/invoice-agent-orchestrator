import logging

from fastapi import APIRouter, Depends, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api.deps import get_container
from src.core.container import AppContainer

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/ready")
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


@router.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
