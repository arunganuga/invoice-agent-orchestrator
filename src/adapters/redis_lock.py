from langfuse import observe
import redis

from src.core.errors import UpstreamUnavailableError
from src.core.metrics import UPSTREAM_ERRORS_TOTAL


class RedisPaymentLock:
    def __init__(self, client: redis.Redis, ttl_seconds: int) -> None:
        self._client = client
        self._ttl_seconds = ttl_seconds

    @observe(name="redis_idempotency_lock", as_type="span")
    def acquire(self, idempotency_key: str) -> bool:
        """Atomic Redis idempotency lock. Returns True if acquired, False if already locked."""
        try:
            return bool(
                self._client.set(
                    f"payment:idempotency:{idempotency_key}",
                    "LOCKED",
                    nx=True,
                    ex=self._ttl_seconds,
                )
            )
        except redis.RedisError as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="redis").inc()
            raise UpstreamUnavailableError("redis", str(exc)) from exc
