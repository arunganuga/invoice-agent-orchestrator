from langfuse import observe
import redis


class RedisPaymentLock:
    def __init__(self, client: redis.Redis, ttl_seconds: int) -> None:
        self._client = client
        self._ttl_seconds = ttl_seconds

    @observe(name="redis_idempotency_lock", as_type="span")
    def acquire(self, idempotency_key: str) -> bool:
        """Atomic Redis idempotency lock. Returns True if acquired, False if already locked."""
        return bool(
            self._client.set(
                f"payment:idempotency:{idempotency_key}",
                "LOCKED",
                nx=True,
                ex=self._ttl_seconds,
            )
        )
