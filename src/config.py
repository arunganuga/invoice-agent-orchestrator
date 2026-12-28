import logging
import os
from pydantic import BaseModel, Field, ValidationError


class Settings(BaseModel):
    database_url: str = Field(..., min_length=1)
    redis_url: str = "redis://localhost:6379/0"
    pinecone_host: str = "http://localhost:5080"
    pinecone_api_key: str = "pclocal"
    pinecone_index_name: str = "vendor-contracts"

    llm_model: str = "gemini-3.5-flash-lite"
    llm_timeout_seconds: int = Field(default=15, ge=1)
    llm_max_retries: int = Field(default=1, ge=0)
    embedding_model: str = "models/gemini-embedding-001"

    db_pool_min_size: int = Field(default=1, ge=1)
    db_pool_max_size: int = Field(default=10, ge=1)
    redis_socket_timeout_seconds: int = Field(default=5, ge=1)
    payment_lock_ttl_seconds: int = Field(default=86400, ge=60)

    max_extraction_retries: int = Field(default=2, ge=1)
    auto_approve_max_risk_score: int = Field(default=20, ge=0)
    auto_approve_max_total: float = Field(default=10000.0, gt=0)

    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])
    log_level: str = "INFO"


def load_settings() -> Settings:
    raw_origins = os.getenv("CORS_ORIGINS", "http://localhost:5173")
    cors_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

    try:
        return Settings(
            database_url=os.getenv("DATABASE_URL", ""),
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            pinecone_host=os.getenv("PINECONE_HOST", "http://localhost:5080"),
            pinecone_api_key=os.getenv("PINECONE_API_KEY", "pclocal"),
            pinecone_index_name=os.getenv("PINECONE_INDEX_NAME", "vendor-contracts"),
            llm_model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
            llm_timeout_seconds=int(os.getenv("LLM_TIMEOUT_SECONDS", "15")),
            llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "1")),
            embedding_model=os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001"),
            db_pool_min_size=int(os.getenv("DB_POOL_MIN_SIZE", "1")),
            db_pool_max_size=int(os.getenv("DB_POOL_MAX_SIZE", "10")),
            redis_socket_timeout_seconds=int(os.getenv("REDIS_SOCKET_TIMEOUT_SECONDS", "5")),
            payment_lock_ttl_seconds=int(os.getenv("PAYMENT_LOCK_TTL_SECONDS", "86400")),
            max_extraction_retries=int(os.getenv("MAX_EXTRACTION_RETRIES", "2")),
            auto_approve_max_risk_score=int(os.getenv("AUTO_APPROVE_MAX_RISK_SCORE", "20")),
            auto_approve_max_total=float(os.getenv("AUTO_APPROVE_MAX_TOTAL", "10000")),
            cors_origins=cors_origins,
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )
    except ValidationError as exc:
        raise RuntimeError(
            f"Invalid configuration (check required environment variables such as DATABASE_URL): {exc}"
        ) from exc


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def resolve_pinecone_index_host(pc, index_name: str, pinecone_host: str) -> str:
    index_host = pc.describe_index(name=index_name).host
    if not index_host.startswith(("http://", "https://")):
        scheme = "http://" if pinecone_host.startswith("http://") else "https://"
        index_host = f"{scheme}{index_host}"
    return index_host
