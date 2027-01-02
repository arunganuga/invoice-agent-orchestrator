import json
import logging
from typing import Annotated, Literal

from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from src.core.observability import RequestIdLogFilter


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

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
    contract_search_top_k: int = Field(default=2, ge=1)
    max_invoice_chars: int = Field(default=50_000, ge=1)
    thread_id_bytes: int = Field(default=16, ge=4, le=16)
    auto_pay_audit_sample_rate: float = Field(default=0.05, ge=0.0, le=1.0)

    orchestration_mode: Literal["dag", "multi_agent"] = "dag"
    use_mcp_tools: bool = False
    mcp_server_url: str = "http://localhost:8001/mcp"
    mcp_server_host: str = "127.0.0.1"
    mcp_server_port: int = Field(default=8001, ge=1, le=65535)

    worker_job_timeout_seconds: int = Field(default=300, ge=10)
    worker_max_tries: int = Field(default=2, ge=1)
    stuck_running_timeout_seconds: int = Field(default=360, ge=30)

    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173"]
    )
    log_level: str = "INFO"

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [str(o).strip() for o in parsed if str(o).strip()]
            return [o.strip() for o in stripped.split(",") if o.strip()]
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        return value.strip().upper() if isinstance(value, str) else value


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        raise RuntimeError(
            f"Invalid configuration (check environment variables / .env): {exc}"
        ) from exc


def configure_logging(level: str = "INFO") -> None:
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s [req=%(request_id)s] [%(name)s] %(message)s",
        force=True,
    )
    req_filter = RequestIdLogFilter()
    for handler in logging.getLogger().handlers:
        handler.addFilter(req_filter)
