from contextlib import contextmanager
from dataclasses import dataclass
import logging
from typing import Any, Iterator

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pinecone import Pinecone
from psycopg_pool import ConnectionPool
import redis

from src.config import Settings, load_settings
from src.schemas import AuditResult, ExtractedInvoice

logger = logging.getLogger(__name__)


def resolve_pinecone_index_host(pc: Pinecone, index_name: str, pinecone_host: str) -> str:
    index_host = pc.describe_index(name=index_name).host
    if not index_host.startswith(("http://", "https://")):
        scheme = "http://" if pinecone_host.startswith("http://") else "https://"
        index_host = f"{scheme}{index_host}"
    return index_host


@dataclass
class AppResources:
    settings: Settings
    db_pool: ConnectionPool
    redis: redis.Redis
    pinecone_index: Any
    embeddings: GoogleGenerativeAIEmbeddings
    extractor_llm: Any
    auditor_llm: Any


@contextmanager
def create_resources(settings: Settings | None = None) -> Iterator[AppResources]:
    """Initialize and manage all stateful clients/pools with fail-fast startup and clean teardown."""
    cfg = settings or load_settings()

    logger.info("Initializing Postgres connection pool...")
    with ConnectionPool(
        cfg.database_url,
        min_size=cfg.db_pool_min_size,
        max_size=cfg.db_pool_max_size,
    ) as db_pool:
        db_pool.wait()

        logger.info("Initializing Redis client...")
        redis_client = redis.from_url(
            cfg.redis_url,
            socket_timeout=cfg.redis_socket_timeout_seconds,
            socket_connect_timeout=cfg.redis_socket_timeout_seconds,
            health_check_interval=30,
        )

        try:
            logger.info("Initializing Pinecone index '%s'...", cfg.pinecone_index_name)
            pc = Pinecone(api_key=cfg.pinecone_api_key, host=cfg.pinecone_host)
            index_host = resolve_pinecone_index_host(pc, cfg.pinecone_index_name, cfg.pinecone_host)
            pinecone_index = pc.Index(host=index_host)

            embeddings = GoogleGenerativeAIEmbeddings(model=cfg.embedding_model)
            llm = ChatGoogleGenerativeAI(
                model=cfg.llm_model,
                timeout=cfg.llm_timeout_seconds,
                max_retries=cfg.llm_max_retries,
            )

            yield AppResources(
                settings=cfg,
                db_pool=db_pool,
                redis=redis_client,
                pinecone_index=pinecone_index,
                embeddings=embeddings,
                extractor_llm=llm.with_structured_output(ExtractedInvoice),
                auditor_llm=llm.with_structured_output(AuditResult),
            )
        finally:
            logger.info("Closing Redis client...")
            redis_client.close()
