from contextlib import contextmanager
from dataclasses import dataclass
import logging
from typing import Iterator

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pinecone import Pinecone
from psycopg_pool import ConnectionPool
import redis

from src.adapters import (
    GeminiContractAuditor,
    GeminiInvoiceExtractor,
    PineconeContractSearch,
    PostgresPurchaseOrderRepository,
    RedisPaymentLock,
    resolve_pinecone_index_host,
)
from src.config import Settings, load_settings
from src.graph import GraphDeps

logger = logging.getLogger(__name__)


@dataclass
class AppContainer:
    settings: Settings
    db_pool: ConnectionPool
    redis: redis.Redis
    graph_deps: GraphDeps


@contextmanager
def create_container(settings: Settings | None = None) -> Iterator[AppContainer]:
    """Composition root: builds concrete adapters from Settings and manages client lifecycles."""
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

            graph_deps = GraphDeps(
                extractor=GeminiInvoiceExtractor(llm),
                auditor=GeminiContractAuditor(llm),
                po_repo=PostgresPurchaseOrderRepository(db_pool),
                contract_search=PineconeContractSearch(pinecone_index, embeddings),
                payment_lock=RedisPaymentLock(redis_client, cfg.payment_lock_ttl_seconds),
                contract_search_top_k=cfg.contract_search_top_k,
                max_extraction_retries=cfg.max_extraction_retries,
                auto_approve_max_risk_score=cfg.auto_approve_max_risk_score,
                auto_approve_max_total=cfg.auto_approve_max_total,
            )

            yield AppContainer(
                settings=cfg,
                db_pool=db_pool,
                redis=redis_client,
                graph_deps=graph_deps,
            )
        finally:
            logger.info("Closing Redis client...")
            redis_client.close()
