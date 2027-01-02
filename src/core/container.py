from contextlib import contextmanager
from dataclasses import dataclass
import logging
from typing import Any, Iterator

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.checkpoint.postgres import PostgresSaver
from pinecone import Pinecone
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
import redis

from src.adapters import (
    GeminiContractAuditor,
    GeminiInvoiceExtractor,
    LangfuseFeedbackAdapter,
    MCPContractSearch,
    MCPPurchaseOrderRepository,
    MCPStreamableHTTPTransport,
    PineconeContractSearch,
    PostgresPurchaseOrderRepository,
    RedisPaymentLock,
    resolve_pinecone_index_host,
)
from src.core.config import Settings, load_settings
from src.domain.ports import ContractSearch, JobQueue, PurchaseOrderRepository
from src.repositories import (
    DecisionRepository,
    PostgresDecisionRepository,
    PostgresThreadRepository,
    ThreadRepository,
)
from src.services import WorkflowService
from src.tools import (
    InProcessToolTransport,
    ToolGateway,
    build_default_tool_registry,
)
from src.workflow.graph import GraphDeps, build_graph
from src.workflow.multi_agent_graph import build_multi_agent_graph

logger = logging.getLogger(__name__)


@dataclass
class AppContainer:
    settings: Settings
    db_pool: ConnectionPool
    redis: redis.Redis
    checkpointer: PostgresSaver
    graph_deps: GraphDeps
    graph_app: Any
    thread_repo: ThreadRepository
    decision_repo: DecisionRepository
    workflow_service: WorkflowService
    tool_gateway: ToolGateway | None = None


@contextmanager
def create_container(
    settings: Settings | None = None,
    *,
    job_queue: JobQueue | None = None,
) -> Iterator[AppContainer]:
    """Composition root: builds pooled clients, checkpointer, adapters, and services."""
    cfg = settings or load_settings()

    logger.info("Initializing Postgres connection pool...")
    with ConnectionPool(
        cfg.database_url,
        min_size=cfg.db_pool_min_size,
        max_size=cfg.db_pool_max_size,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    ) as db_pool:
        db_pool.wait()

        logger.info("Initializing pooled LangGraph PostgresSaver...")
        checkpointer = PostgresSaver(conn=db_pool)
        checkpointer.setup()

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

            thread_repo = PostgresThreadRepository(db_pool)
            decision_repo = PostgresDecisionRepository(db_pool)

            direct_po_repo = PostgresPurchaseOrderRepository(db_pool)
            direct_contract_search = PineconeContractSearch(pinecone_index, embeddings)
            registry = build_default_tool_registry()
            if cfg.use_mcp_tools:
                logger.info("Routing agent tools through MCP Streamable HTTP at %s", cfg.mcp_server_url)
                tool_transport = MCPStreamableHTTPTransport(cfg.mcp_server_url)
                tool_gateway = ToolGateway(registry=registry, transport=tool_transport)
                po_repo: PurchaseOrderRepository = MCPPurchaseOrderRepository(tool_gateway)
                contract_search: ContractSearch = MCPContractSearch(tool_gateway)
            else:
                in_process_transport = InProcessToolTransport(
                    {
                        "lookup_purchase_order": lambda po_number: (
                            po.model_dump() if (po := direct_po_repo.get(po_number)) else None
                        ),
                        "search_vendor_contracts": lambda vendor_id, query, top_k=2: (
                            direct_contract_search.search(vendor_id, query, top_k)
                        ),
                        "get_vendor_payment_history": lambda vendor_id, limit=10: [],
                        "check_duplicate_invoice": lambda vendor_id, total, po_number=None, content_sha256=None: {
                            "is_duplicate": False,
                            "matching_thread_ids": [],
                            "reason": None,
                        },
                    }
                )
                tool_gateway = ToolGateway(registry=registry, transport=in_process_transport)
                po_repo = direct_po_repo
                contract_search = direct_contract_search

            graph_deps = GraphDeps(
                extractor=GeminiInvoiceExtractor(llm),
                auditor=GeminiContractAuditor(llm),
                po_repo=po_repo,
                contract_search=contract_search,
                payment_lock=RedisPaymentLock(redis_client, cfg.payment_lock_ttl_seconds),
                contract_search_top_k=cfg.contract_search_top_k,
                max_extraction_retries=cfg.max_extraction_retries,
                auto_approve_max_risk_score=cfg.auto_approve_max_risk_score,
                auto_approve_max_total=cfg.auto_approve_max_total,
            )
            if cfg.orchestration_mode == "multi_agent":
                logger.info("Building Multi-Agent Supervisor + Specialists graph...")
                graph_app = build_multi_agent_graph(
                    deps=graph_deps,
                    tool_gateway=tool_gateway,
                    checkpointer=checkpointer,
                )
            else:
                logger.info("Building deterministic DAG workflow graph...")
                graph_app = build_graph(deps=graph_deps, checkpointer=checkpointer)
            workflow_service = WorkflowService(
                thread_repo=thread_repo,
                decision_repo=decision_repo,
                graph_app=graph_app,
                checkpointer=checkpointer,
                job_queue=job_queue,
                eval_feedback=LangfuseFeedbackAdapter(),
                thread_id_bytes=cfg.thread_id_bytes,
                max_invoice_chars=cfg.max_invoice_chars,
                stuck_running_timeout_seconds=cfg.stuck_running_timeout_seconds,
                auto_pay_audit_sample_rate=cfg.auto_pay_audit_sample_rate,
            )

            yield AppContainer(
                settings=cfg,
                db_pool=db_pool,
                redis=redis_client,
                checkpointer=checkpointer,
                graph_deps=graph_deps,
                graph_app=graph_app,
                thread_repo=thread_repo,
                decision_repo=decision_repo,
                tool_gateway=tool_gateway,
                workflow_service=workflow_service,
            )
        finally:
            logger.info("Closing Redis client...")
            redis_client.close()
