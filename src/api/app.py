from contextlib import asynccontextmanager
import logging

from arq import create_pool
from arq.connections import RedisSettings
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langfuse import get_client

from src.adapters import ArqJobQueue
from src.api.exceptions import register_exception_handlers
from src.api.middleware import RequestIdMiddleware
from src.api.routes import health_router, threads_router
from src.core.config import configure_logging, load_settings
from src.core.container import create_container

logger = logging.getLogger(__name__)
settings = load_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level)

    arq_pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    try:
        with create_container(settings, job_queue=ArqJobQueue(arq_pool)) as container:
            app.state.container = container
            logger.info("Invoice Agent Orchestrator API started.")
            try:
                yield
            finally:
                logger.info("Shutting down API and flushing Langfuse...")
                get_client().flush()
    finally:
        await arq_pool.aclose()


app = FastAPI(title="Invoice Agent Orchestrator", lifespan=lifespan)

app.add_middleware(RequestIdMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)
app.include_router(health_router)
app.include_router(threads_router)
