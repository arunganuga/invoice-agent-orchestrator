from collections.abc import Iterator
import os

from alembic import command
from alembic.config import Config
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
import pytest
import redis
from testcontainers.community.postgres import PostgresContainer
from testcontainers.community.redis import RedisContainer


@pytest.fixture(scope="session")
def postgres_url() -> Iterator[str]:
    with PostgresContainer("postgres:16-alpine") as pg:
        # testcontainers returns postgresql+psycopg2://...; normalize to postgresql:// for psycopg v3
        raw_url = pg.get_connection_url()
        url = raw_url.replace("postgresql+psycopg2://", "postgresql://", 1)
        prev = os.environ.get("DATABASE_URL")
        os.environ["DATABASE_URL"] = url
        try:
            alembic_cfg = Config("alembic.ini")
            command.upgrade(alembic_cfg, "head")
            yield url
        finally:
            if prev is not None:
                os.environ["DATABASE_URL"] = prev


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    with RedisContainer("redis:7-alpine") as rc:
        host = rc.get_container_host_ip()
        port = rc.get_exposed_port(6379)
        yield f"redis://{host}:{port}/0"


@pytest.fixture(scope="session")
def db_pool(postgres_url: str) -> Iterator[ConnectionPool]:
    with ConnectionPool(
        postgres_url,
        min_size=2,
        max_size=10,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    ) as pool:
        pool.wait()
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS purchase_orders (
                        po_number TEXT PRIMARY KEY,
                        vendor_id TEXT NOT NULL,
                        max_amount NUMERIC(10, 2) NOT NULL,
                        status TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    INSERT INTO purchase_orders (po_number, vendor_id, max_amount, status)
                    VALUES
                        ('PO-8841', 'VEND-101', 4000.00, 'OPEN'),
                        ('PO-9002', 'VEND-101', 8000.00, 'OPEN')
                    ON CONFLICT (po_number) DO NOTHING
                    """
                )
        yield pool


@pytest.fixture(scope="session")
def checkpointer(db_pool: ConnectionPool) -> PostgresSaver:
    cp = PostgresSaver(conn=db_pool)
    cp.setup()
    return cp


@pytest.fixture(scope="session")
def redis_client(redis_url: str) -> Iterator[redis.Redis]:
    client = redis.from_url(redis_url)
    try:
        yield client
    finally:
        client.close()
