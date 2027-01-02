from __future__ import annotations

import logging

from dotenv import load_dotenv
import uvicorn

from src.core.config import configure_logging, load_settings
from src.core.container import create_container
from src.mcp_server.server import create_mcp_server

logger = logging.getLogger(__name__)


def main() -> None:
    load_dotenv()
    settings = load_settings()
    configure_logging(settings.log_level)

    with create_container(settings) as container:
        mcp = create_mcp_server(
            po_repo=container.graph_deps.po_repo,
            contract_search=container.graph_deps.contract_search,
            thread_repo=container.thread_repo,
            checkpointer=container.checkpointer,
        )
        asgi_app = mcp.streamable_http_app(
            streamable_http_path="/mcp",
            stateless_http=True,
            json_response=True,
            host=settings.mcp_server_host,
        )
        logger.info(
            "Starting invoice-erp-tools MCP Streamable HTTP server on http://%s:%d/mcp",
            settings.mcp_server_host,
            settings.mcp_server_port,
        )
        uvicorn.run(
            asgi_app,
            host=settings.mcp_server_host,
            port=settings.mcp_server_port,
            log_level=settings.log_level.lower(),
        )


if __name__ == "__main__":
    main()
