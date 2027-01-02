from __future__ import annotations

import asyncio
from collections.abc import Callable
import json
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from src.core.errors import UpstreamUnavailableError
from src.core.metrics import UPSTREAM_ERRORS_TOTAL
from src.domain.schemas import PurchaseOrder
from src.tools.gateway import ToolGateway


def _extract_tool_result(call_result: Any) -> Any:
    """Unpacks MCP CallToolResult structured_content or JSON-encoded TextContent."""
    if getattr(call_result, "is_error", getattr(call_result, "isError", False)):
        text_parts = [
            getattr(block, "text", str(block))
            for block in (getattr(call_result, "content", None) or [])
        ]
        raise UpstreamUnavailableError("mcp", "; ".join(text_parts) or "MCP tool returned error")

    structured = getattr(
        call_result,
        "structured_content",
        getattr(call_result, "structuredContent", None),
    )
    if structured is not None:
        if isinstance(structured, dict) and set(structured.keys()) == {"result"}:
            return structured["result"]
        return structured

    content = getattr(call_result, "content", None) or []
    if not content:
        return None
    texts = [getattr(block, "text", None) for block in content if getattr(block, "text", None) is not None]
    if not texts:
        return None
    if len(texts) == 1:
        raw = texts[0]
        try:
            return json.loads(raw)
        except (ValueError, TypeError):
            return raw
    parsed: list[Any] = []
    for raw in texts:
        try:
            parsed.append(json.loads(raw))
        except (ValueError, TypeError):
            parsed.append(raw)
    return parsed


class MCPStreamableHTTPTransport:
    """ToolTransport connecting to a Streamable HTTP MCPServer via the official MCP SDK."""

    def __init__(
        self,
        server_url: str,
        *,
        http_client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._server_url = server_url
        self._http_client_factory = http_client_factory

    async def alist_tools(self) -> list[dict[str, Any]]:
        try:
            if self._http_client_factory is not None:
                async with self._http_client_factory() as http_client:
                    async with streamable_http_client(
                        self._server_url, http_client=http_client
                    ) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            await session.initialize()
                            res = await session.list_tools()
                            return [
                                {
                                    "name": t.name,
                                    "description": t.description or "",
                                    "input_schema": getattr(t, "input_schema", getattr(t, "inputSchema", {})),
                                }
                                for t in res.tools
                            ]
            async with streamable_http_client(self._server_url) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    res = await session.list_tools()
                    return [
                        {
                            "name": t.name,
                            "description": t.description or "",
                            "input_schema": getattr(t, "input_schema", getattr(t, "inputSchema", {})),
                        }
                        for t in res.tools
                    ]
        except UpstreamUnavailableError:
            raise
        except Exception as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="mcp").inc()
            raise UpstreamUnavailableError("mcp", str(exc)) from exc

    async def acall_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        try:
            if self._http_client_factory is not None:
                async with self._http_client_factory() as http_client:
                    async with streamable_http_client(
                        self._server_url, http_client=http_client
                    ) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            await session.initialize()
                            res = await session.call_tool(tool_name, arguments=arguments)
                            return _extract_tool_result(res)
            async with streamable_http_client(self._server_url) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    res = await session.call_tool(tool_name, arguments=arguments)
                    return _extract_tool_result(res)
        except UpstreamUnavailableError:
            raise
        except Exception as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="mcp").inc()
            raise UpstreamUnavailableError("mcp", str(exc)) from exc

    def list_tools(self) -> list[dict[str, Any]]:
        return asyncio.run(self.alist_tools())

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        return asyncio.run(self.acall_tool(tool_name, arguments))


class MCPPurchaseOrderRepository:
    """PurchaseOrderRepository port backed by ToolGateway (MCP or in-process transport)."""

    def __init__(self, gateway: ToolGateway, *, agent_role: str = "audit_node") -> None:
        self._gateway = gateway
        self._agent_role = agent_role

    def get(self, po_number: str | None) -> PurchaseOrder | None:
        if not po_number:
            return None
        data = self._gateway.invoke(
            "lookup_purchase_order",
            {"po_number": po_number},
            agent_role=self._agent_role,
        )
        if not data:
            return None
        return PurchaseOrder.model_validate(data)


class MCPContractSearch:
    """ContractSearch port backed by ToolGateway (MCP or in-process transport)."""

    def __init__(self, gateway: ToolGateway, *, agent_role: str = "audit_node") -> None:
        self._gateway = gateway
        self._agent_role = agent_role

    def search(self, vendor_id: str, query: str, top_k: int) -> list[str]:
        result = self._gateway.invoke(
            "search_vendor_contracts",
            {"vendor_id": vendor_id, "query": query, "top_k": top_k},
            agent_role=self._agent_role,
        )
        if not result:
            return []
        return [str(item) for item in result]
