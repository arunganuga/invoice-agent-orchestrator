from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
import logging
import time
from typing import Any, Protocol

from langfuse import observe

from src.core.errors import ToolAuthorizationError, ToolTimeoutError
from src.core.metrics import TOOL_CALLS_TOTAL, TOOL_DURATION_SECONDS
from src.tools.registry import ToolRegistry, ToolRiskTier

logger = logging.getLogger(__name__)


class ToolTransport(Protocol):
    """Transport abstraction executing a registered tool by name (MCP HTTP or in-process)."""

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any: ...


class InProcessToolTransport:
    """In-process tool transport wrapping Python callables (ideal for unit tests & non-MCP mode)."""

    def __init__(self, handlers: dict[str, Callable[..., Any]]) -> None:
        self._handlers = dict(handlers)

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        handler = self._handlers.get(tool_name)
        if handler is None:
            raise KeyError(f"No in-process handler registered for tool '{tool_name}'")
        return handler(**arguments)


@dataclass(frozen=True)
class ToolCallRecord:
    """Immutable audit & replay record captured for every ToolGateway invocation."""

    tool_name: str
    tool_version: str
    agent_role: str
    arguments: dict[str, Any]
    result: Any = None
    error: str | None = None
    latency_ms: float = 0.0
    approved: bool = False


class ToolGateway:
    """Single policy-enforcing choke point for all agent/node tool invocations."""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        transport: ToolTransport,
        recorder: list[ToolCallRecord] | None = None,
    ) -> None:
        self._registry = registry
        self._transport = transport
        self._recorder = recorder

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @observe(name="tool_gateway_invoke", as_type="tool")
    def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        agent_role: str,
        version: str | None = None,
        approval_token: str | None = None,
    ) -> Any:
        spec = self._registry.get(tool_name, version=version)
        if spec is None:
            TOOL_CALLS_TOTAL.labels(tool=tool_name, agent=agent_role, outcome="denied").inc()
            label = f"{tool_name}@{version}" if version else tool_name
            raise ToolAuthorizationError(f"Tool '{label}' is not registered in ToolRegistry")

        if agent_role not in spec.allowed_agents:
            TOOL_CALLS_TOTAL.labels(tool=tool_name, agent=agent_role, outcome="denied").inc()
            raise ToolAuthorizationError(
                f"Agent '{agent_role}' is not authorized to invoke tool '{tool_name}@{spec.version}'"
            )

        if spec.deprecated:
            logger.warning(
                "Agent '%s' invoked deprecated tool '%s@%s'",
                agent_role,
                spec.name,
                spec.version,
            )

        needs_approval = spec.risk_tier == ToolRiskTier.MUTATING or spec.requires_human_approval
        has_approval = bool(approval_token and approval_token.strip())
        if needs_approval and not has_approval:
            TOOL_CALLS_TOTAL.labels(tool=tool_name, agent=agent_role, outcome="denied").inc()
            raise ToolAuthorizationError(
                f"Tool '{tool_name}' ({spec.risk_tier.value}) requires an explicit approval_token"
            )

        started = time.perf_counter()
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(self._transport.call_tool, tool_name, arguments)
        try:
            result = future.result(timeout=spec.timeout_seconds)
        except FuturesTimeoutError as exc:
            elapsed = time.perf_counter() - started
            TOOL_DURATION_SECONDS.labels(tool=tool_name).observe(elapsed)
            TOOL_CALLS_TOTAL.labels(tool=tool_name, agent=agent_role, outcome="timeout").inc()
            self._record(
                ToolCallRecord(
                    tool_name=tool_name,
                    tool_version=spec.version,
                    agent_role=agent_role,
                    arguments=dict(arguments),
                    error=f"Timed out after {spec.timeout_seconds}s",
                    latency_ms=round(elapsed * 1000.0, 2),
                    approved=has_approval,
                )
            )
            raise ToolTimeoutError(
                f"Tool '{tool_name}' timed out after {spec.timeout_seconds}s"
            ) from exc
        except Exception as exc:
            elapsed = time.perf_counter() - started
            TOOL_DURATION_SECONDS.labels(tool=tool_name).observe(elapsed)
            TOOL_CALLS_TOTAL.labels(tool=tool_name, agent=agent_role, outcome="error").inc()
            self._record(
                ToolCallRecord(
                    tool_name=tool_name,
                    tool_version=spec.version,
                    agent_role=agent_role,
                    arguments=dict(arguments),
                    error=f"{type(exc).__name__}: {exc}",
                    latency_ms=round(elapsed * 1000.0, 2),
                    approved=has_approval,
                )
            )
            raise
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        elapsed = time.perf_counter() - started
        TOOL_DURATION_SECONDS.labels(tool=tool_name).observe(elapsed)
        TOOL_CALLS_TOTAL.labels(tool=tool_name, agent=agent_role, outcome="ok").inc()
        self._record(
            ToolCallRecord(
                tool_name=tool_name,
                tool_version=spec.version,
                agent_role=agent_role,
                arguments=dict(arguments),
                result=result,
                latency_ms=round(elapsed * 1000.0, 2),
                approved=has_approval,
            )
        )
        return result

    def _record(self, record: ToolCallRecord) -> None:
        if self._recorder is not None:
            self._recorder.append(record)
