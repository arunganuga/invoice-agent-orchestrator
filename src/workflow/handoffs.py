from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field


class HandoffRecord(BaseModel):
    """Typed agent-to-agent handoff payload recorded in workflow state."""

    from_agent: str
    to_agent: str
    reason: str
    findings: list[str] = Field(default_factory=list)


class ToolTraceEntry(BaseModel):
    """Serializable summary of a ToolGateway invocation recorded for UI & replay evals."""

    agent_role: str
    tool_name: str
    tool_version: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    summary: str = ""
    latency_ms: float = 0.0


@dataclass(frozen=True)
class ExecutionBudget:
    """Hard bounds preventing runaway multi-agent loops or tool-call storms."""

    max_hops: int = 6
    max_tool_calls: int = 12
    max_wall_seconds: float = 120.0

    def check(
        self,
        *,
        hop_count: int,
        tool_call_count: int,
        elapsed_seconds: float = 0.0,
    ) -> str | None:
        if hop_count >= self.max_hops:
            return f"Multi-agent execution budget exhausted: max_hops ({self.max_hops}) reached"
        if tool_call_count >= self.max_tool_calls:
            return f"Multi-agent execution budget exhausted: max_tool_calls ({self.max_tool_calls}) reached"
        if elapsed_seconds >= self.max_wall_seconds:
            return (
                f"Multi-agent execution budget exhausted: "
                f"wall clock ({elapsed_seconds:.1f}s >= {self.max_wall_seconds:.1f}s)"
            )
        return None
