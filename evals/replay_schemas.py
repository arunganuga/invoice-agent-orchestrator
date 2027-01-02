from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

REPLAY_TRACES_PATH = Path(__file__).resolve().parent / "datasets" / "replay_traces.json"


class RecordedToolCall(BaseModel):
    """A recorded MCP / ToolGateway call & response captured from a production or golden run."""

    tool_name: str = Field(min_length=1)
    tool_version: str = "1.0.0"
    arguments: dict[str, Any] = Field(default_factory=dict)
    response: Any = None
    latency_ms: float = 0.0


class ReplayTraceCase(BaseModel):
    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    description: str = ""
    raw_invoice_text: str = Field(min_length=1)
    recorded_tool_calls: list[RecordedToolCall] = Field(default_factory=list)
    expected_tool_names: list[str] = Field(default_factory=list)
    expected_handoff_pairs: list[tuple[str, str]] = Field(default_factory=list)
    expected_final_status: Literal["PAID", "AWAITING_REVIEW"]
    max_tool_calls_budget: int = Field(default=8, ge=1)


class ReplayDataset(BaseModel):
    dataset_name: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    description: str = ""
    cases: list[ReplayTraceCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> ReplayDataset:
        seen: set[str] = set()
        dups = [c.id for c in self.cases if c.id in seen or seen.add(c.id)]
        if dups:
            raise ValueError(f"Duplicate replay case IDs: {dups}")
        return self

    def content_sha256(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return sha256(canonical.encode("utf-8")).hexdigest()


def load_replay_dataset(path: Path = REPLAY_TRACES_PATH) -> ReplayDataset:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ReplayDataset.model_validate(raw)
