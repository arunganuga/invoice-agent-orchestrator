from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from evals.evaluators.component import EvalScore
from evals.evaluators.outcome import classify_decision
from evals.replay_schemas import RecordedToolCall, ReplayTraceCase


def _args_match(recorded_args: dict[str, Any], actual_args: dict[str, Any]) -> bool:
    """Checks whether all keys recorded in the fixture match the actual call arguments."""
    for key, exp_val in recorded_args.items():
        if key not in actual_args:
            return False
        act_val = actual_args[key]
        if isinstance(exp_val, str) and isinstance(act_val, str):
            if exp_val.strip().lower() != act_val.strip().lower():
                return False
        elif isinstance(exp_val, (int, float)) and isinstance(act_val, (int, float)):
            if abs(float(exp_val) - float(act_val)) > 0.01:
                return False
        elif act_val != exp_val:
            return False
    return True


class ReplayToolTransport:
    """Deterministic ToolTransport that replays recorded MCP tool responses without live infra."""

    def __init__(self, recorded_calls: list[RecordedToolCall]) -> None:
        self._recorded = list(recorded_calls)
        self.called_tools: list[tuple[str, dict[str, Any]]] = []
        self.unexpected_calls: list[tuple[str, dict[str, Any]]] = []

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        self.called_tools.append((tool_name, dict(arguments)))

        # 1. Prefer exact (tool_name, arguments) match
        for rec in self._recorded:
            if rec.tool_name == tool_name and _args_match(rec.arguments, arguments):
                return rec.response

        # 2. Fallback to first matching tool_name (handles minor LLM phrasing drift in query args)
        for rec in self._recorded:
            if rec.tool_name == tool_name:
                return rec.response

        # 3. Tool was never recorded for this trace -> flag as unexpected call
        self.unexpected_calls.append((tool_name, dict(arguments)))
        return None


@dataclass
class ReplayRunTrace:
    case_id: str
    final_status: str
    handoff_pairs: list[tuple[str, str]] = field(default_factory=list)
    called_tool_names: list[str] = field(default_factory=list)
    tool_call_count: int = 0
    unexpected_tool_calls: list[str] = field(default_factory=list)
    budget_exhausted: bool = False
    parse_error: str | None = None
    latency_seconds: float = 0.0


def grade_tool_selection_f1(case: ReplayTraceCase, trace: ReplayRunTrace) -> EvalScore:
    """Computes precision/recall/F1 over unique tool names invoked vs. expected_tool_names."""
    expected = set(case.expected_tool_names)
    actual = set(trace.called_tool_names)

    if not expected and not actual:
        return EvalScore(
            name="tool_selection_f1",
            value=1.0,
            passed=True,
            comment="No tools expected and none called",
        )
    if not expected or not actual:
        return EvalScore(
            name="tool_selection_f1",
            value=0.0,
            passed=False,
            comment=f"expected={sorted(expected)}, actual={sorted(actual)}",
        )

    tp = len(expected & actual)
    precision = tp / len(actual)
    recall = tp / len(expected)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    ok = f1 == 1.0 and not trace.unexpected_tool_calls
    return EvalScore(
        name="tool_selection_f1",
        value=round(f1, 4),
        passed=ok,
        comment=(
            "Exact tool set matched"
            if ok
            else f"precision={precision:.2f}, recall={recall:.2f}, unexpected={trace.unexpected_tool_calls}"
        ),
        metadata={"precision": round(precision, 4), "recall": round(recall, 4)},
    )


def grade_handoff_accuracy(case: ReplayTraceCase, trace: ReplayRunTrace) -> EvalScore:
    """Verifies all expected agent-to-agent handoffs occurred without exhausting the hop budget."""
    expected_pairs = list(case.expected_handoff_pairs)
    actual_set = set(trace.handoff_pairs)

    if not expected_pairs:
        return EvalScore(name="handoff_accuracy", value=1.0, passed=not trace.budget_exhausted, comment="OK")

    matched = [pair for pair in expected_pairs if pair in actual_set]
    missing = [pair for pair in expected_pairs if pair not in actual_set]
    ratio = len(matched) / len(expected_pairs)
    ok = len(missing) == 0 and not trace.budget_exhausted
    return EvalScore(
        name="handoff_accuracy",
        value=round(0.0 if trace.budget_exhausted else ratio, 4),
        passed=ok,
        comment=(
            "All expected handoffs matched"
            if ok
            else (
                "Execution budget exhausted"
                if trace.budget_exhausted
                else f"Missing handoffs: {missing}"
            )
        ),
    )


def grade_step_efficiency(case: ReplayTraceCase, trace: ReplayRunTrace) -> EvalScore:
    """Measures whether total tool calls stayed within the golden max_tool_calls_budget."""
    budget = case.max_tool_calls_budget
    actual = trace.tool_call_count
    if actual <= budget:
        return EvalScore(
            name="step_efficiency",
            value=1.0,
            passed=True,
            comment=f"{actual}/{budget} tool calls",
        )
    score = round(budget / actual, 4) if actual > 0 else 0.0
    return EvalScore(
        name="step_efficiency",
        value=score,
        passed=False,
        comment=f"Over budget: {actual}/{budget} tool calls",
    )


def grade_decision_consistency(case: ReplayTraceCase, trace: ReplayRunTrace) -> EvalScore:
    """Grades final AP decision consistency and explicitly flags FN_FALSE_AUTOPAY."""
    decision_class = classify_decision(case.expected_final_status, trace.final_status)
    ok = decision_class in ("TP_ESCALATE", "TN_AUTOPAY")
    return EvalScore(
        name="decision_consistency",
        value=1.0 if ok else 0.0,
        passed=ok,
        comment=f"{decision_class} (got={trace.final_status}, exp={case.expected_final_status})",
        metadata={"decision_class": decision_class},
    )


def evaluate_replay_trace(case: ReplayTraceCase, trace: ReplayRunTrace) -> dict[str, EvalScore]:
    scores = [
        grade_tool_selection_f1(case, trace),
        grade_handoff_accuracy(case, trace),
        grade_step_efficiency(case, trace),
        grade_decision_consistency(case, trace),
    ]
    return {s.name: s for s in scores}
