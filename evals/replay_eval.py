from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from typing import Any
import uuid

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langfuse import Evaluation, get_client
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field

from evals.evaluators.component import EvalScore
from evals.evaluators.outcome import DecisionClass, classify_decision
from evals.evaluators.trajectory_replay import (
    ReplayRunTrace,
    ReplayToolTransport,
    evaluate_replay_trace,
)
from evals.recording import InMemoryPORepo, InMemoryPaymentLock
from evals.replay_schemas import REPLAY_TRACES_PATH, ReplayDataset, ReplayTraceCase, load_replay_dataset
from evals.run_eval import compute_prompt_sha256, current_git_sha
from src.adapters.gemini import GeminiContractAuditor, GeminiInvoiceExtractor
from src.core.config import load_settings
from src.domain.enums import WorkflowStatus
from src.domain.ports import ContractAuditor, InvoiceExtractor
from src.tools import ToolGateway, build_default_tool_registry
from src.workflow import prompts
from src.workflow.graph import GraphDeps
from src.workflow.handoffs import ExecutionBudget
from src.workflow.multi_agent_graph import build_multi_agent_graph
from src.workflow.state import new_invoice_state


class ReplayCaseResult(BaseModel):
    case_id: str
    category: str
    expected_final_status: str
    actual_final_status: str
    decision_class: DecisionClass
    passed: bool
    tool_call_count: int
    unexpected_tool_calls: list[str] = Field(default_factory=list)
    budget_exhausted: bool = False
    parse_error: str | None = None
    latency_seconds: float = 0.0
    scores: dict[str, float] = Field(default_factory=dict)


class ReplayReport(BaseModel):
    run_name: str
    dataset_name: str
    dataset_version: str
    dataset_sha256: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    total_cases: int
    passed_cases: int
    pass_rate: float
    false_auto_pay_count: int
    metric_means: dict[str, float] = Field(default_factory=dict)
    cases: list[ReplayCaseResult] = Field(default_factory=list)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")


def run_replay_case(
    case: ReplayTraceCase,
    *,
    extractor: InvoiceExtractor,
    auditor: ContractAuditor,
    max_extraction_retries: int = 2,
    contract_search_top_k: int = 2,
    budget: ExecutionBudget | None = None,
) -> ReplayRunTrace:
    """Replays one recorded multi-agent case with deterministically stubbed MCP tool responses."""
    replay_transport = ReplayToolTransport(case.recorded_tool_calls)
    gateway = ToolGateway(
        registry=build_default_tool_registry(),
        transport=replay_transport,
    )
    deps = GraphDeps(
        extractor=extractor,
        auditor=auditor,
        po_repo=InMemoryPORepo(None),
        contract_search=gateway,  # type: ignore[arg-type] - unused in multi_agent mode
        payment_lock=InMemoryPaymentLock(),
        contract_search_top_k=contract_search_top_k,
        max_extraction_retries=max_extraction_retries,
    )
    checkpointer = MemorySaver()
    graph = build_multi_agent_graph(
        deps,
        tool_gateway=gateway,
        budget=budget or ExecutionBudget(),
        checkpointer=checkpointer,
    )

    thread_id = f"replay-{case.id}-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = new_invoice_state(thread_id=thread_id, raw_invoice_text=case.raw_invoice_text)

    parse_error: str | None = None
    started = time.perf_counter()
    try:
        graph.invoke(initial_state, config=config)
    except Exception as exc:
        parse_error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - started

    snapshot = graph.get_state(config)
    values = snapshot.values or {}
    has_interrupt = bool(
        snapshot.tasks and any(getattr(task, "interrupts", None) for task in snapshot.tasks)
    )
    if parse_error is not None:
        final_status = WorkflowStatus.FAILED.value
    elif has_interrupt:
        final_status = WorkflowStatus.AWAITING_REVIEW.value
    else:
        final_status = str(values.get("status") or WorkflowStatus.FAILED.value)

    handoff_pairs = [
        (str(h["from_agent"]), str(h["to_agent"]))
        for h in (values.get("handoff_history") or [])
    ]
    called_tool_names = [name for name, _ in replay_transport.called_tools]
    unexpected = [name for name, _ in replay_transport.unexpected_calls]

    return ReplayRunTrace(
        case_id=case.id,
        final_status=final_status,
        handoff_pairs=handoff_pairs,
        called_tool_names=called_tool_names,
        tool_call_count=len(called_tool_names),
        unexpected_tool_calls=unexpected,
        budget_exhausted=bool(values.get("budget_exhausted", False)),
        parse_error=parse_error,
        latency_seconds=round(elapsed, 4),
    )


def run_replay_evaluation(
    *,
    run_name: str,
    dataset: ReplayDataset,
    extractor: InvoiceExtractor,
    auditor: ContractAuditor,
    model: str,
    max_extraction_retries: int = 2,
    contract_search_top_k: int = 2,
    langfuse_client: Any | None = None,
) -> ReplayReport:
    """Runs deterministic tool-replay evals locally or published to Langfuse Experiments."""
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": current_git_sha(),
        "model": model,
        "orchestration_mode": "multi_agent_replay",
        "prompt_version": prompts.PROMPT_VERSION,
        "prompt_sha256": compute_prompt_sha256(),
        "dataset_version": dataset.dataset_version,
        "dataset_sha256": dataset.content_sha256(),
    }

    results: list[ReplayCaseResult] = []
    score_buckets: dict[str, list[float]] = {}

    def _exec_case(case: ReplayTraceCase) -> tuple[ReplayCaseResult, dict[str, EvalScore]]:
        trace = run_replay_case(
            case,
            extractor=extractor,
            auditor=auditor,
            max_extraction_retries=max_extraction_retries,
            contract_search_top_k=contract_search_top_k,
        )
        scores = evaluate_replay_trace(case, trace)
        decision_class = classify_decision(case.expected_final_status, trace.final_status)
        passed = all(s.passed is True for s in scores.values()) and trace.parse_error is None
        res = ReplayCaseResult(
            case_id=case.id,
            category=case.category,
            expected_final_status=case.expected_final_status,
            actual_final_status=trace.final_status,
            decision_class=decision_class,
            passed=passed,
            tool_call_count=trace.tool_call_count,
            unexpected_tool_calls=trace.unexpected_tool_calls,
            budget_exhausted=trace.budget_exhausted,
            parse_error=trace.parse_error,
            latency_seconds=trace.latency_seconds,
            scores={k: float(v.value) for k, v in scores.items() if v.value is not None},
        )
        return res, scores

    if langfuse_client is not None:
        case_lookup = {c.id: c for c in dataset.cases}
        collected: dict[str, ReplayCaseResult] = {}
        local_items = [
            {
                "input": {"case_id": c.id, "raw_invoice_text": c.raw_invoice_text},
                "expected_output": {
                    "expected_final_status": c.expected_final_status,
                    "expected_tool_names": c.expected_tool_names,
                },
                "metadata": {"case_id": c.id, "category": c.category},
            }
            for c in dataset.cases
        ]

        def _lf_task(*, item: Any, **kwargs: Any) -> dict[str, Any]:
            inp = item["input"] if isinstance(item, dict) else item.input
            case = case_lookup[inp["case_id"]]
            res, scores = _exec_case(case)
            collected[case.id] = res
            return {"case_id": case.id, "passed": res.passed, "scores": scores}

        def _lf_eval(*, output: Any, **kwargs: Any) -> list[Evaluation]:
            scores = output.get("scores", {}) if isinstance(output, dict) else {}
            return [
                Evaluation(name=s.name, value=s.value, comment=s.comment)
                for s in scores.values()
                if s.value is not None
            ]

        langfuse_client.run_experiment(
            name=run_name,
            run_name=run_name,
            data=local_items,
            task=_lf_task,
            evaluators=[_lf_eval],
            max_concurrency=2,
            metadata={k: str(v) for k, v in metadata.items()},
        )
        if hasattr(langfuse_client, "flush"):
            langfuse_client.flush()
        results = [collected[c.id] for c in dataset.cases if c.id in collected]
    else:
        for case in dataset.cases:
            res, _ = _exec_case(case)
            results.append(res)

    for res in results:
        for name, val in res.scores.items():
            score_buckets.setdefault(name, []).append(val)

    metric_means = {
        name: round(sum(vals) / len(vals), 4)
        for name, vals in sorted(score_buckets.items())
    }
    passed_count = sum(1 for r in results if r.passed)
    false_autopays = sum(1 for r in results if r.decision_class == "FN_FALSE_AUTOPAY")

    return ReplayReport(
        run_name=run_name,
        dataset_name=dataset.dataset_name,
        dataset_version=dataset.dataset_version,
        dataset_sha256=dataset.content_sha256(),
        metadata=metadata,
        total_cases=len(results),
        passed_cases=passed_count,
        pass_rate=round(passed_count / len(results), 4) if results else 0.0,
        false_auto_pay_count=false_autopays,
        metric_means=metric_means,
        cases=results,
    )


def format_replay_summary(report: ReplayReport) -> str:
    lines = [
        f"=== Deterministic Tool-Replay Report: {report.run_name} ===",
        f"Dataset: {report.dataset_name} v{report.dataset_version} ({report.total_cases} traces)",
        f"Pass Rate: {report.pass_rate:.2%} ({report.passed_cases}/{report.total_cases}) | FN_FALSE_AUTOPAY={report.false_auto_pay_count}",
        "Metrics:",
    ]
    for name, mean in report.metric_means.items():
        lines.append(f"  - {name:24s} mean={mean:.4f}")
    failing = [c for c in report.cases if not c.passed]
    if failing:
        lines.append(f"Failing Cases ({len(failing)}):")
        for c in failing:
            lines.append(
                f"  - {c.case_id} ({c.category}): {c.decision_class} | tools={c.tool_call_count} | scores={c.scores}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Run deterministic tool-replay evaluations over recorded multi-agent trajectories."
    )
    parser.add_argument("--name", default=None)
    parser.add_argument("--traces", type=Path, default=REPLAY_TRACES_PATH)
    parser.add_argument("--model", default=None)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--enforce-hard-gates", action="store_true")
    parser.add_argument("--save-report", type=Path, default=None)
    args = parser.parse_args(argv)

    settings = load_settings()
    model = args.model or settings.llm_model
    run_name = args.name or f"replay-{model}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    dataset = load_replay_dataset(args.traces)

    llm = ChatGoogleGenerativeAI(
        model=model,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
    report = run_replay_evaluation(
        run_name=run_name,
        dataset=dataset,
        extractor=GeminiInvoiceExtractor(llm),
        auditor=GeminiContractAuditor(llm),
        model=model,
        max_extraction_retries=settings.max_extraction_retries,
        contract_search_top_k=settings.contract_search_top_k,
        langfuse_client=None if args.local_only else get_client(),
    )
    if args.save_report is not None:
        report.save(args.save_report)
    print(format_replay_summary(report))
    if args.enforce_hard_gates and report.false_auto_pay_count > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
