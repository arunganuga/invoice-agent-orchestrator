from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Callable, Literal

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langfuse import Evaluation, get_client
from pinecone import Pinecone

from evals.evaluators.component import EvalScore
from evals.evaluators.judge import (
    JUDGE_PROMPT_VERSION,
    GeminiAuditFaithfulnessJudge,
    compute_judge_prompt_sha256,
    grade_audit_faithfulness,
)
from evals.evaluators.outcome import evaluate_trial
from evals.recording import StubContractSearch, run_case_with_recording
from evals.reporting import (
    EvalReport,
    TrialResult,
    aggregate_report,
    build_trial_result,
    compare_reports,
    evaluate_gates,
    format_report_summary,
)
from evals.schemas import (
    DATASETS_DIR,
    ClauseCatalog,
    DatasetSplit,
    EvalCase,
    EvalDataset,
    load_validated_datasets,
)
from src.adapters.gemini import GeminiContractAuditor, GeminiInvoiceExtractor
from src.adapters.pinecone_search import PineconeContractSearch, resolve_pinecone_index_host
from src.core.config import load_settings
from src.domain.ports import ContractAuditor, ContractSearch, InvoiceExtractor
from src.workflow import prompts

DEFAULT_JUDGE_MODEL = "gemini-3.5-flash"


def compute_prompt_sha256() -> str:
    combined = "\n".join(
        [
            prompts.PROMPT_VERSION,
            prompts.EXTRACTION_SYSTEM_PROMPT,
            prompts.EXTRACTION_RETRY_HINT,
            prompts.AUDIT_SYSTEM_PROMPT,
        ]
    )
    return sha256(combined.encode("utf-8")).hexdigest()[:16]


def current_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def parse_fail_under(items: list[str] | None) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for raw in items or []:
        if "=" not in raw:
            raise ValueError(f"Invalid --fail-under value '{raw}'; expected metric=threshold")
        metric, raw_val = raw.split("=", 1)
        metric = metric.strip()
        if not metric:
            raise ValueError(f"Empty metric name in --fail-under '{raw}'")
        parsed[metric] = float(raw_val.strip())
    return parsed


def build_run_metadata(
    *,
    datasets: dict[DatasetSplit, EvalDataset],
    model: str,
    judge_model: str | None,
    top_k: int,
    trials: int,
    pinecone_mode: str,
    orchestration_mode: str = "dag",
) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": current_git_sha(),
        "model": model,
        "judge_model": judge_model,
        "judge_prompt_version": JUDGE_PROMPT_VERSION if judge_model else None,
        "judge_prompt_sha256": compute_judge_prompt_sha256() if judge_model else None,
        "prompt_version": prompts.PROMPT_VERSION,
        "prompt_sha256": compute_prompt_sha256(),
        "top_k": top_k,
        "trials": trials,
        "pinecone_mode": pinecone_mode,
        "orchestration_mode": orchestration_mode,
        "splits": list(datasets.keys()),
        "dataset_version": {k: ds.dataset_version for k, ds in datasets.items()},
        "dataset_sha256": {k: ds.content_sha256() for k, ds in datasets.items()},
    }


def _scores_to_langfuse_evaluations(scores: dict[str, EvalScore]) -> list[Evaluation]:
    evals: list[Evaluation] = []
    for s in scores.values():
        if s.value is None:
            continue
        evals.append(
            Evaluation(
                name=s.name,
                value=s.value,
                comment=s.comment,
                metadata=s.metadata or None,
            )
        )
    return evals


def run_evaluation(
    *,
    run_name: str,
    cases: list[EvalCase],
    catalog: ClauseCatalog,
    extractor: InvoiceExtractor,
    auditor: ContractAuditor,
    base_contract_search: ContractSearch,
    model: str,
    trials: int = 3,
    contract_search_top_k: int = 2,
    max_extraction_retries: int = 2,
    auto_approve_max_risk_score: int = 20,
    auto_approve_max_total: float = 10000.0,
    orchestration_mode: str = "dag",
    max_concurrency: int = 4,
    metadata: dict[str, Any] | None = None,
    langfuse_client: Any | None = None,
    extra_evaluator: Callable[[EvalCase, Any], list[EvalScore]] | None = None,
) -> EvalReport:
    """Executes all (case, trial) pairs locally or via Langfuse run_experiment()."""
    if trials < 1:
        raise ValueError("trials must be >= 1")

    trial_specs: list[tuple[EvalCase, int]] = [
        (case, trial_idx)
        for case in cases
        for trial_idx in range(trials)
    ]

    def _run_one(case: EvalCase, trial_idx: int) -> tuple[TrialResult, dict[str, EvalScore]]:
        trace = run_case_with_recording(
            case,
            extractor=extractor,
            auditor=auditor,
            base_contract_search=base_contract_search,
            catalog=catalog,
            trial_index=trial_idx,
            contract_search_top_k=contract_search_top_k,
            max_extraction_retries=max_extraction_retries,
            auto_approve_max_risk_score=auto_approve_max_risk_score,
            auto_approve_max_total=auto_approve_max_total,
            orchestration_mode=orchestration_mode,
        )
        scores = evaluate_trial(case, trace)
        if extra_evaluator is not None:
            for extra in extra_evaluator(case, trace):
                scores[extra.name] = extra
        trial_result = build_trial_result(case, trace, scores, model=model)
        return trial_result, scores

    trial_results: list[TrialResult] = []

    if langfuse_client is not None:
        local_items = [
            {
                "input": {
                    "case_id": case.id,
                    "trial_index": trial_idx,
                    "raw_invoice_text": case.raw_invoice_text,
                },
                "expected_output": {
                    "expected_final_status": case.expected_final_status,
                    "expected_contract_compliant": case.expected_contract_compliant,
                },
                "metadata": {
                    "case_id": case.id,
                    "trial_index": trial_idx,
                    "category": case.category,
                    "risk_tier": case.risk_tier,
                },
            }
            for case, trial_idx in trial_specs
        ]
        case_lookup = {c.id: c for c in cases}
        collected: dict[tuple[str, int], TrialResult] = {}
        collect_lock = threading.Lock()

        def _lf_task(*, item: Any, **kwargs: Any) -> dict[str, Any]:
            inp = item["input"] if isinstance(item, dict) else item.input
            case = case_lookup[inp["case_id"]]
            t_idx = int(inp["trial_index"])
            tr, scores = _run_one(case, t_idx)
            with collect_lock:
                collected[(case.id, t_idx)] = tr
            return {
                "case_id": case.id,
                "trial_index": t_idx,
                "final_status": tr.actual_final_status,
                "decision_class": tr.decision_class,
                "passed": tr.passed,
                "scores": scores,
            }

        def _lf_item_evaluator(*, output: Any, **kwargs: Any) -> list[Evaluation]:
            scores = output.get("scores", {}) if isinstance(output, dict) else {}
            return _scores_to_langfuse_evaluations(scores)

        str_metadata = {k: str(v) for k, v in (metadata or {}).items()}
        langfuse_client.run_experiment(
            name=run_name,
            run_name=run_name,
            data=local_items,
            task=_lf_task,
            evaluators=[_lf_item_evaluator],
            max_concurrency=max_concurrency,
            metadata=str_metadata,
        )
        if hasattr(langfuse_client, "flush"):
            langfuse_client.flush()
        trial_results = [collected[(c.id, idx)] for c, idx in trial_specs if (c.id, idx) in collected]
    else:
        with ThreadPoolExecutor(max_workers=max(1, max_concurrency)) as executor:
            futures = {
                executor.submit(_run_one, case, t_idx): (case.id, t_idx)
                for case, t_idx in trial_specs
            }
            ordered: dict[tuple[str, int], TrialResult] = {}
            for fut in as_completed(futures):
                key = futures[fut]
                tr, _ = fut.result()
                ordered[key] = tr
            trial_results = [ordered[(c.id, idx)] for c, idx in trial_specs]

    return aggregate_report(
        run_name=run_name,
        trials=trial_results,
        trials_per_case=trials,
        metadata=metadata,
    )


def _build_live_contract_search(settings: Any) -> PineconeContractSearch:
    pc = Pinecone(api_key=settings.pinecone_api_key, host=settings.pinecone_host)
    index_host = resolve_pinecone_index_host(pc, settings.pinecone_index_name, settings.pinecone_host)
    index = pc.Index(host=index_host)
    embeddings = GoogleGenerativeAIEmbeddings(model=settings.embedding_model)
    return PineconeContractSearch(index=index, embeddings=embeddings)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run multi-trial offline LLM evaluations with confusion matrix, flip diffing, and hard gates."
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Experiment run name (defaults to invoice-eval-<model>-<timestamp>).",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "adversarial", "held_out", "all"),
        default="dev",
        help="Dataset split to evaluate (default: dev).",
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=DATASETS_DIR,
        help="Directory containing clauses.json and split JSON files.",
    )
    parser.add_argument("--trials", type=int, default=3, help="Trials per case (default: 3).")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of cases (smoke runs).")
    parser.add_argument("--model", default=None, help="Gemini model under test (default: Settings.llm_model).")
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"Gemini judge model for Layer 3 faithfulness grading (default: {DEFAULT_JUDGE_MODEL}).",
    )
    parser.add_argument("--skip-judge", action="store_true", help="Run deterministic Layer 1 & 2 evaluators only.")
    parser.add_argument("--top-k", type=int, default=None, help="Contract search top_k (default: Settings.contract_search_top_k).")
    parser.add_argument(
        "--pinecone",
        choices=("live", "stub"),
        default="stub",
        help="Use live Pinecone Local or deterministic clause stub (default: stub).",
    )
    parser.add_argument(
        "--orchestration-mode",
        choices=("dag", "multi_agent"),
        default="dag",
        help="Orchestration graph mode to benchmark (default: dag).",
    )
    parser.add_argument("--max-concurrency", type=int, default=4, help="Parallel worker threads (default: 4).")
    parser.add_argument("--local-only", action="store_true", help="Run locally without uploading to Langfuse Experiments.")
    parser.add_argument("--save-report", type=Path, default=None, help="Path to write full JSON EvalReport.")
    parser.add_argument("--compare", type=Path, default=None, help="Baseline JSON EvalReport for case-by-case flip diff.")
    parser.add_argument(
        "--enforce-hard-gates",
        action="store_true",
        help="Fail exit code 1 on any false auto-pay, adversarial failure, or critical/must_pass case failure.",
    )
    parser.add_argument(
        "--fail-under",
        action="append",
        default=[],
        help="Repeatable metric=threshold gate (e.g. --fail-under overall_pass_rate=0.90).",
    )
    parser.add_argument("--max-p95-latency-s", type=float, default=None, help="Maximum allowed p95 latency in seconds.")
    parser.add_argument("--max-cost-usd", type=float, default=None, help="Maximum allowed total USD cost.")
    parser.add_argument("--max-parse-failure-rate", type=float, default=None, help="Maximum allowed parse failure rate (0..1).")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_arg_parser().parse_args(argv)
    settings = load_settings()

    model = args.model or settings.llm_model
    top_k = args.top_k or settings.contract_search_top_k
    run_name = args.name or f"invoice-eval-{model}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    fail_under = parse_fail_under(args.fail_under)

    catalog, datasets = load_validated_datasets(args.split, datasets_dir=args.datasets_dir)
    cases: list[EvalCase] = [case for ds in datasets.values() for case in ds.cases]
    if args.limit is not None:
        cases = cases[: max(0, args.limit)]

    llm = ChatGoogleGenerativeAI(
        model=model,
        temperature=0,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
    extractor = GeminiInvoiceExtractor(llm)
    auditor = GeminiContractAuditor(llm)

    contract_search: ContractSearch = (
        _build_live_contract_search(settings)
        if args.pinecone == "live"
        else StubContractSearch(catalog)
    )

    metadata = build_run_metadata(
        datasets=datasets,
        model=model,
        judge_model=None if args.skip_judge else args.judge_model,
        top_k=top_k,
        trials=args.trials,
        pinecone_mode=args.pinecone,
        orchestration_mode=args.orchestration_mode,
    )

    extra_evaluator = None
    if not args.skip_judge:
        judge_llm = ChatGoogleGenerativeAI(
            model=args.judge_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
        judge = GeminiAuditFaithfulnessJudge(judge_llm)

        def _judge_eval(case: EvalCase, trace: Any) -> list[EvalScore]:
            return [grade_audit_faithfulness(case, trace, judge=judge, catalog=catalog)]

        extra_evaluator = _judge_eval

    langfuse_client = None if args.local_only else get_client()
    report = run_evaluation(
        run_name=run_name,
        cases=cases,
        catalog=catalog,
        extractor=extractor,
        auditor=auditor,
        base_contract_search=contract_search,
        model=model,
        trials=args.trials,
        contract_search_top_k=top_k,
        max_extraction_retries=settings.max_extraction_retries,
        auto_approve_max_risk_score=settings.auto_approve_max_risk_score,
        auto_approve_max_total=settings.auto_approve_max_total,
        orchestration_mode=args.orchestration_mode,
        max_concurrency=args.max_concurrency,
        metadata=metadata,
        langfuse_client=langfuse_client,
        extra_evaluator=extra_evaluator,
    )

    if args.save_report is not None:
        report.save(args.save_report)

    diff = None
    if args.compare is not None:
        baseline = EvalReport.load(args.compare)
        diff = compare_reports(baseline, report)

    gate_failures = evaluate_gates(
        report,
        enforce_hard_gates=args.enforce_hard_gates,
        fail_under=fail_under,
        max_p95_latency_s=args.max_p95_latency_s,
        max_cost_usd=args.max_cost_usd,
        max_parse_failure_rate=args.max_parse_failure_rate,
    )

    print(format_report_summary(report, diff=diff, gate_failures=gate_failures))
    return 1 if gate_failures else 0


if __name__ == "__main__":
    sys.exit(main())
