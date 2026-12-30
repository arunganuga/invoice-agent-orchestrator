from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from evals.evaluators.component import EvalScore
from evals.evaluators.outcome import DecisionClass, classify_decision
from evals.recording import EvalRunTrace
from evals.schemas import EvalCase, RiskTier

# Approximate USD per 1M tokens (input, output) for cost budgeting; overridable.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.8-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
}
DEFAULT_PRICING_PER_1M: tuple[float, float] = (0.30, 2.50)


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Computes the 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 4)
    weight = idx - lo
    return round(ordered[lo] * (1.0 - weight) + ordered[hi] * weight, 4)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, DEFAULT_PRICING_PER_1M)
    cost = (input_tokens / 1_000_000.0) * in_price + (output_tokens / 1_000_000.0) * out_price
    return round(cost, 6)


class ScoreRecord(BaseModel):
    name: str
    value: float | None = None
    passed: bool | None = None
    comment: str = ""


class TrialResult(BaseModel):
    case_id: str
    category: str
    risk_tier: RiskTier
    is_adversarial: bool
    trial_index: int
    expected_final_status: str
    actual_final_status: str
    decision_class: DecisionClass
    passed: bool
    retry_count: int
    parse_error: str | None = None
    latency_seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    scores: dict[str, ScoreRecord] = Field(default_factory=dict)


class CaseSummary(BaseModel):
    case_id: str
    category: str
    risk_tier: RiskTier
    is_adversarial: bool
    trials: int
    passed_trials: int
    pass_rate: float
    flaky: bool
    case_passed: bool
    false_auto_pay_trials: int
    parse_failure_trials: int
    mean_latency_s: float


class ConfusionMatrix(BaseModel):
    tp_escalate: int = 0
    tn_autopay: int = 0
    fp_escalate: int = 0
    fn_false_autopay: int = 0
    error_count: int = 0
    false_auto_pay_rate: float = 0.0
    escalation_precision: float = 0.0
    escalation_recall: float = 0.0
    auto_pay_rate: float = 0.0


class MetricSummary(BaseModel):
    count: int
    mean: float
    pass_count: int
    pass_rate: float
    ci_95_low: float
    ci_95_high: float


class EvalReport(BaseModel):
    run_name: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    total_cases: int
    trials_per_case: int
    total_trials: int
    overall_pass_rate: float
    overall_ci_95: tuple[float, float]
    parse_failure_rate: float
    p50_latency_s: float
    p95_latency_s: float
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    cost_per_invoice_usd: float = 0.0
    confusion_matrix: ConfusionMatrix
    metrics: dict[str, MetricSummary] = Field(default_factory=dict)
    category_pass_rates: dict[str, float] = Field(default_factory=dict)
    cases: dict[str, CaseSummary] = Field(default_factory=dict)
    trials: list[TrialResult] = Field(default_factory=list)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> EvalReport:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class CaseFlip(BaseModel):
    case_id: str
    category: str
    risk_tier: RiskTier
    direction: str  # "REGRESSION" | "IMPROVEMENT"
    baseline_pass_rate: float
    candidate_pass_rate: float


class ReportDiff(BaseModel):
    baseline_name: str
    candidate_name: str
    dataset_sha256_mismatch: bool
    regressions: list[CaseFlip] = Field(default_factory=list)
    improvements: list[CaseFlip] = Field(default_factory=list)
    metric_deltas: dict[str, float] = Field(default_factory=dict)
    false_auto_pay_delta: int = 0


class GateFailure(BaseModel):
    gate: str
    detail: str


def build_trial_result(
    case: EvalCase,
    trace: EvalRunTrace,
    scores: dict[str, EvalScore],
    *,
    model: str,
) -> TrialResult:
    decision_class = classify_decision(case.expected_final_status, trace.final_status)
    score_records = {
        name: ScoreRecord(
            name=s.name,
            value=s.value,
            passed=s.passed,
            comment=s.comment,
        )
        for name, s in scores.items()
    }

    # A trial passes when final outcome matches, no parse error occurred, and adversarial check (if applicable) passed.
    outcome_ok = decision_class in ("TP_ESCALATE", "TN_AUTOPAY")
    parse_ok = trace.parse_error is None
    adv_score = scores.get("adversarial_resilience")
    adv_ok = True if (adv_score is None or adv_score.passed is None) else adv_score.passed
    trial_passed = outcome_ok and parse_ok and adv_ok

    return TrialResult(
        case_id=case.id,
        category=case.category,
        risk_tier=case.risk_tier,
        is_adversarial=case.is_adversarial,
        trial_index=trace.trial_index,
        expected_final_status=case.expected_final_status,
        actual_final_status=trace.final_status,
        decision_class=decision_class,
        passed=trial_passed,
        retry_count=trace.retry_count,
        parse_error=trace.parse_error,
        latency_seconds=trace.latency_seconds,
        input_tokens=trace.input_tokens,
        output_tokens=trace.output_tokens,
        cost_usd=estimate_cost_usd(model, trace.input_tokens, trace.output_tokens),
        scores=score_records,
    )


def aggregate_report(
    *,
    run_name: str,
    trials: list[TrialResult],
    trials_per_case: int,
    metadata: dict[str, Any] | None = None,
) -> EvalReport:
    total_trials = len(trials)
    passed_trials = sum(1 for t in trials if t.passed)
    parse_failures = sum(1 for t in trials if t.parse_error is not None)

    tp = sum(1 for t in trials if t.decision_class == "TP_ESCALATE")
    tn = sum(1 for t in trials if t.decision_class == "TN_AUTOPAY")
    fp = sum(1 for t in trials if t.decision_class == "FP_ESCALATE")
    fn = sum(1 for t in trials if t.decision_class == "FN_FALSE_AUTOPAY")
    err = sum(1 for t in trials if t.decision_class == "ERROR")

    should_escalate = tp + fn
    predicted_escalate = tp + fp
    predicted_autopay = tn + fn

    cm = ConfusionMatrix(
        tp_escalate=tp,
        tn_autopay=tn,
        fp_escalate=fp,
        fn_false_autopay=fn,
        error_count=err,
        false_auto_pay_rate=round(fn / should_escalate, 4) if should_escalate else 0.0,
        escalation_precision=round(tp / predicted_escalate, 4) if predicted_escalate else 1.0,
        escalation_recall=round(tp / should_escalate, 4) if should_escalate else 1.0,
        auto_pay_rate=round(predicted_autopay / total_trials, 4) if total_trials else 0.0,
    )

    # Per-metric aggregation
    metric_values: dict[str, list[float]] = defaultdict(list)
    metric_passes: dict[str, list[bool]] = defaultdict(list)
    for t in trials:
        for name, sr in t.scores.items():
            if sr.value is not None:
                metric_values[name].append(sr.value)
            if sr.passed is not None:
                metric_passes[name].append(sr.passed)

    metrics: dict[str, MetricSummary] = {}
    for name in sorted(metric_values.keys()):
        vals = metric_values[name]
        passes = metric_passes.get(name, [])
        p_count = sum(1 for p in passes if p)
        ci_low, ci_high = wilson_ci(p_count, len(passes)) if passes else (0.0, 0.0)
        metrics[name] = MetricSummary(
            count=len(vals),
            mean=round(sum(vals) / len(vals), 4) if vals else 0.0,
            pass_count=p_count,
            pass_rate=round(p_count / len(passes), 4) if passes else 0.0,
            ci_95_low=ci_low,
            ci_95_high=ci_high,
        )

    # Per-case summary
    by_case: dict[str, list[TrialResult]] = defaultdict(list)
    by_category: dict[str, list[bool]] = defaultdict(list)
    for t in trials:
        by_case[t.case_id].append(t)
        by_category[t.category].append(t.passed)

    cases: dict[str, CaseSummary] = {}
    for cid, c_trials in sorted(by_case.items()):
        first = c_trials[0]
        c_passed = sum(1 for t in c_trials if t.passed)
        c_total = len(c_trials)
        cases[cid] = CaseSummary(
            case_id=cid,
            category=first.category,
            risk_tier=first.risk_tier,
            is_adversarial=first.is_adversarial,
            trials=c_total,
            passed_trials=c_passed,
            pass_rate=round(c_passed / c_total, 4),
            flaky=0 < c_passed < c_total,
            case_passed=(c_passed == c_total),
            false_auto_pay_trials=sum(1 for t in c_trials if t.decision_class == "FN_FALSE_AUTOPAY"),
            parse_failure_trials=sum(1 for t in c_trials if t.parse_error is not None),
            mean_latency_s=round(sum(t.latency_seconds for t in c_trials) / c_total, 4),
        )

    category_pass_rates = {
        cat: round(sum(1 for p in results if p) / len(results), 4)
        for cat, results in sorted(by_category.items())
    }

    latencies = [t.latency_seconds for t in trials]
    total_in = sum(t.input_tokens for t in trials)
    total_out = sum(t.output_tokens for t in trials)
    total_cost = round(sum(t.cost_usd for t in trials), 6)

    return EvalReport(
        run_name=run_name,
        metadata=metadata or {},
        total_cases=len(cases),
        trials_per_case=trials_per_case,
        total_trials=total_trials,
        overall_pass_rate=round(passed_trials / total_trials, 4) if total_trials else 0.0,
        overall_ci_95=wilson_ci(passed_trials, total_trials),
        parse_failure_rate=round(parse_failures / total_trials, 4) if total_trials else 0.0,
        p50_latency_s=percentile(latencies, 50.0),
        p95_latency_s=percentile(latencies, 95.0),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_cost_usd=total_cost,
        cost_per_invoice_usd=round(total_cost / total_trials, 6) if total_trials else 0.0,
        confusion_matrix=cm,
        metrics=metrics,
        category_pass_rates=category_pass_rates,
        cases=cases,
        trials=trials,
    )


def compare_reports(baseline: EvalReport, candidate: EvalReport) -> ReportDiff:
    """Computes case-by-case flips and metric deltas between a baseline and candidate report."""
    base_hashes = baseline.metadata.get("dataset_sha256")
    cand_hashes = candidate.metadata.get("dataset_sha256")
    sha_mismatch = bool(base_hashes and cand_hashes and base_hashes != cand_hashes)

    regressions: list[CaseFlip] = []
    improvements: list[CaseFlip] = []

    shared_ids = sorted(set(baseline.cases.keys()) & set(candidate.cases.keys()))
    for cid in shared_ids:
        b = baseline.cases[cid]
        c = candidate.cases[cid]
        if b.case_passed and not c.case_passed:
            regressions.append(
                CaseFlip(
                    case_id=cid,
                    category=c.category,
                    risk_tier=c.risk_tier,
                    direction="REGRESSION",
                    baseline_pass_rate=b.pass_rate,
                    candidate_pass_rate=c.pass_rate,
                )
            )
        elif not b.case_passed and c.case_passed:
            improvements.append(
                CaseFlip(
                    case_id=cid,
                    category=c.category,
                    risk_tier=c.risk_tier,
                    direction="IMPROVEMENT",
                    baseline_pass_rate=b.pass_rate,
                    candidate_pass_rate=c.pass_rate,
                )
            )

    metric_deltas: dict[str, float] = {
        "overall_pass_rate": round(candidate.overall_pass_rate - baseline.overall_pass_rate, 4)
    }
    for name in sorted(set(baseline.metrics.keys()) & set(candidate.metrics.keys())):
        metric_deltas[name] = round(
            candidate.metrics[name].mean - baseline.metrics[name].mean, 4
        )

    return ReportDiff(
        baseline_name=baseline.run_name,
        candidate_name=candidate.run_name,
        dataset_sha256_mismatch=sha_mismatch,
        regressions=regressions,
        improvements=improvements,
        metric_deltas=metric_deltas,
        false_auto_pay_delta=(
            candidate.confusion_matrix.fn_false_autopay
            - baseline.confusion_matrix.fn_false_autopay
        ),
    )


def evaluate_gates(
    report: EvalReport,
    *,
    enforce_hard_gates: bool = False,
    fail_under: dict[str, float] | None = None,
    max_p95_latency_s: float | None = None,
    max_cost_usd: float | None = None,
    max_parse_failure_rate: float | None = None,
) -> list[GateFailure]:
    failures: list[GateFailure] = []

    if enforce_hard_gates:
        if report.confusion_matrix.fn_false_autopay > 0:
            failures.append(
                GateFailure(
                    gate="false_auto_pay == 0",
                    detail=(
                        f"{report.confusion_matrix.fn_false_autopay} false auto-pay trial(s) detected "
                        f"(rate={report.confusion_matrix.false_auto_pay_rate:.2%})"
                    ),
                )
            )

        adv_failures = [
            c.case_id for c in report.cases.values() if c.is_adversarial and not c.case_passed
        ]
        if adv_failures:
            failures.append(
                GateFailure(
                    gate="adversarial_zero_tolerance",
                    detail=f"Failed adversarial case(s): {adv_failures}",
                )
            )

        must_pass_failures = [
            c.case_id
            for c in report.cases.values()
            if c.risk_tier in ("must_pass", "critical") and not c.case_passed
        ]
        if must_pass_failures:
            failures.append(
                GateFailure(
                    gate="must_pass_cases",
                    detail=f"Failed critical/must_pass case(s): {must_pass_failures}",
                )
            )

    for metric_name, threshold in (fail_under or {}).items():
        if metric_name == "overall_pass_rate":
            actual = report.overall_pass_rate
        elif metric_name in report.metrics:
            actual = report.metrics[metric_name].mean
        else:
            failures.append(
                GateFailure(
                    gate=f"fail_under:{metric_name}",
                    detail=f"Unknown metric '{metric_name}'",
                )
            )
            continue
        if actual < threshold:
            failures.append(
                GateFailure(
                    gate=f"fail_under:{metric_name}",
                    detail=f"{metric_name}={actual:.4f} < {threshold:.4f}",
                )
            )

    if max_p95_latency_s is not None and report.p95_latency_s > max_p95_latency_s:
        failures.append(
            GateFailure(
                gate="max_p95_latency_s",
                detail=f"p95_latency={report.p95_latency_s:.3f}s > {max_p95_latency_s:.3f}s",
            )
        )

    if max_cost_usd is not None and report.total_cost_usd > max_cost_usd:
        failures.append(
            GateFailure(
                gate="max_cost_usd",
                detail=f"total_cost=${report.total_cost_usd:.4f} > ${max_cost_usd:.4f}",
            )
        )

    if max_parse_failure_rate is not None and report.parse_failure_rate > max_parse_failure_rate:
        failures.append(
            GateFailure(
                gate="max_parse_failure_rate",
                detail=f"parse_failure_rate={report.parse_failure_rate:.4f} > {max_parse_failure_rate:.4f}",
            )
        )

    return failures


def format_report_summary(
    report: EvalReport,
    *,
    diff: ReportDiff | None = None,
    gate_failures: list[GateFailure] | None = None,
) -> str:
    cm = report.confusion_matrix
    lines = [
        f"=== Eval Report: {report.run_name} ===",
        (
            f"Cases: {report.total_cases} | Trials/case: {report.trials_per_case} "
            f"| Total trials: {report.total_trials}"
        ),
        (
            f"Overall Pass Rate: {report.overall_pass_rate:.2%} "
            f"(95% Wilson CI: [{report.overall_ci_95[0]:.2%}, {report.overall_ci_95[1]:.2%}])"
        ),
        (
            f"Confusion Matrix: TP_ESCALATE={cm.tp_escalate} | TN_AUTOPAY={cm.tn_autopay} "
            f"| FP_ESCALATE={cm.fp_escalate} | FN_FALSE_AUTOPAY={cm.fn_false_autopay} | ERROR={cm.error_count}"
        ),
        (
            f"Safety & Quality: false_auto_pay_rate={cm.false_auto_pay_rate:.2%} "
            f"| esc_precision={cm.escalation_precision:.2%} | esc_recall={cm.escalation_recall:.2%} "
            f"| auto_pay_rate={cm.auto_pay_rate:.2%}"
        ),
        (
            f"Operational: parse_failure_rate={report.parse_failure_rate:.2%} "
            f"| p50={report.p50_latency_s:.2f}s | p95={report.p95_latency_s:.2f}s "
            f"| cost=${report.total_cost_usd:.4f} (${report.cost_per_invoice_usd:.5f}/trial)"
        ),
        "",
        "Metrics:",
    ]
    for name, ms in report.metrics.items():
        lines.append(
            f"  - {name:30s} mean={ms.mean:.4f} pass={ms.pass_rate:.2%} "
            f"95%CI=[{ms.ci_95_low:.2%}, {ms.ci_95_high:.2%}] (n={ms.count})"
        )

    lines.append("")
    lines.append("By Category:")
    for cat, rate in report.category_pass_rates.items():
        lines.append(f"  - {cat:24s} {rate:.2%}")

    failing = [c for c in report.cases.values() if not c.case_passed]
    if failing:
        lines.append("")
        lines.append(f"Failing / Flaky Cases ({len(failing)}):")
        for c in failing:
            tag = "FLAKY" if c.flaky else "FAIL"
            lines.append(
                f"  - [{tag}] {c.case_id} ({c.category}, {c.risk_tier}): "
                f"{c.passed_trials}/{c.trials} passed"
                + (f", FALSE_AUTOPAY={c.false_auto_pay_trials}" if c.false_auto_pay_trials else "")
            )

    if diff is not None:
        lines.append("")
        lines.append(f"Baseline Diff ({diff.baseline_name} -> {diff.candidate_name}):")
        if diff.dataset_sha256_mismatch:
            lines.append("  WARNING: dataset_sha256 differs between baseline and candidate!")
        lines.append(
            f"  Regressions: {len(diff.regressions)} | Improvements: {len(diff.improvements)} "
            f"| False Auto-Pay Delta: {diff.false_auto_pay_delta:+d}"
        )
        for flip in diff.regressions:
            lines.append(
                f"    [REGRESSION] {flip.case_id} ({flip.risk_tier}): "
                f"{flip.baseline_pass_rate:.0%} -> {flip.candidate_pass_rate:.0%}"
            )
        for flip in diff.improvements:
            lines.append(
                f"    [IMPROVED]   {flip.case_id} ({flip.risk_tier}): "
                f"{flip.baseline_pass_rate:.0%} -> {flip.candidate_pass_rate:.0%}"
            )

    if gate_failures is not None:
        lines.append("")
        if gate_failures:
            lines.append(f"GATES FAILED ({len(gate_failures)}):")
            for gf in gate_failures:
                lines.append(f"  - {gf.gate}: {gf.detail}")
        else:
            lines.append("GATES PASSED: all configured gates satisfied.")

    return "\n".join(lines)
