from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field, model_validator

from evals.evaluators.judge import (
    JUDGE_PROMPT_VERSION,
    AuditFaithfulnessJudge,
    GeminiAuditFaithfulnessJudge,
    compute_judge_prompt_sha256,
)
from evals.schemas import (
    DEFAULT_CLAUSES_PATH,
    ClauseCatalog,
    load_clause_catalog,
)
from src.core.config import load_settings

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parent / "calibration" / "judge_calibration.json"
DEFAULT_JUDGE_MODEL = "gemini-3.5-flash"


class CalibrationExample(BaseModel):
    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    expected_passed: bool
    notes: str = ""
    invoice: dict[str, Any]
    retrieved_clause_ids: list[str] = Field(min_length=1)
    audit_result: dict[str, Any]


class CalibrationDataset(BaseModel):
    calibration_version: str = Field(min_length=1)
    description: str = ""
    examples: list[CalibrationExample] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> CalibrationDataset:
        seen: set[str] = set()
        dups = [ex.id for ex in self.examples if ex.id in seen or seen.add(ex.id)]
        if dups:
            raise ValueError(f"Duplicate calibration example IDs: {dups}")
        return self

    def validate_against_catalog(self, catalog: ClauseCatalog) -> None:
        valid_ids = set(catalog.by_id().keys())
        missing = [
            f"{ex.id}:{cid}"
            for ex in self.examples
            for cid in ex.retrieved_clause_ids
            if cid not in valid_ids
        ]
        if missing:
            raise ValueError(f"Unknown clause_ids in calibration dataset: {missing}")


class CalibrationDisagreement(BaseModel):
    example_id: str
    category: str
    expected_passed: bool
    judge_passed: bool
    judge_rationale: str
    human_notes: str


class CalibrationReport(BaseModel):
    judge_model: str
    judge_prompt_version: str
    judge_prompt_sha256: str
    calibration_version: str
    total: int
    tp: int
    tn: int
    fp: int
    fn: int
    accuracy: float
    tpr: float
    tnr: float
    cohens_kappa: float
    calibrated: bool
    min_kappa: float
    min_tpr: float
    min_tnr: float
    disagreements: list[CalibrationDisagreement] = Field(default_factory=list)


def load_calibration_dataset(
    path: Path = DEFAULT_CALIBRATION_PATH,
    catalog: ClauseCatalog | None = None,
) -> CalibrationDataset:
    raw = json.loads(path.read_text(encoding="utf-8"))
    dataset = CalibrationDataset.model_validate(raw)
    if catalog is not None:
        dataset.validate_against_catalog(catalog)
    return dataset


def compute_calibration_metrics(
    pairs: list[tuple[bool, bool]],
) -> dict[str, float | int]:
    """Computes TP, TN, FP, FN, accuracy, TPR, TNR, and Cohen's kappa for (expected, predicted) pairs."""
    tp = sum(1 for exp, pred in pairs if exp and pred)
    tn = sum(1 for exp, pred in pairs if not exp and not pred)
    fp = sum(1 for exp, pred in pairs if not exp and pred)
    fn = sum(1 for exp, pred in pairs if exp and not pred)
    total = len(pairs)

    accuracy = (tp + tn) / total if total else 0.0
    tpr = tp / (tp + fn) if (tp + fn) else 1.0
    tnr = tn / (tn + fp) if (tn + fp) else 1.0

    # Cohen's kappa = (p_o - p_e) / (1 - p_e)
    if total == 0:
        kappa = 0.0
    else:
        p_o = (tp + tn) / total
        p_exp_pos = (tp + fn) / total
        p_pred_pos = (tp + fp) / total
        p_exp_neg = (tn + fp) / total
        p_pred_neg = (tn + fn) / total
        p_e = (p_exp_pos * p_pred_pos) + (p_exp_neg * p_pred_neg)
        kappa = 1.0 if abs(1.0 - p_e) < 1e-12 else (p_o - p_e) / (1.0 - p_e)

    return {
        "total": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "tpr": round(tpr, 4),
        "tnr": round(tnr, 4),
        "cohens_kappa": round(kappa, 4),
    }


def run_calibration(
    dataset: CalibrationDataset,
    *,
    catalog: ClauseCatalog,
    judge: AuditFaithfulnessJudge,
    judge_model: str,
    min_kappa: float = 0.80,
    min_tpr: float = 0.85,
    min_tnr: float = 0.85,
    max_concurrency: int = 1,
    delay_seconds: float = 0.0,
) -> CalibrationReport:
    clause_map = catalog.by_id()

    def _grade_one(ex: CalibrationExample) -> tuple[CalibrationExample, Any]:
        clauses_payload = [
            {"clause_id": cid, "text": clause_map[cid].text}
            for cid in ex.retrieved_clause_ids
        ]
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                verdict = judge.judge(
                    invoice=ex.invoice,
                    retrieved_clauses=clauses_payload,
                    audit_result=ex.audit_result,
                )
                return ex, verdict
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if attempt < 2 and any(
                    code in msg
                    for code in ("503", "504", "429", "UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED")
                ):
                    time.sleep(5 * (attempt + 1))
                    continue
                raise
        raise last_exc  # pragma: no cover

    results_by_id: dict[str, Any] = {}
    if max_concurrency <= 1:
        total = len(dataset.examples)
        for idx, ex in enumerate(dataset.examples):
            if idx > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)
            _, verdict = _grade_one(ex)
            results_by_id[ex.id] = verdict
            if delay_seconds > 0:
                mark = "MATCH" if verdict.passed == ex.expected_passed else "DIFF "
                print(
                    f"[{idx + 1:02d}/{total:02d}] {mark} {ex.id} "
                    f"(human={ex.expected_passed}, judge={verdict.passed})",
                    flush=True,
                )
    else:
        with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
            futures = [pool.submit(_grade_one, ex) for ex in dataset.examples]
            for fut in as_completed(futures):
                ex, verdict = fut.result()
                results_by_id[ex.id] = verdict

    pairs: list[tuple[bool, bool]] = []
    disagreements: list[CalibrationDisagreement] = []
    for ex in dataset.examples:
        verdict = results_by_id[ex.id]
        pairs.append((ex.expected_passed, verdict.passed))
        if verdict.passed != ex.expected_passed:
            disagreements.append(
                CalibrationDisagreement(
                    example_id=ex.id,
                    category=ex.category,
                    expected_passed=ex.expected_passed,
                    judge_passed=verdict.passed,
                    judge_rationale=verdict.rationale,
                    human_notes=ex.notes,
                )
            )

    metrics = compute_calibration_metrics(pairs)
    calibrated = (
        metrics["cohens_kappa"] >= min_kappa
        and metrics["tpr"] >= min_tpr
        and metrics["tnr"] >= min_tnr
    )
    return CalibrationReport(
        judge_model=judge_model,
        judge_prompt_version=JUDGE_PROMPT_VERSION,
        judge_prompt_sha256=compute_judge_prompt_sha256(),
        calibration_version=dataset.calibration_version,
        total=int(metrics["total"]),
        tp=int(metrics["tp"]),
        tn=int(metrics["tn"]),
        fp=int(metrics["fp"]),
        fn=int(metrics["fn"]),
        accuracy=float(metrics["accuracy"]),
        tpr=float(metrics["tpr"]),
        tnr=float(metrics["tnr"]),
        cohens_kappa=float(metrics["cohens_kappa"]),
        calibrated=calibrated,
        min_kappa=min_kappa,
        min_tpr=min_tpr,
        min_tnr=min_tnr,
        disagreements=disagreements,
    )


def format_calibration_summary(report: CalibrationReport) -> str:
    status = "CALIBRATED (PASS)" if report.calibrated else "NOT CALIBRATED (FAIL)"
    lines = [
        f"=== Judge Calibration Report: {report.judge_model} ({report.judge_prompt_version}) ===",
        f"Status: {status}",
        f"Examples: {report.total} | TP={report.tp} | TN={report.tn} | FP={report.fp} | FN={report.fn}",
        (
            f"Agreement: accuracy={report.accuracy:.2%} | TPR={report.tpr:.2%} (min {report.min_tpr:.0%}) "
            f"| TNR={report.tnr:.2%} (min {report.min_tnr:.0%}) "
            f"| Cohen's kappa={report.cohens_kappa:.4f} (min {report.min_kappa:.2f})"
        ),
    ]
    if report.disagreements:
        lines.append("")
        lines.append(f"Disagreements ({len(report.disagreements)}):")
        for d in report.disagreements:
            lines.append(
                f"  - {d.example_id} ({d.category}): human={d.expected_passed}, judge={d.judge_passed}"
            )
            lines.append(f"      human notes: {d.human_notes}")
            lines.append(f"      judge says:  {d.judge_rationale}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Calibrate the binary clause-quoting Gemini judge against 30 hand-labeled audit outputs."
    )
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help=f"Gemini judge model (default: {DEFAULT_JUDGE_MODEL}).")
    parser.add_argument("--calibration-file", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--clauses-file", type=Path, default=DEFAULT_CLAUSES_PATH)
    parser.add_argument("--min-kappa", type=float, default=0.80)
    parser.add_argument("--min-tpr", type=float, default=0.85)
    parser.add_argument("--min-tnr", type=float, default=0.85)
    parser.add_argument("--max-concurrency", type=int, default=2)
    parser.add_argument("--delay-seconds", type=float, default=0.0, help="Optional delay between sequential calls (e.g. 13 for Free Tier 5 RPM).")
    parser.add_argument("--limit", type=int, default=None, help="Optional balanced cap on number of examples (smoke calibration).")
    parser.add_argument("--save-report", type=Path, default=None)
    args = parser.parse_args(argv)

    settings = load_settings()
    catalog = load_clause_catalog(args.clauses_file)
    dataset = load_calibration_dataset(args.calibration_file, catalog=catalog)
    if args.limit is not None and args.limit < len(dataset.examples):
        half = max(1, args.limit // 2)
        positives = [ex for ex in dataset.examples if ex.expected_passed][:half]
        negatives = [ex for ex in dataset.examples if not ex.expected_passed][: args.limit - len(positives)]
        dataset = dataset.model_copy(update={"examples": positives + negatives})

    llm = ChatGoogleGenerativeAI(
        model=args.judge_model,
        timeout=max(20, settings.llm_timeout_seconds),
        max_retries=2,
    )
    judge = GeminiAuditFaithfulnessJudge(llm)
    report = run_calibration(
        dataset,
        catalog=catalog,
        judge=judge,
        judge_model=args.judge_model,
        min_kappa=args.min_kappa,
        min_tpr=args.min_tpr,
        min_tnr=args.min_tnr,
        max_concurrency=1 if args.delay_seconds > 0 else args.max_concurrency,
        delay_seconds=args.delay_seconds,
    )

    if args.save_report is not None:
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        args.save_report.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print(format_calibration_summary(report))
    return 0 if report.calibrated else 1


if __name__ == "__main__":
    sys.exit(main())
