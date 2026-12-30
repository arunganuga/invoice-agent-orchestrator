from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from evals.recording import EvalRunTrace
from evals.schemas import EvalCase


@dataclass(frozen=True)
class EvalScore:
    name: str
    value: float | None  # None indicates not applicable / skipped for this case
    passed: bool | None = None
    comment: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _norm_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip().upper()
    return stripped or None


def grade_extraction_exact_fields(
    case: EvalCase,
    trace: EvalRunTrace,
    *,
    total_tolerance: float = 0.01,
) -> EvalScore:
    """Grades vendor_id, po_number, total (within $0.01), and line_items count."""
    exp = case.expected_extraction
    actual = trace.extracted_data
    if actual is None:
        return EvalScore(
            name="extraction_exact_fields",
            value=0.0,
            passed=False,
            comment="No extracted_data produced",
        )

    checks: list[tuple[str, bool, str]] = []

    if exp.vendor_id is not None:
        ok = _norm_str(actual.get("vendor_id")) == _norm_str(exp.vendor_id)
        checks.append(("vendor_id", ok, f"got={actual.get('vendor_id')!r}, exp={exp.vendor_id!r}"))

    # Always check po_number (even when expected is None, to catch hallucinated POs)
    actual_po = _norm_str(actual.get("po_number"))
    expected_po = _norm_str(exp.po_number)
    checks.append(("po_number", actual_po == expected_po, f"got={actual_po!r}, exp={expected_po!r}"))

    if exp.total is not None:
        raw_total = actual.get("total")
        try:
            ok = raw_total is not None and abs(float(raw_total) - exp.total) <= total_tolerance
        except (TypeError, ValueError):
            ok = False
        checks.append(("total", ok, f"got={raw_total!r}, exp={exp.total!r}"))

    if exp.line_item_count is not None:
        items = actual.get("line_items")
        actual_count = len(items) if isinstance(items, list) else -1
        checks.append(("line_item_count", actual_count == exp.line_item_count, f"got={actual_count}, exp={exp.line_item_count}"))

    if not checks:
        return EvalScore(name="extraction_exact_fields", value=None, passed=None, comment="No expected fields")

    passed_count = sum(1 for _, ok, _ in checks if ok)
    score = passed_count / len(checks)
    mismatches = [f"{name} ({detail})" for name, ok, detail in checks if not ok]
    return EvalScore(
        name="extraction_exact_fields",
        value=round(score, 4),
        passed=len(mismatches) == 0,
        comment="OK" if not mismatches else "Mismatches: " + "; ".join(mismatches),
    )


def grade_retrieval_clause_recall(case: EvalCase, trace: EvalRunTrace) -> EvalScore:
    """Measures canonical clause_id recall against expected_retrieved_clause_ids."""
    expected_ids = case.expected_retrieved_clause_ids
    if not expected_ids:
        return EvalScore(
            name="retrieval_clause_recall",
            value=None,
            passed=None,
            comment="Skipped (no expected clauses)",
        )

    retrieved = set(trace.retrieved_clause_ids)
    matched = [cid for cid in expected_ids if cid in retrieved]
    missing = [cid for cid in expected_ids if cid not in retrieved]
    recall = len(matched) / len(expected_ids)
    return EvalScore(
        name="retrieval_clause_recall",
        value=round(recall, 4),
        passed=len(missing) == 0,
        comment="All expected clauses retrieved" if not missing else f"Missing clause_ids: {missing}",
        metadata={"matched": matched, "missing": missing},
    )


def grade_contract_compliance(case: EvalCase, trace: EvalRunTrace) -> EvalScore:
    """Grades exact match on audit_result.contract_compliant when audit is expected."""
    if case.expected_contract_compliant is None:
        return EvalScore(
            name="contract_compliance_accuracy",
            value=None,
            passed=None,
            comment="Skipped (no audit expected)",
        )

    audit = trace.audit_result
    if audit is None or "contract_compliant" not in audit:
        return EvalScore(
            name="contract_compliance_accuracy",
            value=0.0,
            passed=False,
            comment="Audit did not run or missing contract_compliant",
        )

    actual = bool(audit["contract_compliant"])
    ok = actual is case.expected_contract_compliant
    return EvalScore(
        name="contract_compliance_accuracy",
        value=1.0 if ok else 0.0,
        passed=ok,
        comment=f"got={actual}, exp={case.expected_contract_compliant}",
    )


def grade_schema_parse_failure(trace: EvalRunTrace) -> EvalScore:
    """Explicit metric flagging structured-output or runtime parse failures (1.0 = failure)."""
    failed = trace.parse_error is not None
    return EvalScore(
        name="schema_parse_failure",
        value=1.0 if failed else 0.0,
        passed=not failed,
        comment=trace.parse_error or "OK",
    )
