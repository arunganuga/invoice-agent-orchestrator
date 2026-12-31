from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from evals.redaction import redact_pii
from src.core.config import load_settings
from src.domain.enums import OverrideReasonCode

AI_ERROR_REASONS = (
    OverrideReasonCode.FALSE_POSITIVE_AUDIT.value,
    OverrideReasonCode.EXTRACTION_ERROR.value,
)


def build_candidate_case(
    *,
    thread_id: str,
    source_kind: str,  # "human_override" | "false_auto_pay"
    raw_invoice_text: str,
    state: dict[str, Any],
    reason_code: str | None = None,
    comment: str | None = None,
) -> dict[str, Any]:
    """Builds a PII-redacted, review-ready EvalCase candidate dict from a production thread."""
    extracted = state.get("extracted_data") or {}
    po_record = state.get("po_record")
    line_items = extracted.get("line_items") or []

    expected_final_status = "PAID" if source_kind == "human_override" else "AWAITING_REVIEW"
    risk_tier = "critical" if source_kind == "false_auto_pay" else "standard"
    category = (
        "prod_false_autopay"
        if source_kind == "false_auto_pay"
        else f"prod_override_{(reason_code or 'unspecified').lower()}"
    )

    desc_parts = [f"Exported from production thread {thread_id} ({source_kind})"]
    if reason_code:
        desc_parts.append(f"reason={reason_code}")
    if comment:
        desc_parts.append(f"note={redact_pii(comment)}")

    return {
        "id": f"prod-{thread_id[-8:]}",
        "category": category,
        "risk_tier": risk_tier,
        "description": "; ".join(desc_parts),
        "raw_invoice_text": redact_pii(raw_invoice_text),
        "po_fixture": po_record,
        "expected_extraction": {
            "vendor_id": extracted.get("vendor_id"),
            "po_number": extracted.get("po_number"),
            "total": extracted.get("total"),
            "line_item_count": len(line_items) if isinstance(line_items, list) else None,
        },
        "expected_retrieved_clause_ids": [],
        "expected_violated_clause_ids": [],
        "expected_contract_compliant": True if source_kind == "human_override" else False,
        "expected_final_status": expected_final_status,
        "_review_required": "Verify expected_extraction, clause_ids, and expected_final_status before merging into dev.json.",
    }


def export_candidates_from_db(
    *,
    database_url: str,
    include_all_overrides: bool = False,
) -> list[dict[str, Any]]:
    """Queries Postgres for AI-attributed overrides and false auto-pay audits, returning redacted candidates."""
    candidates: list[dict[str, Any]] = []
    seen_threads: set[str] = set()

    with ConnectionPool(
        database_url,
        min_size=1,
        max_size=4,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    ) as pool:
        checkpointer = PostgresSaver(conn=pool)

        with pool.connection() as conn:
            with conn.cursor() as cur:
                # 1. Failed auto-pay QA spot checks (highest priority: false auto-pays)
                cur.execute(
                    """
                    SELECT thread_id
                    FROM workflow_threads
                    WHERE audit_review_valid = FALSE
                    ORDER BY audit_reviewed_at DESC NULLS LAST
                    """
                )
                false_autopays = cur.fetchall()

                # 2. Human overrides (ESCALATE -> approve)
                if include_all_overrides:
                    cur.execute(
                        """
                        SELECT thread_id, override_reason_code, comment
                        FROM workflow_decisions
                        WHERE decision = 'approve'
                        ORDER BY decided_at DESC
                        """
                    )
                else:
                    cur.execute(
                        """
                        SELECT thread_id, override_reason_code, comment
                        FROM workflow_decisions
                        WHERE decision = 'approve'
                          AND override_reason_code = ANY(%s)
                        ORDER BY decided_at DESC
                        """,
                        (list(AI_ERROR_REASONS),),
                    )
                overrides = cur.fetchall()

        def _load_state(tid: str) -> dict[str, Any] | None:
            tup = checkpointer.get_tuple({"configurable": {"thread_id": tid}})
            if tup is None:
                return None
            return tup.checkpoint.get("channel_values") or {}

        for row in false_autopays:
            tid = row["thread_id"]
            if tid in seen_threads:
                continue
            state = _load_state(tid)
            if not state or not state.get("raw_invoice_text"):
                continue
            seen_threads.add(tid)
            candidates.append(
                build_candidate_case(
                    thread_id=tid,
                    source_kind="false_auto_pay",
                    raw_invoice_text=str(state["raw_invoice_text"]),
                    state=state,
                )
            )

        for row in overrides:
            tid = row["thread_id"]
            if tid in seen_threads:
                continue
            state = _load_state(tid)
            if not state or not state.get("raw_invoice_text"):
                continue
            seen_threads.add(tid)
            candidates.append(
                build_candidate_case(
                    thread_id=tid,
                    source_kind="human_override",
                    raw_invoice_text=str(state["raw_invoice_text"]),
                    state=state,
                    reason_code=row.get("override_reason_code"),
                    comment=row.get("comment"),
                )
            )

    return candidates


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Export PII-redacted candidate eval cases from production overrides & false auto-pay audits."
    )
    parser.add_argument(
        "--include-all-overrides",
        action="store_true",
        help="Include all approve overrides (default: only FALSE_POSITIVE_AUDIT & EXTRACTION_ERROR + false auto-pays).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output file path (defaults to stdout).",
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    candidates = export_candidates_from_db(
        database_url=settings.database_url,
        include_all_overrides=args.include_all_overrides,
    )
    rendered = json.dumps(candidates, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Exported {len(candidates)} redacted candidate case(s) to {args.output}")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
