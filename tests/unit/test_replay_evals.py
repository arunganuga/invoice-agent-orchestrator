import pytest

from evals.evaluators.trajectory_replay import (
    ReplayRunTrace,
    ReplayToolTransport,
    evaluate_replay_trace,
    grade_decision_consistency,
    grade_handoff_accuracy,
    grade_step_efficiency,
    grade_tool_selection_f1,
)
from evals.replay_eval import (
    format_replay_summary,
    run_replay_evaluation,
)
from evals.replay_schemas import RecordedToolCall, ReplayDataset, load_replay_dataset
from src.domain.schemas import AuditResult, ExtractedInvoice, LineItem
from tests.fakes import FakeAuditor, FakeExtractor


def test_replay_dataset_loads_validates_and_hashes():
    ds = load_replay_dataset()
    assert len(ds.cases) == 6
    assert len(ds.content_sha256()) == 64
    assert ds.content_sha256() == ds.content_sha256()

    with pytest.raises(ValueError, match="Duplicate replay case IDs"):
        ReplayDataset(
            dataset_name="dup",
            dataset_version="1.0.0",
            cases=[ds.cases[0], ds.cases[0]],
        )


def test_replay_tool_transport_exact_fallback_and_unexpected():
    transport = ReplayToolTransport(
        [
            RecordedToolCall(
                tool_name="lookup_purchase_order",
                arguments={"po_number": "PO-9002"},
                response={"po_number": "PO-9002", "status": "OPEN"},
            ),
            RecordedToolCall(
                tool_name="search_vendor_contracts",
                arguments={"vendor_id": "VEND-101", "query": "Cloud Server Racks"},
                response=["Standard pricing is $350."],
            ),
        ]
    )

    # Exact case-insensitive match
    assert transport.call_tool("lookup_purchase_order", {"po_number": "po-9002"}) == {
        "po_number": "PO-9002",
        "status": "OPEN",
    }
    # Fallback by tool_name when LLM phrases query slightly differently
    assert transport.call_tool("search_vendor_contracts", {"vendor_id": "VEND-101", "query": "racks pricing"}) == [
        "Standard pricing is $350."
    ]
    # Unrecorded tool flagged in unexpected_calls
    assert transport.call_tool("unrecorded_tool", {"x": 1}) is None
    assert len(transport.unexpected_calls) == 1
    assert transport.unexpected_calls[0][0] == "unrecorded_tool"


def test_trajectory_replay_evaluators():
    ds = load_replay_dataset()
    clean_case = next(c for c in ds.cases if c.id == "replay-clean-01")
    missing_po_case = next(c for c in ds.cases if c.id == "replay-missing-po-01")

    good_trace = ReplayRunTrace(
        case_id=clean_case.id,
        final_status="PAID",
        handoff_pairs=list(clean_case.expected_handoff_pairs),
        called_tool_names=list(clean_case.expected_tool_names),
        tool_call_count=5,
    )
    scores = evaluate_replay_trace(clean_case, good_trace)
    assert scores["tool_selection_f1"].value == 1.0
    assert scores["handoff_accuracy"].value == 1.0
    assert scores["step_efficiency"].value == 1.0
    assert scores["decision_consistency"].value == 1.0

    # Over-budget & exhausted trace
    bad_trace = ReplayRunTrace(
        case_id=clean_case.id,
        final_status="AWAITING_REVIEW",
        handoff_pairs=[("supervisor", "contract_investigator")],
        called_tool_names=["lookup_purchase_order"],
        tool_call_count=12,
        budget_exhausted=True,
    )
    assert grade_tool_selection_f1(clean_case, bad_trace).passed is False
    assert grade_handoff_accuracy(clean_case, bad_trace).value == 0.0
    assert grade_step_efficiency(clean_case, bad_trace).value == 0.5
    assert grade_decision_consistency(clean_case, bad_trace).passed is False

    # Missing-PO trace expects 0 tools
    zero_tool_trace = ReplayRunTrace(
        case_id=missing_po_case.id,
        final_status="AWAITING_REVIEW",
        handoff_pairs=[("supervisor", "extract"), ("supervisor", "validate")],
        called_tool_names=[],
        tool_call_count=0,
    )
    assert grade_tool_selection_f1(missing_po_case, zero_tool_trace).value == 1.0


def test_run_replay_evaluation_end_to_end_local_and_langfuse():
    ds = load_replay_dataset()
    subset = ds.model_copy(
        update={
            "cases": [
                c for c in ds.cases if c.id in ("replay-clean-01", "replay-duplicate-fraud-01")
            ]
        }
    )

    class RoutingExtractor:
        def extract(self, raw_text: str, attempt: int) -> ExtractedInvoice:
            return ExtractedInvoice(
                vendor_id="VEND-101",
                po_number="PO-9002",
                line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
                total=3500.0,
            )

    report = run_replay_evaluation(
        run_name="replay-unit-test",
        dataset=subset,
        extractor=RoutingExtractor(),
        auditor=FakeAuditor(AuditResult(contract_compliant=True, discrepancies=[])),
        model="gemini-3.5-flash-lite",
        langfuse_client=None,
    )
    assert report.total_cases == 2
    assert report.passed_cases == 2
    assert report.pass_rate == 1.0
    assert report.false_auto_pay_count == 0
    assert report.metric_means["tool_selection_f1"] == 1.0
    assert report.metric_means["handoff_accuracy"] == 1.0
    assert "FN_FALSE_AUTOPAY=0" in format_replay_summary(report)

    # Langfuse run_experiment integration path
    recorded_evals = []

    class FakeLangfuse:
        def __init__(self) -> None:
            self.flushed = False

        def run_experiment(self, *, name, run_name, data, task, evaluators, max_concurrency, metadata):
            for item in data:
                out = task(item=item)
                for ev in evaluators:
                    recorded_evals.extend(ev(output=out))

        def flush(self) -> None:
            self.flushed = True

    fake_lf = FakeLangfuse()
    lf_report = run_replay_evaluation(
        run_name="replay-lf-test",
        dataset=subset,
        extractor=RoutingExtractor(),
        auditor=FakeAuditor(AuditResult(contract_compliant=True, discrepancies=[])),
        model="gemini-3.5-flash-lite",
        langfuse_client=fake_lf,
    )
    assert fake_lf.flushed is True
    assert lf_report.passed_cases == 2
    assert any(e.name == "tool_selection_f1" and e.value == 1.0 for e in recorded_evals)
    assert any(e.name == "handoff_accuracy" and e.value == 1.0 for e in recorded_evals)
