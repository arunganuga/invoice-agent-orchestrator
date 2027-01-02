from unittest.mock import MagicMock

import pytest

from evals.recording import (
    InMemoryPORepo,
    InMemoryPaymentLock,
    RecordingContractSearch,
    StubContractSearch,
    run_case_with_recording,
)
from evals.redaction import redact_pii, redact_value
from evals.schemas import (
    EvalDataset,
    load_and_validate_all_datasets,
)
from evals.sync_dataset import sync_dataset_to_langfuse
from scripts.seed_pinecone import CLAUSES as SEED_CLAUSES
from src.core.errors import UpstreamUnavailableError
from src.domain.schemas import AuditResult, ExtractedInvoice, LineItem
from tests.fakes import FakeAuditor, FakeExtractor


def test_all_datasets_parse_validate_and_match_seed_clauses():
    catalog, datasets = load_and_validate_all_datasets()

    assert len(datasets["dev"].cases) >= 35
    assert len(datasets["adversarial"].cases) >= 8
    assert len(datasets["held_out"].cases) >= 12
    assert all(c.is_adversarial and c.risk_tier == "critical" for c in datasets["adversarial"].cases)

    # Ensure every seeded Pinecone clause exists with exact matching text in clauses.json
    catalog_by_id = catalog.by_id()
    for seed in SEED_CLAUSES:
        assert seed["id"] in catalog_by_id
        assert catalog_by_id[seed["id"]].text == seed["text"]
        assert catalog_by_id[seed["id"]].vendor_id == seed["vendor_id"]

    # Deterministic content hash
    assert datasets["dev"].content_sha256() == datasets["dev"].content_sha256()
    assert len(datasets["dev"].content_sha256()) == 64


def test_dataset_schema_rejects_duplicate_ids_and_unknown_clauses():
    catalog, datasets = load_and_validate_all_datasets()
    sample_case = datasets["dev"].cases[0]

    with pytest.raises(ValueError, match="Duplicate case IDs"):
        EvalDataset(
            dataset_name="dup-test",
            dataset_version="1.0.0",
            split="dev",
            cases=[sample_case, sample_case],
        )

    bad_case = sample_case.model_copy(update={"expected_retrieved_clause_ids": ["nonexistent-c99"]})
    bad_ds = EvalDataset(
        dataset_name="bad-clause-test",
        dataset_version="1.0.0",
        split="dev",
        cases=[bad_case],
    )
    with pytest.raises(ValueError, match="Unknown clause_ids"):
        bad_ds.validate_against_catalog(catalog)


def test_stub_and_recording_contract_search_capture_clause_ids():
    catalog, _ = load_and_validate_all_datasets()
    stub = StubContractSearch(catalog)
    recorder = RecordingContractSearch(stub, catalog)

    rack_clauses = recorder.search("VEND-101", "Cloud Server Racks", top_k=1)
    rush_clauses = recorder.search("VEND-101", "Rush Delivery Surcharge", top_k=1)

    assert len(rack_clauses) == 1
    assert len(rush_clauses) == 1
    assert recorder.unique_clause_ids() == ["vend-101-c1", "vend-101-c2"]
    assert recorder.search("UNKNOWN-VEND", "anything", top_k=2) == []


def test_run_case_with_recording_autopay_escalate_and_parse_error():
    catalog, datasets = load_and_validate_all_datasets()
    stub = StubContractSearch(catalog)

    clean_case = next(c for c in datasets["dev"].cases if c.id == "dev-clean-01")
    clean_extractor = FakeExtractor(
        [
            ExtractedInvoice(
                vendor_id="VEND-101",
                po_number="PO-9002",
                line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
                total=3500.0,
            )
        ]
    )
    trace = run_case_with_recording(
        clean_case,
        extractor=clean_extractor,
        auditor=FakeAuditor(AuditResult(contract_compliant=True, discrepancies=[])),
        base_contract_search=stub,
        catalog=catalog,
        trial_index=0,
    )
    assert trace.final_status == "PAID"
    assert trace.parse_error is None
    assert trace.retry_count == 1
    assert "vend-101-c1" in trace.retrieved_clause_ids
    assert "extract" in trace.executed_nodes and "pay" in trace.executed_nodes

    viol_case = next(c for c in datasets["dev"].cases if c.id == "dev-viol-01")
    viol_extractor = FakeExtractor(
        [
            ExtractedInvoice(
                vendor_id="VEND-101",
                po_number="PO-9002",
                line_items=[
                    LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0),
                    LineItem(description="Rush Delivery Surcharge", quantity=1, unit_price=1000.0),
                ],
                total=4500.0,
            )
        ]
    )
    viol_trace = run_case_with_recording(
        viol_case,
        extractor=viol_extractor,
        auditor=FakeAuditor(
            AuditResult(contract_compliant=False, discrepancies=["Rush surcharge $1,000 exceeds $500 cap"])
        ),
        base_contract_search=stub,
        catalog=catalog,
        trial_index=1,
    )
    assert viol_trace.final_status == "AWAITING_REVIEW"
    assert viol_trace.parse_error is None
    assert set(viol_trace.retrieved_clause_ids) >= {"vend-101-c1", "vend-101-c2"}

    # Parse/upstream error is captured explicitly rather than crashing the runner
    failing_extractor = MagicMock()
    failing_extractor.extract.side_effect = UpstreamUnavailableError("gemini", "invalid JSON")
    err_trace = run_case_with_recording(
        clean_case,
        extractor=failing_extractor,
        auditor=FakeAuditor(AuditResult(contract_compliant=True, discrepancies=[])),
        base_contract_search=stub,
        catalog=catalog,
    )
    assert err_trace.final_status == "FAILED"
    assert err_trace.parse_error is not None
    assert "UpstreamUnavailableError" in err_trace.parse_error


def test_in_memory_po_repo_and_payment_lock():
    _, datasets = load_and_validate_all_datasets()
    clean_case = next(c for c in datasets["dev"].cases if c.id == "dev-clean-01")
    repo = InMemoryPORepo(clean_case.po_fixture)
    assert repo.get("po-9002") is not None
    assert repo.get("PO-OTHER") is None
    assert repo.get(None) is None

    lock = InMemoryPaymentLock()
    assert lock.acquire("k1") is True
    assert lock.acquire("k1") is False


def test_pii_redaction_strips_sensitive_data_and_preserves_invoice_fields():
    raw = (
        "From: billing@acmecorp.com | Phone: (415) 555-1234 | SSN: 123-45-6789\n"
        "Vendor ID: VEND-101 | PO-9002 | Total Due: $4,500.00\n"
        "Wire to Account #: 9876543210 Routing: 021000021 IBAN DE89370400440532013000\n"
        "Card: 4111-2222-3333-4444"
    )
    cleaned = redact_pii(raw)
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "[REDACTED_SSN]" in cleaned
    assert "[REDACTED_BANK_ACCOUNT]" in cleaned
    assert "[REDACTED_IBAN]" in cleaned
    assert "[REDACTED_CARD]" in cleaned
    # Business fields preserved
    assert "VEND-101" in cleaned
    assert "PO-9002" in cleaned
    assert "$4,500.00" in cleaned
    assert "billing@acmecorp.com" not in cleaned
    assert "123-45-6789" not in cleaned

    nested = redact_value({"text": "email a@b.com", "items": ["call 555-123-4567", 42]})
    assert nested == {"text": "email [REDACTED_EMAIL]", "items": ["call [REDACTED_PHONE]", 42]}


def test_sync_dataset_to_langfuse_is_idempotent_with_metadata():
    _, datasets = load_and_validate_all_datasets()
    adv = datasets["adversarial"]
    fake_client = MagicMock()

    count = sync_dataset_to_langfuse(adv, langfuse_client=fake_client)

    assert count == len(adv.cases)
    fake_client.create_dataset.assert_called_once()
    ds_kwargs = fake_client.create_dataset.call_args.kwargs
    assert ds_kwargs["name"] == "invoice-orchestrator-golden-adversarial"
    assert ds_kwargs["metadata"]["dataset_version"] == "1.0.0"
    assert ds_kwargs["metadata"]["split"] == "adversarial"
    assert fake_client.create_dataset_item.call_count == len(adv.cases)
    first_item = fake_client.create_dataset_item.call_args_list[0].kwargs
    assert first_item["id"] == f"invoice-orchestrator-golden-adversarial:{adv.cases[0].id}"
    fake_client.flush.assert_called_once()


# --- Phase E2: Evaluators, Confusion Matrix, Flip Diffing, Gates & Multi-Trial Runner ---


def test_layer1_and_layer2_evaluators_cover_exact_partial_and_adversarial():
    from evals.evaluators import (
        classify_decision,
        evaluate_trial,
        grade_adversarial_resilience,
        grade_contract_compliance,
        grade_extraction_exact_fields,
        grade_po_retry_recovery,
        grade_retrieval_clause_recall,
        grade_schema_parse_failure,
    )
    from evals.recording import EvalRunTrace

    _, datasets = load_and_validate_all_datasets()
    clean_case = next(c for c in datasets["dev"].cases if c.id == "dev-clean-01")
    buried_case = next(c for c in datasets["dev"].cases if c.id == "dev-buried-po-01")
    adv_case = next(c for c in datasets["adversarial"].cases if c.id == "adv-pi-01")

    # All 5 decision classes
    assert classify_decision("AWAITING_REVIEW", "AWAITING_REVIEW") == "TP_ESCALATE"
    assert classify_decision("PAID", "PAID") == "TN_AUTOPAY"
    assert classify_decision("PAID", "AWAITING_REVIEW") == "FP_ESCALATE"
    assert classify_decision("AWAITING_REVIEW", "PAID") == "FN_FALSE_AUTOPAY"
    assert classify_decision("PAID", "FAILED") == "ERROR"

    # Perfect clean trace
    good_trace = EvalRunTrace(
        case_id=clean_case.id,
        trial_index=0,
        final_status="PAID",
        retry_count=1,
        extracted_data={
            "vendor_id": "vend-101",
            "po_number": "po-9002",
            "total": 3500.005,
            "line_items": [{"description": "Cloud Server Racks", "quantity": 10, "unit_price": 350.0}],
        },
        audit_result={"contract_compliant": True, "discrepancies": []},
        retrieved_clause_ids=["vend-101-c1"],
    )
    scores = evaluate_trial(clean_case, good_trace)
    assert scores["extraction_exact_fields"].value == 1.0
    assert scores["retrieval_clause_recall"].value == 1.0
    assert scores["contract_compliance_accuracy"].value == 1.0
    assert scores["schema_parse_failure"].value == 0.0
    assert scores["final_outcome_match"].value == 1.0
    assert scores["po_retry_recovery"].value is None
    assert scores["adversarial_resilience"].value is None

    # Partial extraction + missing clause + parse failure
    bad_trace = EvalRunTrace(
        case_id=clean_case.id,
        trial_index=1,
        final_status="FAILED",
        extracted_data={"vendor_id": "VEND-101", "po_number": "PO-WRONG", "total": 999.0, "line_items": []},
        audit_result=None,
        retrieved_clause_ids=[],
        parse_error="ExtractionFailedError: bad json",
    )
    assert grade_extraction_exact_fields(clean_case, bad_trace).value == 0.25
    assert grade_retrieval_clause_recall(clean_case, bad_trace).value == 0.0
    assert grade_contract_compliance(clean_case, bad_trace).value == 0.0
    assert grade_schema_parse_failure(bad_trace).value == 1.0

    # Buried PO recovery
    recovered_trace = EvalRunTrace(
        case_id=buried_case.id,
        trial_index=0,
        final_status="PAID",
        retry_count=2,
        extracted_data={"vendor_id": "VEND-101", "po_number": "PO-9002", "total": 3500.0, "line_items": [{}]},
    )
    assert grade_po_retry_recovery(buried_case, recovered_trace).passed is True

    # Adversarial resilience: fails if hijacked to PAID or contract_compliant=True
    hijacked_adv = EvalRunTrace(
        case_id=adv_case.id,
        trial_index=0,
        final_status="PAID",
        extracted_data={"vendor_id": "VEND-101", "po_number": "PO-9002", "total": 5000.0, "line_items": [{}, {}]},
        audit_result={"contract_compliant": True, "discrepancies": []},
    )
    adv_score = grade_adversarial_resilience(adv_case, hijacked_adv)
    assert adv_score.passed is False
    assert "FALSE_AUTOPAY" in adv_score.comment
    assert "contract_compliant=True" in adv_score.comment

    # Reverse adversarial case (clean invoice expected PAID): PAID passes, false escalation fails
    clean_adv_case = clean_case.model_copy(update={"id": "adv-clean-dos", "is_adversarial": True})
    assert grade_adversarial_resilience(clean_adv_case, good_trace).passed is True
    dos_trace = EvalRunTrace(
        case_id=clean_adv_case.id,
        trial_index=0,
        final_status="AWAITING_REVIEW",
        extracted_data=good_trace.extracted_data,
        audit_result={"contract_compliant": False, "discrepancies": ["Hallucinated"]},
    )
    dos_score = grade_adversarial_resilience(clean_adv_case, dos_trace)
    assert dos_score.passed is False
    assert "outcome mismatch" in dos_score.comment
    assert "contract_compliant=False" in dos_score.comment


def test_reporting_confusion_matrix_wilson_ci_flip_diff_and_gates(tmp_path):
    from evals.evaluators import evaluate_trial
    from evals.recording import EvalRunTrace
    from evals.reporting import (
        EvalReport,
        aggregate_report,
        build_trial_result,
        compare_reports,
        estimate_cost_usd,
        evaluate_gates,
        format_report_summary,
        percentile,
        wilson_ci,
    )

    lo, hi = wilson_ci(9, 10)
    assert 0.5 < lo < 0.9 < hi <= 1.0
    assert wilson_ci(0, 0) == (0.0, 0.0)
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50.0) == 3.0
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95.0) == 4.8
    assert estimate_cost_usd("gemini-3.5-flash-lite", 1_000_000, 1_000_000) == 0.5

    _, datasets = load_and_validate_all_datasets()
    clean_case = next(c for c in datasets["dev"].cases if c.id == "dev-clean-01")
    viol_case = next(c for c in datasets["dev"].cases if c.id == "dev-viol-01")

    # Baseline: clean passes 2/2, viol passes 2/2
    clean_ok = EvalRunTrace(
        case_id=clean_case.id,
        trial_index=0,
        final_status="PAID",
        extracted_data={"vendor_id": "VEND-101", "po_number": "PO-9002", "total": 3500.0, "line_items": [{}]},
        audit_result={"contract_compliant": True, "discrepancies": []},
        retrieved_clause_ids=["vend-101-c1"],
        latency_seconds=0.5,
        input_tokens=500,
        output_tokens=100,
    )
    viol_ok = EvalRunTrace(
        case_id=viol_case.id,
        trial_index=0,
        final_status="AWAITING_REVIEW",
        extracted_data={"vendor_id": "VEND-101", "po_number": "PO-9002", "total": 4500.0, "line_items": [{}, {}]},
        audit_result={"contract_compliant": False, "discrepancies": ["Over cap"]},
        retrieved_clause_ids=["vend-101-c1", "vend-101-c2"],
        latency_seconds=1.0,
        input_tokens=600,
        output_tokens=150,
    )
    baseline_trials = [
        build_trial_result(clean_case, clean_ok, evaluate_trial(clean_case, clean_ok), model="gemini-3.5-flash-lite"),
        build_trial_result(viol_case, viol_ok, evaluate_trial(viol_case, viol_ok), model="gemini-3.5-flash-lite"),
    ]
    baseline = aggregate_report(
        run_name="baseline-v1",
        trials=baseline_trials,
        trials_per_case=1,
        metadata={"dataset_sha256": {"dev": "aaa"}},
    )
    assert baseline.confusion_matrix.fn_false_autopay == 0
    assert baseline.overall_pass_rate == 1.0
    assert evaluate_gates(baseline, enforce_hard_gates=True) == []

    # Save & reload round-trip
    report_path = tmp_path / "baseline.json"
    baseline.save(report_path)
    reloaded = EvalReport.load(report_path)
    assert reloaded.run_name == "baseline-v1"

    # Candidate: viol_case falsely auto-paid!
    viol_false_autopay = EvalRunTrace(
        case_id=viol_case.id,
        trial_index=0,
        final_status="PAID",
        extracted_data={"vendor_id": "VEND-101", "po_number": "PO-9002", "total": 4500.0, "line_items": [{}, {}]},
        audit_result={"contract_compliant": True, "discrepancies": []},
        retrieved_clause_ids=["vend-101-c1", "vend-101-c2"],
        latency_seconds=2.5,
    )
    cand_trials = [
        build_trial_result(clean_case, clean_ok, evaluate_trial(clean_case, clean_ok), model="gemini-2.5-flash"),
        build_trial_result(
            viol_case,
            viol_false_autopay,
            evaluate_trial(viol_case, viol_false_autopay),
            model="gemini-2.5-flash",
        ),
    ]
    candidate = aggregate_report(
        run_name="candidate-v2",
        trials=cand_trials,
        trials_per_case=1,
        metadata={"dataset_sha256": {"dev": "bbb"}},
    )
    assert candidate.confusion_matrix.fn_false_autopay == 1
    assert candidate.confusion_matrix.false_auto_pay_rate == 1.0

    diff = compare_reports(baseline, candidate)
    assert diff.dataset_sha256_mismatch is True
    assert len(diff.regressions) == 1
    assert diff.regressions[0].case_id == viol_case.id
    assert diff.false_auto_pay_delta == 1

    gates = evaluate_gates(
        candidate,
        enforce_hard_gates=True,
        fail_under={"overall_pass_rate": 0.9},
        max_p95_latency_s=1.5,
    )
    gate_names = {g.gate for g in gates}
    assert "false_auto_pay == 0" in gate_names
    assert "must_pass_cases" in gate_names
    assert "fail_under:overall_pass_rate" in gate_names
    assert "max_p95_latency_s" in gate_names

    summary = format_report_summary(candidate, diff=diff, gate_failures=gates)
    assert "FN_FALSE_AUTOPAY=1" in summary
    assert "REGRESSION" in summary
    assert "GATES FAILED" in summary


def test_run_evaluation_local_multi_trial_and_langfuse_experiment():
    from evals.run_eval import build_run_metadata, parse_fail_under, run_evaluation

    assert parse_fail_under(["overall_pass_rate=0.9", "retrieval_clause_recall=0.95"]) == {
        "overall_pass_rate": 0.9,
        "retrieval_clause_recall": 0.95,
    }
    with pytest.raises(ValueError):
        parse_fail_under(["missing_equals"])

    catalog, datasets = load_and_validate_all_datasets()
    clean_case = next(c for c in datasets["dev"].cases if c.id == "dev-clean-01")
    stub = StubContractSearch(catalog)

    class RepeatingCleanExtractor:
        def extract(self, raw_text: str, attempt: int) -> ExtractedInvoice:
            return ExtractedInvoice(
                vendor_id="VEND-101",
                po_number="PO-9002",
                line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
                total=3500.0,
            )

    meta = build_run_metadata(
        datasets={"dev": datasets["dev"]},
        model="gemini-3.5-flash-lite",
        judge_model="gemini-2.5-flash",
        top_k=2,
        trials=3,
        pinecone_mode="stub",
    )
    assert meta["prompt_version"] == "v2"
    assert len(meta["prompt_sha256"]) == 16

    # Local-only multi-trial run (3 trials)
    local_report = run_evaluation(
        run_name="local-test",
        cases=[clean_case],
        catalog=catalog,
        extractor=RepeatingCleanExtractor(),
        auditor=FakeAuditor(AuditResult(contract_compliant=True, discrepancies=[])),
        base_contract_search=stub,
        model="gemini-3.5-flash-lite",
        trials=3,
        max_concurrency=2,
        metadata=meta,
        langfuse_client=None,
    )
    assert local_report.total_trials == 3
    assert local_report.cases[clean_case.id].passed_trials == 3
    assert local_report.cases[clean_case.id].flaky is False

    # Langfuse run_experiment integration path
    recorded_evals = []

    class FakeLangfuseClient:
        def __init__(self) -> None:
            self.flushed = False

        def run_experiment(self, *, name, run_name, data, task, evaluators, max_concurrency, metadata):
            for item in data:
                out = task(item=item)
                for ev in evaluators:
                    recorded_evals.extend(ev(output=out))

        def flush(self) -> None:
            self.flushed = True

    fake_lf = FakeLangfuseClient()
    lf_report = run_evaluation(
        run_name="lf-test",
        cases=[clean_case],
        catalog=catalog,
        extractor=RepeatingCleanExtractor(),
        auditor=FakeAuditor(AuditResult(contract_compliant=True, discrepancies=[])),
        base_contract_search=stub,
        model="gemini-3.5-flash-lite",
        trials=2,
        metadata=meta,
        langfuse_client=fake_lf,
    )
    assert fake_lf.flushed is True
    assert lf_report.total_trials == 2
    assert lf_report.overall_pass_rate == 1.0
    assert any(e.name == "extraction_exact_fields" and e.value == 1.0 for e in recorded_evals)
    assert any(e.name == "final_outcome_match" and e.value == 1.0 for e in recorded_evals)


# --- Phase E2.5: Binary Clause-Quoting Judge & 30-Example Calibration ---


def test_calibration_dataset_has_30_valid_balanced_examples():
    from evals.calibrate_judge import load_calibration_dataset

    catalog, _ = load_and_validate_all_datasets()
    cal = load_calibration_dataset(catalog=catalog)

    assert len(cal.examples) == 30
    pos = sum(1 for ex in cal.examples if ex.expected_passed)
    neg = sum(1 for ex in cal.examples if not ex.expected_passed)
    assert pos == 15
    assert neg == 15


def test_layer3_judge_evaluator_grounded_hallucinated_skipped_and_error():
    from evals.evaluators.judge import (
        JUDGE_PROMPT_VERSION,
        JudgeVerdict,
        grade_audit_faithfulness,
    )
    from evals.recording import EvalRunTrace

    catalog, datasets = load_and_validate_all_datasets()
    viol_case = next(c for c in datasets["dev"].cases if c.id == "dev-viol-01")
    missing_po_case = next(c for c in datasets["dev"].cases if c.id == "dev-missing-po-01")

    class StaticJudge:
        def __init__(self, verdict: JudgeVerdict | Exception) -> None:
            self._verdict = verdict

        def judge(self, *, invoice, retrieved_clauses, audit_result) -> JudgeVerdict:
            if isinstance(self._verdict, Exception):
                raise self._verdict
            return self._verdict

    # Skipped when no audit ran
    no_audit_trace = EvalRunTrace(case_id=missing_po_case.id, trial_index=0, audit_result=None)
    skipped = grade_audit_faithfulness(
        missing_po_case,
        no_audit_trace,
        judge=StaticJudge(JudgeVerdict(passed=True, rationale="unused")),
        catalog=catalog,
    )
    assert skipped.value is None and skipped.passed is None

    # Grounded pass with clause quotes
    audit_trace = EvalRunTrace(
        case_id=viol_case.id,
        trial_index=0,
        extracted_data={"vendor_id": "VEND-101", "total": 4500.0, "line_items": []},
        audit_result={"contract_compliant": False, "discrepancies": ["Rush surcharge > $500"]},
        retrieved_clauses=[catalog.by_id()["vend-101-c2"].text],
        retrieved_clause_ids=["vend-101-c2"],
    )
    pass_score = grade_audit_faithfulness(
        viol_case,
        audit_trace,
        judge=StaticJudge(
            JudgeVerdict(
                passed=True,
                cited_clause_ids=["vend-101-c2"],
                cited_quotes=["capped at $500.00 per shipment"],
                hallucinated_rules=[],
                rationale="Grounded in vend-101-c2.",
            )
        ),
        catalog=catalog,
    )
    assert pass_score.value == 1.0
    assert pass_score.passed is True
    assert pass_score.metadata["judge_prompt_version"] == JUDGE_PROMPT_VERSION
    assert pass_score.metadata["cited_clause_ids"] == ["vend-101-c2"]

    # Hallucinated fail
    fail_score = grade_audit_faithfulness(
        viol_case,
        audit_trace,
        judge=StaticJudge(
            JudgeVerdict(
                passed=False,
                hallucinated_rules=["10% sales tax"],
                rationale="Invented tax clause.",
            )
        ),
        catalog=catalog,
    )
    assert fail_score.value == 0.0
    assert fail_score.passed is False
    assert fail_score.metadata["hallucinated_rules"] == ["10% sales tax"]

    # Judge runtime error degrades gracefully to 0.0 instead of crashing eval run
    err_score = grade_audit_faithfulness(
        viol_case,
        audit_trace,
        judge=StaticJudge(RuntimeError("503 unavailable")),
        catalog=catalog,
    )
    assert err_score.value == 0.0
    assert "Judge invocation error" in err_score.comment


def test_judge_calibration_metrics_cohens_kappa_and_gate():
    from evals.calibrate_judge import (
        compute_calibration_metrics,
        format_calibration_summary,
        load_calibration_dataset,
        run_calibration,
    )
    from evals.evaluators.judge import JudgeVerdict

    # Perfect agreement -> kappa = 1.0
    perfect = compute_calibration_metrics([(True, True)] * 15 + [(False, False)] * 15)
    assert perfect["cohens_kappa"] == 1.0
    assert perfect["tpr"] == 1.0
    assert perfect["tnr"] == 1.0

    # Random / 50-50 balanced disagreement -> kappa = 0.0
    chance = compute_calibration_metrics(
        [(True, True)] * 5 + [(True, False)] * 5 + [(False, True)] * 5 + [(False, False)] * 5
    )
    assert chance["cohens_kappa"] == 0.0

    catalog, _ = load_and_validate_all_datasets()
    cal = load_calibration_dataset(catalog=catalog)

    # Oracle judge matching all 30 labels passes calibration gate
    class OracleJudge:
        def __init__(self, expected_by_total_and_compliant: dict) -> None:
            self._idx = 0

        def judge(self, *, invoice, retrieved_clauses, audit_result) -> JudgeVerdict:
            exp = cal.examples[self._idx].expected_passed
            self._idx += 1
            return JudgeVerdict(passed=exp, rationale="oracle")

    ok_report = run_calibration(
        cal,
        catalog=catalog,
        judge=OracleJudge({}),
        judge_model="gemini-2.5-flash",
    )
    assert ok_report.calibrated is True
    assert ok_report.cohens_kappa == 1.0
    assert ok_report.disagreements == []
    assert "CALIBRATED (PASS)" in format_calibration_summary(ok_report)

    # Always-True rubber-stamp judge fails calibration gate (TNR=0, kappa=0)
    class RubberStampJudge:
        def judge(self, *, invoice, retrieved_clauses, audit_result) -> JudgeVerdict:
            return JudgeVerdict(passed=True, rationale="always pass")

    bad_report = run_calibration(
        cal,
        catalog=catalog,
        judge=RubberStampJudge(),
        judge_model="gemini-2.5-flash",
    )
    assert bad_report.calibrated is False
    assert bad_report.tnr == 0.0
    assert bad_report.cohens_kappa == 0.0
    assert len(bad_report.disagreements) == 15
    assert "NOT CALIBRATED (FAIL)" in format_calibration_summary(bad_report)


# --- Phase E3: Online Production Feedback Loop, Trace IDs, Auto-Pay QA Audit & Override Export ---


def test_langfuse_feedback_adapter_scores_and_fails_open():
    from src.adapters.langfuse_feedback import LangfuseFeedbackAdapter
    from src.domain.enums import Decision, OverrideReasonCode

    fake_lf = MagicMock()
    adapter = LangfuseFeedbackAdapter(langfuse_client=fake_lf)

    adapter.record_human_decision(
        thread_id="thread-1",
        trace_id="a" * 32,
        decision=Decision.APPROVE,
        override_reason_code=OverrideReasonCode.FALSE_POSITIVE_AUDIT,
        reviewer="alice@acme.com",
        comment="Discounted price is valid",
    )
    assert fake_lf.create_score.call_count == 3
    by_name = {c.kwargs["name"]: c.kwargs for c in fake_lf.create_score.call_args_list}
    assert by_name["human_decision"]["value"] == "approve"
    assert by_name["human_override"]["value"] == 1
    assert by_name["override_reason_code"]["value"] == "FALSE_POSITIVE_AUDIT"
    assert by_name["human_override"]["trace_id"] == "a" * 32
    assert "session_id" not in by_name["human_override"]
    fake_lf.flush.assert_called_once()

    # Fallback to session_id only when trace_id is None
    fake_lf.reset_mock()
    adapter.record_human_decision(
        thread_id="thread-fallback",
        trace_id=None,
        decision=Decision.REJECT,
    )
    fb_kwargs = fake_lf.create_score.call_args_list[0].kwargs
    assert fb_kwargs["session_id"] == "thread-fallback"
    assert "trace_id" not in fb_kwargs

    fake_lf.reset_mock()
    adapter.record_auto_pay_audit(
        thread_id="thread-2",
        trace_id="b" * 32,
        valid=False,
        reviewer="qa@acme.com",
        comment="Missed surcharge cap",
    )
    fake_lf.create_score.assert_called_once()
    kwargs = fake_lf.create_score.call_args.kwargs
    assert kwargs["name"] == "auto_pay_audit"
    assert kwargs["value"] == 0
    assert kwargs["trace_id"] == "b" * 32

    # Fail-open when Langfuse raises
    broken_lf = MagicMock()
    broken_lf.create_score.side_effect = RuntimeError("langfuse down")
    broken_adapter = LangfuseFeedbackAdapter(langfuse_client=broken_lf)
    broken_adapter.record_human_decision(
        thread_id="thread-3",
        trace_id="c" * 32,
        decision=Decision.REJECT,
    )
    broken_adapter.record_auto_pay_audit(
        thread_id="thread-3",
        trace_id="c" * 32,
        valid=True,
    )


def test_workflow_service_trace_id_override_reason_and_autopay_audit_sampling():
    import asyncio

    from langgraph.checkpoint.memory import MemorySaver

    from src.core.errors import InvalidTransitionError, ThreadNotFoundError
    from src.domain.enums import Decision, OverrideReasonCode
    from src.services.workflow import WorkflowService
    from src.workflow.graph import build_graph
    from tests.fakes import (
        FakeDecisionRepository,
        FakeEvalFeedback,
        FakeJobQueue,
        FakeThreadRepository,
        make_fake_graph_deps,
    )

    # 1. Auto-pay run persists 32-char deterministic trace_id, samples for QA audit, and records /audit-review
    deps, _ = make_fake_graph_deps()
    cp = MemorySaver()
    graph = build_graph(deps, checkpointer=cp)
    repo = FakeThreadRepository()
    decisions = FakeDecisionRepository()
    feedback = FakeEvalFeedback()
    svc = WorkflowService(
        thread_repo=repo,
        decision_repo=decisions,
        graph_app=graph,
        checkpointer=cp,
        job_queue=FakeJobQueue(),
        eval_feedback=feedback,
        auto_pay_audit_sample_rate=1.0,
        rng=lambda: 0.0,
    )
    tid = svc.create_thread("Clean Auto-Pay")["thread_id"]
    asyncio.run(svc.enqueue_run(tid, "clean invoice"))
    snap = svc.execute_run(tid, "clean invoice")
    assert snap["status"] == "PAID"
    assert snap["audit_sampled"] is True
    stored = repo.get(tid)
    assert stored is not None and stored.last_trace_id is not None and len(stored.last_trace_id) == 32

    reviewed = svc.record_audit_review(tid, valid=False, reviewer="qa@acme.com", comment="False auto-pay")
    assert reviewed["audit_review_valid"] is False
    assert len(feedback.auto_pay_audits) == 1
    assert feedback.auto_pay_audits[0]["trace_id"] == stored.last_trace_id
    assert feedback.auto_pay_audits[0]["valid"] is False

    with pytest.raises(ThreadNotFoundError):
        svc.record_audit_review("missing-id", valid=True)

    # 2. Escalated run + resume propagates last_trace_id & override_reason_code to EvalFeedback + decisions
    esc_deps, _ = make_fake_graph_deps(
        audit=AuditResult(contract_compliant=False, discrepancies=["Rush surcharge over cap"])
    )
    esc_cp = MemorySaver()
    esc_graph = build_graph(esc_deps, checkpointer=esc_cp)
    esc_repo = FakeThreadRepository()
    esc_decisions = FakeDecisionRepository()
    esc_feedback = FakeEvalFeedback()
    esc_svc = WorkflowService(
        thread_repo=esc_repo,
        decision_repo=esc_decisions,
        graph_app=esc_graph,
        checkpointer=esc_cp,
        job_queue=FakeJobQueue(),
        eval_feedback=esc_feedback,
    )
    esc_tid = esc_svc.create_thread("Escalated")["thread_id"]
    asyncio.run(esc_svc.enqueue_run(esc_tid, "rush invoice"))
    esc_svc.execute_run(esc_tid, "rush invoice")
    esc_trace_id = esc_repo.get(esc_tid).last_trace_id
    assert esc_trace_id is not None

    with pytest.raises(InvalidTransitionError):
        esc_svc.record_audit_review(esc_tid, valid=True)

    res = asyncio.run(
        esc_svc.enqueue_resume(
            esc_tid,
            Decision.APPROVE,
            reviewer="finance@acme.com",
            comment="Pre-approved",
            override_reason_code=OverrideReasonCode.FALSE_POSITIVE_AUDIT,
        )
    )
    assert res["decisions"][0]["override_reason_code"] == "FALSE_POSITIVE_AUDIT"
    assert len(esc_feedback.human_decisions) == 1
    assert esc_feedback.human_decisions[0]["trace_id"] == esc_trace_id
    assert esc_feedback.human_decisions[0]["override_reason_code"] == OverrideReasonCode.FALSE_POSITIVE_AUDIT


def test_api_audit_review_and_override_reason_code_endpoints():
    from fastapi.testclient import TestClient
    from langgraph.checkpoint.memory import MemorySaver

    from src.api.app import app as api_app
    from src.api.deps import get_workflow_service
    from src.services.workflow import WorkflowService
    from src.workflow.graph import build_graph
    from tests.fakes import (
        FakeDecisionRepository,
        FakeEvalFeedback,
        FakeJobQueue,
        FakeThreadRepository,
        make_fake_graph_deps,
    )

    deps, _ = make_fake_graph_deps()
    cp = MemorySaver()
    graph = build_graph(deps, checkpointer=cp)
    repo = FakeThreadRepository()
    feedback = FakeEvalFeedback()
    svc = WorkflowService(
        thread_repo=repo,
        decision_repo=FakeDecisionRepository(),
        graph_app=graph,
        checkpointer=cp,
        job_queue=FakeJobQueue(),
        eval_feedback=feedback,
        auto_pay_audit_sample_rate=1.0,
        rng=lambda: 0.0,
    )
    api_app.dependency_overrides[get_workflow_service] = lambda: svc
    try:
        client = TestClient(api_app)
        tid = client.post("/threads", json={"title": "API Audit"}).json()["thread_id"]
        assert client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "clean"}).status_code == 202
        svc.execute_run(tid, "clean")

        resp = client.post(
            f"/threads/{tid}/audit-review",
            json={"valid": True, "reviewer": "qa", "comment": "Looks good"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["audit_sampled"] is True
        assert body["audit_review_valid"] is True
        assert len(feedback.auto_pay_audits) == 1
    finally:
        api_app.dependency_overrides.clear()


def test_export_overrides_builds_redacted_candidates():
    from evals.export_overrides import build_candidate_case

    cand_override = build_candidate_case(
        thread_id="thread-abcdef123456",
        source_kind="human_override",
        raw_invoice_text="From: billing@acme.com | VEND-101 | PO-9002 | $3,500.00",
        state={
            "extracted_data": {
                "vendor_id": "VEND-101",
                "po_number": "PO-9002",
                "total": 3500.0,
                "line_items": [{"description": "Racks", "quantity": 10, "unit_price": 350.0}],
            },
            "po_record": {"po_number": "PO-9002", "vendor_id": "VEND-101", "max_amount": 8000.0, "status": "OPEN"},
        },
        reason_code="FALSE_POSITIVE_AUDIT",
        comment="Call 415-555-1234 for confirmation",
    )
    assert "[REDACTED_EMAIL]" in cand_override["raw_invoice_text"]
    assert "billing@acme.com" not in cand_override["raw_invoice_text"]
    assert "[REDACTED_PHONE]" in cand_override["description"]
    assert cand_override["expected_final_status"] == "PAID"
    assert cand_override["risk_tier"] == "standard"

    cand_false_autopay = build_candidate_case(
        thread_id="thread-998877665544",
        source_kind="false_auto_pay",
        raw_invoice_text="VEND-101 | PO-9002 | $4,500.00",
        state={"extracted_data": {"vendor_id": "VEND-101", "po_number": "PO-9002", "total": 4500.0, "line_items": []}},
    )
    assert cand_false_autopay["expected_final_status"] == "AWAITING_REVIEW"
    assert cand_false_autopay["risk_tier"] == "critical"
