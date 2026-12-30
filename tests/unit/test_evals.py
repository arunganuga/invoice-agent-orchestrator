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
