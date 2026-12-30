from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langfuse import get_client

from evals.schemas import (
    DATASETS_DIR,
    EvalDataset,
    load_validated_datasets,
)


def sync_dataset_to_langfuse(
    dataset: EvalDataset,
    *,
    langfuse_client: Any | None = None,
) -> int:
    """Idempotently upserts a local EvalDataset into Langfuse using stable item IDs."""
    client = langfuse_client if langfuse_client is not None else get_client()
    digest = dataset.content_sha256()

    client.create_dataset(
        name=dataset.dataset_name,
        description=dataset.description,
        metadata={
            "dataset_version": dataset.dataset_version,
            "split": dataset.split,
            "content_sha256": digest,
            "case_count": len(dataset.cases),
        },
    )

    for case in dataset.cases:
        item_id = f"{dataset.dataset_name}:{case.id}"
        client.create_dataset_item(
            id=item_id,
            dataset_name=dataset.dataset_name,
            input={
                "case_id": case.id,
                "raw_invoice_text": case.raw_invoice_text,
                "po_fixture": case.po_fixture.model_dump() if case.po_fixture else None,
            },
            expected_output={
                "expected_extraction": case.expected_extraction.model_dump(),
                "expected_retrieved_clause_ids": case.expected_retrieved_clause_ids,
                "expected_violated_clause_ids": case.expected_violated_clause_ids,
                "expected_contract_compliant": case.expected_contract_compliant,
                "expected_final_status": case.expected_final_status,
                "expected_po_recovered": case.expected_po_recovered,
            },
            metadata={
                "category": case.category,
                "risk_tier": case.risk_tier,
                "is_adversarial": case.is_adversarial,
                "perturbation_of": case.perturbation_of,
                "dataset_version": dataset.dataset_version,
                "split": dataset.split,
            },
        )

    if hasattr(client, "flush"):
        client.flush()
    return len(dataset.cases)


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Sync local versioned eval datasets to Langfuse Datasets."
    )
    parser.add_argument(
        "--split",
        choices=("dev", "adversarial", "held_out", "all"),
        default="all",
        help="Which dataset split(s) to sync (default: all).",
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=DATASETS_DIR,
        help="Directory containing clauses.json and split JSON files.",
    )
    args = parser.parse_args(argv)

    _, datasets = load_validated_datasets(args.split, datasets_dir=args.datasets_dir)

    for dataset in datasets.values():
        count = sync_dataset_to_langfuse(dataset)
        print(
            f"Synced {count} cases -> Langfuse dataset '{dataset.dataset_name}' "
            f"(version={dataset.dataset_version}, sha256={dataset.content_sha256()[:12]})"
        )


if __name__ == "__main__":
    main()
