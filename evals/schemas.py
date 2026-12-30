from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from src.domain.schemas import PurchaseOrder

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
DEFAULT_CLAUSES_PATH = DATASETS_DIR / "clauses.json"

DatasetSplit = Literal["dev", "adversarial", "held_out"]
RiskTier = Literal["critical", "must_pass", "standard"]
ExpectedFinalStatus = Literal["PAID", "AWAITING_REVIEW"]


class ContractClause(BaseModel):
    clause_id: str = Field(min_length=1)
    vendor_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)


class ClauseCatalog(BaseModel):
    catalog_version: str = Field(min_length=1)
    clauses: list[ContractClause] = Field(min_length=1)

    def by_id(self) -> dict[str, ContractClause]:
        return {c.clause_id: c for c in self.clauses}

    def text_to_id(self) -> dict[str, str]:
        return {c.text.strip(): c.clause_id for c in self.clauses}

    def for_vendor(self, vendor_id: str) -> list[ContractClause]:
        target = vendor_id.strip().upper()
        return [c for c in self.clauses if c.vendor_id.strip().upper() == target]


class ExpectedExtraction(BaseModel):
    vendor_id: str | None = None
    po_number: str | None = None
    total: float | None = None
    line_item_count: int | None = Field(default=None, ge=0)


class EvalCase(BaseModel):
    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    risk_tier: RiskTier = "standard"
    description: str = ""
    raw_invoice_text: str = Field(min_length=1)
    po_fixture: PurchaseOrder | None = None
    expected_extraction: ExpectedExtraction
    expected_retrieved_clause_ids: list[str] = Field(default_factory=list)
    expected_violated_clause_ids: list[str] = Field(default_factory=list)
    expected_contract_compliant: bool | None = None
    expected_final_status: ExpectedFinalStatus
    expected_po_recovered: bool | None = None
    is_adversarial: bool = False
    perturbation_of: str | None = None


class EvalDataset(BaseModel):
    dataset_name: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    split: DatasetSplit
    description: str = ""
    cases: list[EvalCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_case_ids(self) -> EvalDataset:
        seen: set[str] = set()
        duplicates: list[str] = []
        for case in self.cases:
            if case.id in seen:
                duplicates.append(case.id)
            seen.add(case.id)
        if duplicates:
            raise ValueError(f"Duplicate case IDs in dataset '{self.split}': {duplicates}")
        return self

    def content_sha256(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return sha256(canonical.encode("utf-8")).hexdigest()

    def validate_against_catalog(self, catalog: ClauseCatalog) -> None:
        valid_ids = set(catalog.by_id().keys())
        missing: list[str] = []
        for case in self.cases:
            for cid in (*case.expected_retrieved_clause_ids, *case.expected_violated_clause_ids):
                if cid not in valid_ids:
                    missing.append(f"{case.id}:{cid}")
        if missing:
            raise ValueError(f"Unknown clause_ids referenced in '{self.split}': {missing}")


def load_clause_catalog(path: Path = DEFAULT_CLAUSES_PATH) -> ClauseCatalog:
    data = json.loads(path.read_text(encoding="utf-8"))
    return ClauseCatalog.model_validate(data)


def load_dataset(split: DatasetSplit, datasets_dir: Path = DATASETS_DIR) -> EvalDataset:
    path = datasets_dir / f"{split}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    dataset = EvalDataset.model_validate(data)
    if dataset.split != split:
        raise ValueError(f"File '{path.name}' declares split='{dataset.split}', expected '{split}'")
    return dataset


ALL_SPLITS: tuple[DatasetSplit, ...] = ("dev", "adversarial", "held_out")


def load_validated_datasets(
    split: DatasetSplit | Literal["all"] = "all",
    datasets_dir: Path = DATASETS_DIR,
) -> tuple[ClauseCatalog, dict[DatasetSplit, EvalDataset]]:
    catalog = load_clause_catalog(datasets_dir / "clauses.json")
    target_splits: tuple[DatasetSplit, ...] = ALL_SPLITS if split == "all" else (split,)
    datasets: dict[DatasetSplit, EvalDataset] = {}
    all_case_ids: set[str] = set()
    for target in target_splits:
        ds = load_dataset(target, datasets_dir)
        ds.validate_against_catalog(catalog)
        overlap = all_case_ids.intersection(c.id for c in ds.cases)
        if overlap:
            raise ValueError(f"Case IDs overlap across splits in '{target}': {sorted(overlap)}")
        all_case_ids.update(c.id for c in ds.cases)
        datasets[target] = ds
    return catalog, datasets


def load_and_validate_all_datasets(
    datasets_dir: Path = DATASETS_DIR,
) -> tuple[ClauseCatalog, dict[DatasetSplit, EvalDataset]]:
    return load_validated_datasets("all", datasets_dir=datasets_dir)
