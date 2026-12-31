from typing import Any

from pydantic import BaseModel, Field, field_validator

from src.domain.enums import Decision, OverrideReasonCode


class CreateThreadReq(BaseModel):
    title: str = Field(default="New Invoice Review", min_length=1, max_length=200)


class RunInvoiceReq(BaseModel):
    raw_invoice_text: str = Field(..., min_length=1)


class ResumeReq(BaseModel):
    decision: Decision
    reviewer: str | None = Field(default=None, max_length=120)
    comment: str | None = Field(default=None, max_length=1000)
    override_reason_code: OverrideReasonCode | None = None

    @field_validator("decision", mode="before")
    @classmethod
    def normalize_decision(cls, value: str) -> str:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("override_reason_code", mode="before")
    @classmethod
    def normalize_reason_code(cls, value: str | None) -> str | None:
        if isinstance(value, str):
            cleaned = value.strip().upper()
            return cleaned or None
        return value

    @field_validator("reviewer", "comment", mode="before")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value


class AuditReviewReq(BaseModel):
    valid: bool
    reviewer: str | None = Field(default=None, max_length=120)
    comment: str | None = Field(default=None, max_length=1000)

    @field_validator("reviewer", "comment", mode="before")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value


class ThreadSummaryResponse(BaseModel):
    thread_id: str
    title: str
    status: str
    created_at: str
    error: str | None = None
    audit_sampled: bool = False
    audit_review_valid: bool | None = None


class CreateThreadResponse(BaseModel):
    thread_id: str
    title: str
    status: str


class DeleteThreadResponse(BaseModel):
    message: str
    thread_id: str
    deleted: str


class DecisionResponse(BaseModel):
    id: int
    decision: str
    reviewer: str | None = None
    comment: str | None = None
    override_reason_code: str | None = None
    decided_at: str


class ThreadResponse(BaseModel):
    thread_id: str
    status: str
    active_nodes: list[str] = Field(default_factory=list)
    has_invoice: bool = False
    state: dict[str, Any] = Field(default_factory=dict)
    interrupt: dict[str, Any] | None = None
    error: str | None = None
    job_id: str | None = None
    audit_sampled: bool = False
    audit_review_valid: bool | None = None
    decisions: list[DecisionResponse] = Field(default_factory=list)
