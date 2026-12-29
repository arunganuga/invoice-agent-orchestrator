from pydantic import BaseModel, Field, field_validator

from src.domain.enums import Decision


class CreateThreadReq(BaseModel):
    title: str = Field(default="New Invoice Review", min_length=1, max_length=200)


class RunInvoiceReq(BaseModel):
    raw_invoice_text: str = Field(..., min_length=1)


class ResumeReq(BaseModel):
    decision: Decision

    @field_validator("decision", mode="before")
    @classmethod
    def normalize_decision(cls, value: str) -> str:
        if isinstance(value, str):
            return value.strip().lower()
        return value
