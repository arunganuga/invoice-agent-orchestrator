from typing import List, Optional

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str = Field(description="Description of the billed item or service")
    quantity: int = Field(description="Number of units")
    unit_price: float = Field(description="Price per unit in USD")


class ExtractedInvoice(BaseModel):
    vendor_id: str = Field(description="Vendor identifier or name , e.g VEND-101 or 'ACME CORP'")
    po_number: Optional[str] = Field(None, description="Purchase Order number if available")
    line_items: list[LineItem] = Field(description="All billed line items")
    total: float = Field(description="Total invoice amount in USD")


class PurchaseOrder(BaseModel):
    po_number: str
    vendor_id: str
    max_amount: float
    status: str


class AuditResult(BaseModel):
    contract_compliant: bool = Field(
        description="True if all line items comply with the vendor contract clauses, False otherwise"
    )
    discrepancies: List[str] = Field(
        description="List of specific contract violations or pricing discrepancies found"
    )
