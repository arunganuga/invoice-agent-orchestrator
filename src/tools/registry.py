from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ToolRiskTier(StrEnum):
    READ_ONLY = "read_only"
    MUTATING = "mutating"


@dataclass(frozen=True)
class ToolSpec:
    """Declarative tool contract stored in ToolRegistry."""

    name: str
    version: str
    description: str
    input_schema: dict[str, Any]
    risk_tier: ToolRiskTier = ToolRiskTier.READ_ONLY
    allowed_agents: frozenset[str] = field(default_factory=frozenset)
    requires_human_approval: bool = False
    timeout_seconds: float = 10.0
    deprecated: bool = False


class ToolRegistry:
    """Versioned, role-scoped registry of tools keyed by (name, version) with a default pointer."""

    def __init__(self, specs: list[ToolSpec] | None = None) -> None:
        self._specs: dict[tuple[str, str], ToolSpec] = {}
        self._defaults: dict[str, str] = {}
        for spec in specs or []:
            self.register(spec)

    def register(self, spec: ToolSpec, *, set_default: bool = True) -> None:
        key = (spec.name, spec.version)
        if key in self._specs:
            raise ValueError(f"Tool '{spec.name}@{spec.version}' is already registered")
        if spec.timeout_seconds <= 0:
            raise ValueError(f"Tool '{spec.name}' timeout_seconds must be > 0")
        self._specs[key] = spec
        if set_default or spec.name not in self._defaults:
            self._defaults[spec.name] = spec.version

    def get(self, name: str, version: str | None = None) -> ToolSpec | None:
        resolved_version = version if version is not None else self._defaults.get(name)
        if resolved_version is None:
            return None
        return self._specs.get((name, resolved_version))

    def list_all(self, *, include_all_versions: bool = False) -> list[ToolSpec]:
        if include_all_versions:
            return [self._specs[k] for k in sorted(self._specs.keys())]
        return [
            self._specs[(name, self._defaults[name])]
            for name in sorted(self._defaults.keys())
        ]

    def list_for_agent(
        self,
        agent_role: str,
        *,
        pinned_versions: dict[str, str] | None = None,
    ) -> list[ToolSpec]:
        """Returns at most one ToolSpec per tool name (pinned version if provided, else default)."""
        pins = pinned_versions or {}
        resolved: list[ToolSpec] = []
        for name in sorted(self._defaults.keys()):
            spec = self.get(name, version=pins.get(name))
            if spec is not None and agent_role in spec.allowed_agents:
                resolved.append(spec)
        return resolved

    def is_allowed(self, tool_name: str, agent_role: str, *, version: str | None = None) -> bool:
        spec = self.get(tool_name, version=version)
        return spec is not None and agent_role in spec.allowed_agents


def build_default_tool_registry() -> ToolRegistry:
    """Default declarative registry for the invoice-agent-orchestrator platform."""
    return ToolRegistry(
        [
            ToolSpec(
                name="lookup_purchase_order",
                version="1.0.0",
                description="Fetch a Purchase Order record (po_number, vendor_id, max_amount, status) from ERP PostgreSQL.",
                input_schema={
                    "type": "object",
                    "properties": {"po_number": {"type": "string"}},
                    "required": ["po_number"],
                },
                risk_tier=ToolRiskTier.READ_ONLY,
                allowed_agents=frozenset({"audit_node", "contract_investigator", "supervisor"}),
                timeout_seconds=10.0,
            ),
            ToolSpec(
                name="search_vendor_contracts",
                version="1.0.0",
                description="Semantically search vendor contract clauses in Pinecone for compliance auditing.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "vendor_id": {"type": "string"},
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "minimum": 1, "default": 2},
                    },
                    "required": ["vendor_id", "query"],
                },
                risk_tier=ToolRiskTier.READ_ONLY,
                allowed_agents=frozenset({"audit_node", "contract_investigator", "supervisor"}),
                timeout_seconds=15.0,
            ),
            ToolSpec(
                name="get_vendor_payment_history",
                version="1.0.0",
                description="Query recent invoice threads and payment history for a vendor to detect velocity or amount anomalies.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "vendor_id": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                    },
                    "required": ["vendor_id"],
                },
                risk_tier=ToolRiskTier.READ_ONLY,
                allowed_agents=frozenset({"fraud_risk_agent", "supervisor"}),
                timeout_seconds=10.0,
            ),
            ToolSpec(
                name="check_duplicate_invoice",
                version="1.0.0",
                description="Check whether an invoice with matching vendor, PO, total, or content hash has already been processed.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "vendor_id": {"type": "string"},
                        "total": {"type": "number"},
                        "po_number": {"type": ["string", "null"]},
                        "content_sha256": {"type": ["string", "null"]},
                    },
                    "required": ["vendor_id", "total"],
                },
                risk_tier=ToolRiskTier.READ_ONLY,
                allowed_agents=frozenset({"fraud_risk_agent", "supervisor"}),
                timeout_seconds=10.0,
            ),
            ToolSpec(
                name="execute_payment",
                version="1.0.0",
                description="Acquire Redis idempotency lock and release payment. Strictly restricted to settlement_agent with deterministic or human approval token.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "idempotency_key": {"type": "string"},
                        "vendor_id": {"type": "string"},
                        "total": {"type": "number"},
                    },
                    "required": ["idempotency_key", "vendor_id", "total"],
                },
                risk_tier=ToolRiskTier.MUTATING,
                allowed_agents=frozenset({"settlement_agent"}),
                requires_human_approval=True,
                timeout_seconds=15.0,
            ),
        ]
    )
