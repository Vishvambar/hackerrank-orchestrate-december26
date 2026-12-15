"""Pydantic v2 output and extracted-rule schemas for the campaign budget agent."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: int


class PrimaryMetric(BaseModel):
    name: str
    value: float | int | None
    unit: str
    status: MetricStatus


class SecondaryMetric(BaseModel):
    name: str
    value: float | None
    unit: str
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float | int
    meets_limit: bool | None


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | int | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendationItem(BaseModel):
    ad_variant_id: str | None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None

    def to_output_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "element": self.element,
            "proposed_change": self.proposed_change,
        }
        if self.reference is not None:
            data["reference"] = self.reference
        if self.reason is not None:
            data["reason"] = self.reason
        if self.source_id is not None:
            data["source_id"] = self.source_id
        return data


class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | int | None = None
    available_for_test_usd: float | int | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    def to_output_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "status": self.status,
            "comparison_id": self.comparison_id,
            "arms": self.arms,
            "varied": self.varied,
            "held_fixed": self.held_fixed,
        }
        for key in (
            "finding",
            "decision_rule",
            "estimated_cost_usd",
            "available_for_test_usd",
            "fits_budget",
            "fits_deadline",
        ):
            val = getattr(self, key)
            if val is not None:
                data[key] = val
        return data


class EvidenceRefItem(BaseModel):
    source_id: str
    detail: str


class ExtractedCaseRules(BaseModel):
    """Inline overrides and constraints parsed from request question + brief."""

    per_ad_outcome_value_usd: dict[str, float] = Field(default_factory=dict)
    override_outcome_value_usd: float | None = None
    override_incentive_cost_usd: float | None = None
    shared_caps: list[dict[str, Any]] = Field(default_factory=list)
    min_confirmed_outcomes: int | None = None
    defer_if_pending_audit: bool = False
    cohort_audits: list[dict[str, Any]] = Field(default_factory=list)
    approved_ad_ids: list[str] | None = None
    proposed_test_params: dict[str, Any] | None = None


class AdOutcomeValue(BaseModel):
    ad_id: str
    outcome_value_usd: float


class SharedCapRule(BaseModel):
    ad_ids: list[str]
    max_spend_usd: float
    effective_on: str | None = None


class CohortAuditRule(BaseModel):
    ad_id: str
    scope_id: str | None = None
    total_cohort: int
    adjudicated: int
    unresolved: int
    observed_failures: int


class ProposedTestParamsRule(BaseModel):
    media_per_arm_usd: float = 0.0
    setup_fee_usd: float = 0.0
    delivery_days: int = 0
    reporting_days: int = 0
    review_date: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_nulls(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for key, default in (
                ("media_per_arm_usd", 0.0),
                ("setup_fee_usd", 0.0),
                ("delivery_days", 0),
                ("reporting_days", 0),
            ):
                if data.get(key) is None:
                    data[key] = default
        return data


class ExtractedCaseRulesLLM(BaseModel):
    """Gemini Developer API-compatible schema (no open dict/additionalProperties)."""

    per_ad_outcome_values: list[AdOutcomeValue] = Field(default_factory=list)
    override_outcome_value_usd: float | None = None
    override_incentive_cost_usd: float | None = None
    shared_caps: list[SharedCapRule] = Field(default_factory=list)
    min_confirmed_outcomes: int | None = None
    defer_if_pending_audit: bool = False
    cohort_audits: list[CohortAuditRule] = Field(default_factory=list)
    approved_ad_ids: list[str] | None = None
    proposed_test_params: ProposedTestParamsRule | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_nulls(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for key in ("per_ad_outcome_values", "shared_caps", "cohort_audits"):
                if data.get(key) is None:
                    data[key] = []
            if isinstance(data.get("cohort_audits"), list):
                data["cohort_audits"] = [
                    c for c in data["cohort_audits"]
                    if isinstance(c, dict) and c.get("ad_id")
                ]
            if data.get("defer_if_pending_audit") is None:
                data["defer_if_pending_audit"] = False
        return data

    def to_extracted_rules(self) -> ExtractedCaseRules:
        return ExtractedCaseRules(
            per_ad_outcome_value_usd={
                item.ad_id: item.outcome_value_usd for item in self.per_ad_outcome_values
            },
            override_outcome_value_usd=self.override_outcome_value_usd,
            override_incentive_cost_usd=self.override_incentive_cost_usd,
            shared_caps=[c.model_dump() for c in self.shared_caps],
            min_confirmed_outcomes=self.min_confirmed_outcomes,
            defer_if_pending_audit=self.defer_if_pending_audit,
            cohort_audits=[c.model_dump() for c in self.cohort_audits],
            approved_ad_ids=self.approved_ad_ids,
            proposed_test_params=(
                self.proposed_test_params.model_dump()
                if self.proposed_test_params is not None
                else None
            ),
        )

