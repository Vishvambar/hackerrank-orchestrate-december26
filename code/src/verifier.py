"""Deterministic verification of candidate case outputs against dossier and rules."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.schemas import (
    AllocationItem,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    ExtractedCaseRules,
)


def verify_case_output(
    dossier: dict[str, Any],
    rules: ExtractedCaseRules,
    allocations: list[AllocationItem],
    unallocated_budget_usd: int,
    decision_metrics: list[DecisionMetricItem],
    creative_recommendations: list[CreativeRecommendationItem],
    comparisons: list[ComparisonItem],
    evidence_refs: list[EvidenceRefItem],
) -> tuple[bool, list[str]]:
    """Verify schema, budget conservation, eligibility, caps, and citations."""
    errors: list[str] = []
    req = dossier["request"]
    as_of = dossier["as_of"]
    budget_usd = int(round(float(req["budget_usd"])))

    # 1. Budget conservation
    alloc_sum = sum(a.allocation_usd for a in allocations)
    if unallocated_budget_usd < 0:
        errors.append(f"Negative unallocated_budget_usd: {unallocated_budget_usd}")
    if alloc_sum + unallocated_budget_usd != budget_usd:
        errors.append(
            f"Budget mismatch: alloc_sum({alloc_sum}) + unallocated({unallocated_budget_usd}) != budget({budget_usd})"
        )

    # 2. Scope, ad, limit, and guardrail checks
    eligible_scope_map = {s["scope_id"]: s for s in dossier["eligible_scopes"]}
    ineligible_scope_ids = {s["scope_id"] for s in dossier["ineligible_scopes"]}
    all_case_scope_ids = set(eligible_scope_map) | ineligible_scope_ids
    campaign_ad_ids = {a["ad_id"] for a in dossier["ads"] if a.get("ad_source") == "campaign"}
    all_ad_ids = {a["ad_id"] for a in dossier["ads"]}
    ad_limit_map = {(l["ad_id"], l["scope_id"]): l for l in dossier["ad_limits"]}
    dm_map = {(d.ad_variant_id, d.scope.scope_id): d for d in decision_metrics}

    scope_spend: dict[str, int] = defaultdict(int)
    ad_spend: dict[str, int] = defaultdict(int)

    for a in allocations:
        sid = a.scope.scope_id
        aid = a.ad_variant_id
        if a.allocation_usd <= 0:
            errors.append(f"Non-positive allocation for ({aid}, {sid}): {a.allocation_usd}")
        if aid not in campaign_ad_ids:
            errors.append(f"Allocated ad {aid} is not a campaign ad in {dossier['campaign_id']}")
        if sid in ineligible_scope_ids:
            errors.append(f"Allocated to ineligible scope {sid}")
        elif sid not in eligible_scope_map:
            errors.append(f"Allocated to unknown scope {sid}")
        if rules.approved_ad_ids is not None and aid not in rules.approved_ad_ids:
            errors.append(f"Allocated ad {aid} is not in approved_ad_ids={rules.approved_ad_ids}")

        dm = dm_map.get((aid, sid))
        if dm is None:
            errors.append(f"Allocated ({aid}, {sid}) missing from decision_metrics_json")
        else:
            if dm.secondary.meets_limit is not True:
                errors.append(f"Allocated ({aid}, {sid}) with meets_limit={dm.secondary.meets_limit}")
            if dm.primary.status != "confirmed":
                errors.append(f"Allocated ({aid}, {sid}) with primary.status={dm.primary.status}")

        lim = ad_limit_map.get((aid, sid))
        if lim is not None:
            if lim.get("remaining_capacity") is not None and int(lim["remaining_capacity"]) == 0:
                errors.append(f"Allocated locked-out ad ({aid}, {sid}) with remaining_capacity=0")
            if lim.get("max_spend_usd") is not None and a.allocation_usd > float(lim["max_spend_usd"]):
                errors.append(
                    f"Allocation {a.allocation_usd} exceeds ad_limit {lim['max_spend_usd']} for ({aid}, {sid})"
                )

        scope_spend[sid] += a.allocation_usd
        ad_spend[aid] += a.allocation_usd

    for sid, spent in scope_spend.items():
        sc = eligible_scope_map.get(sid)
        if sc and sc.get("max_spend_usd") is not None and spent > float(sc["max_spend_usd"]):
            errors.append(f"Scope {sid} spend {spent} exceeds cap {sc['max_spend_usd']}")

    for cap in rules.shared_caps:
        eff_on = cap.get("effective_on")
        if eff_on and eff_on > as_of:
            continue
        cap_ads = set(cap.get("ad_ids", []))
        cap_spent = sum(ad_spend[aid] for aid in cap_ads)
        if cap_spent > float(cap["max_spend_usd"]):
            errors.append(f"Shared cap {cap['max_spend_usd']} exceeded by {sorted(cap_ads)}: {cap_spent}")

    # 3. decision_metrics_json integrity
    for dm in decision_metrics:
        if dm.scope.scope_id in ineligible_scope_ids:
            errors.append(f"Ineligible scope {dm.scope.scope_id} included in decision_metrics_json")
        if dm.secondary.status in ("pending", "unavailable"):
            if dm.secondary.value is not None or dm.secondary.meets_limit is not None:
                errors.append(
                    f"Pending/unavailable secondary metric for ({dm.ad_variant_id}, {dm.scope.scope_id}) must have null value and meets_limit"
                )

    # 4. Citations and entity IDs
    valid_sids = dossier["valid_source_ids"]
    valid_comp_ids = {ab["comparison_id"] for ab in dossier["ab_tests"]}

    if not evidence_refs:
        errors.append("evidence_refs_json must not be empty")
    for ref in evidence_refs:
        if ref.source_id not in valid_sids:
            errors.append(f"Invalid evidence source_id: {ref.source_id!r}")

    for cr in creative_recommendations:
        if cr.ad_variant_id is not None and cr.ad_variant_id not in all_ad_ids:
            errors.append(f"Invalid creative_recommendation ad_variant_id: {cr.ad_variant_id!r}")
        if cr.source_id is not None and cr.source_id not in valid_sids:
            errors.append(f"Invalid creative_recommendation source_id: {cr.source_id!r}")

    for comp in comparisons:
        if comp.status == "proposed" and comp.comparison_id is not None:
            errors.append(f"Proposed comparison must have comparison_id=null, got {comp.comparison_id!r}")
        if comp.status == "analyzed":
            if not comp.comparison_id or comp.comparison_id not in valid_comp_ids:
                errors.append(f"Invalid analyzed comparison_id: {comp.comparison_id!r}")

    # Sanity check: ensure no unknown scope_ids in decision_metrics
    for dm in decision_metrics:
        if dm.scope.scope_id not in all_case_scope_ids:
            errors.append(f"Unknown scope_id in decision_metrics_json: {dm.scope.scope_id!r}")

    return (len(errors) == 0), errors

