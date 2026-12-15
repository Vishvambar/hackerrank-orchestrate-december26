"""Deterministic metric evaluation, cap-aware budget allocation, and A/B feasibility tools."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from src.schemas import (
    AllocationItem,
    DecisionMetricItem,
    ExtractedCaseRules,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
)


def _to_num(val: Any) -> float | int | None:
    if val is None or val == "":
        return None
    f = float(val)
    return int(f) if f.is_integer() else f


def _check_limit(value: float, operator: str, limit: float | int) -> bool:
    if operator == "<=":
        return value <= float(limit)
    if operator == ">=":
        return value >= float(limit)
    raise ValueError(f"Unsupported secondary operator: {operator!r}")


def _find_cohort_audit(
    rules: ExtractedCaseRules, ad_id: str, scope_id: str
) -> dict[str, Any] | None:
    for audit in rules.cohort_audits:
        if audit.get("ad_id") == ad_id and audit.get("scope_id") in (None, scope_id):
            return audit
    return None


def evaluate_candidates(
    dossier: dict[str, Any],
    rules: ExtractedCaseRules | None = None,
) -> tuple[list[DecisionMetricItem], dict[tuple[str, str], dict[str, Any]]]:
    """Evaluate every (ad_id, scope_id) pair across eligible scopes at the as_of cutoff."""
    rules = rules or ExtractedCaseRules()
    req = dossier["request"]
    objective = req["objective"]
    success_event = req["success_event"]
    sec_metric_name = req["secondary_metric"]
    sec_op = req["secondary_operator"]
    sec_limit = _to_num(req["secondary_limit_pct"])
    if sec_limit is None:
        raise ValueError(f"Missing secondary_limit_pct for {dossier['case_id']}")

    eligible_scope_ids = {s["scope_id"] for s in dossier["eligible_scopes"]}
    campaign_ad_ids = {
        a["ad_id"] for a in dossier["ads"] if a.get("ad_source") == "campaign"
    }

    # Index latest outcome & secondary reports by delivery_id
    outcome_by_deliv: dict[str, dict[str, Any]] = {}
    for o in dossier["outcome_reports"]:
        if o["stage"] == "outcome" and o["event"] == success_event:
            outcome_by_deliv[o["delivery_id"]] = o

    sec_by_deliv: dict[str, dict[str, Any]] = {}
    for s in dossier["secondary_reports"]:
        if s["metric"] == sec_metric_name:
            sec_by_deliv[s["delivery_id"]] = s

    # Group eligible deliveries by (ad_id, scope_id)
    grouped_delivs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in dossier["deliveries"]:
        if d["scope_id"] in eligible_scope_ids and d["ad_id"] in campaign_ad_ids:
            grouped_delivs[(d["ad_id"], d["scope_id"])].append(d)

    items: list[DecisionMetricItem] = []
    meta: dict[tuple[str, str], dict[str, Any]] = {}

    for (ad_id, scope_id), delivs in sorted(grouped_delivs.items()):
        total_spend = round(sum(float(d["spend_usd"]) for d in delivs), 2)
        spend_out: float | int = int(total_spend) if total_spend.is_integer() else total_spend

        # Aggregate qualifying outcomes
        out_rows = [outcome_by_deliv.get(d["delivery_id"]) for d in delivs]
        if any(r is None for r in out_rows):
            out_status = "unavailable"
            qo: int | None = None
        elif any(r["status"] != "confirmed" for r in out_rows if r is not None):
            statuses = [r["status"] for r in out_rows if r is not None]
            out_status = "pending" if "pending" in statuses else "unavailable"
            qo = None
        else:
            qo = sum(int(r["count"]) for r in out_rows if r is not None)
            out_status = "confirmed"

        # Primary metric
        if out_status != "confirmed" or qo is None:
            primary = PrimaryMetric(
                name=objective,
                value=None,
                unit="count" if objective == "max_confirmed_outcomes" else "USD",
                status=out_status,  # type: ignore[arg-type]
            )
        elif objective == "cost_per_outcome":
            if qo == 0:
                primary = PrimaryMetric(
                    name="cost_per_outcome", value=None, unit="USD", status="unavailable"
                )
            else:
                primary = PrimaryMetric(
                    name="cost_per_outcome",
                    value=round(total_spend / qo, 2),
                    unit="USD",
                    status="confirmed",
                )
        elif objective == "max_confirmed_outcomes":
            primary = PrimaryMetric(
                name="max_confirmed_outcomes",
                value=int(qo),
                unit="count",
                status="confirmed",
            )
        elif objective == "net_value":
            unit_val = rules.per_ad_outcome_value_usd.get(ad_id)
            if unit_val is None:
                unit_val = rules.override_outcome_value_usd
            if unit_val is None and req.get("outcome_value_usd"):
                unit_val = float(req["outcome_value_usd"])
            if unit_val is None:
                primary = PrimaryMetric(
                    name="net_value", value=None, unit="USD", status="unavailable"
                )
            else:
                inc_unit = rules.override_incentive_cost_usd
                if inc_unit is None:
                    inc_unit = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0
                incentive_total = qo * inc_unit
                nv = round(qo * float(unit_val) - total_spend - incentive_total, 2)
                primary = PrimaryMetric(
                    name="net_value", value=nv, unit="USD", status="confirmed"
                )
        else:
            raise ValueError(f"Unsupported objective: {objective!r}")

        # Secondary metric
        sec_rows = [sec_by_deliv.get(d["delivery_id"]) for d in delivs]
        if any(r is None for r in sec_rows):
            sec_status = "unavailable"
            sec_val: float | None = None
            meets: bool | None = None
        elif any(r["status"] != "confirmed" for r in sec_rows if r is not None):
            statuses = [r["status"] for r in sec_rows if r is not None]
            sec_status = "pending" if "pending" in statuses else "unavailable"
            sec_val = None
            meets = None
        else:
            num = sum(int(r["numerator"]) for r in sec_rows if r is not None)
            den = sum(int(r["denominator"]) for r in sec_rows if r is not None)
            if den == 0:
                sec_status = "unavailable"
                sec_val = None
                meets = None
            else:
                sec_status = "confirmed"
                sec_val = round(100.0 * num / den, 2)
                meets = _check_limit(sec_val, sec_op, sec_limit)

        # Partially adjudicated cohort audit worst-case check
        audit = _find_cohort_audit(rules, ad_id, scope_id)
        audit_bounds: dict[str, Any] | None = None
        if audit is not None and int(audit.get("total_cohort", 0)) > 0:
            total_c = int(audit["total_cohort"])
            unres = int(audit.get("unresolved", 0))
            obs_fail = int(audit.get("observed_failures", 0))
            if sec_op == "<=":
                best_pct = round(100.0 * obs_fail / total_c, 2)
                worst_pct = round(100.0 * (obs_fail + unres) / total_c, 2)
                if worst_pct > float(sec_limit):
                    meets = False
                elif best_pct <= float(sec_limit) and worst_pct <= float(sec_limit):
                    meets = True
            else:
                worst_pct = round(100.0 * obs_fail / total_c, 2)
                best_pct = round(100.0 * (obs_fail + unres) / total_c, 2)
                if worst_pct < float(sec_limit):
                    meets = False
                elif worst_pct >= float(sec_limit):
                    meets = True
            audit_bounds = {
                "best_case_pct": best_pct,
                "worst_case_pct": worst_pct,
                "unresolved": unres,
            }

        secondary = SecondaryMetric(
            name=sec_metric_name,
            value=sec_val,
            unit="percent",
            status=sec_status,  # type: ignore[arg-type]
            operator=sec_op,  # type: ignore[arg-type]
            limit=sec_limit,
            meets_limit=meets,
        )

        item = DecisionMetricItem(
            ad_variant_id=ad_id,
            scope=ScopeRef(scope_id=scope_id),
            spend_usd=spend_out,
            qualifying_outcomes=qo,
            primary=primary,
            secondary=secondary,
        )
        items.append(item)
        meta[(ad_id, scope_id)] = {
            "total_spend": total_spend,
            "qualifying_outcomes": qo,
            "audit_bounds": audit_bounds,
        }

    return items, meta


def allocate_budget(
    decision_metrics: list[DecisionMetricItem],
    candidate_meta: dict[tuple[str, str], dict[str, Any]],
    dossier: dict[str, Any],
    rules: ExtractedCaseRules | None = None,
) -> tuple[list[AllocationItem], int]:
    """Deterministically allocate integer USD budget respecting all eligibility and cap rules."""
    rules = rules or ExtractedCaseRules()
    req = dossier["request"]
    as_of = dossier["as_of"]
    objective = req["objective"]
    total_budget = int(round(float(req["budget_usd"])))

    scope_caps: dict[str, int] = {
        s["scope_id"]: int(round(float(s["max_spend_usd"])))
        for s in dossier["eligible_scopes"]
        if s.get("max_spend_usd") is not None
    }
    ad_limit_map: dict[tuple[str, str], dict[str, Any]] = {
        (lim["ad_id"], lim["scope_id"]): lim for lim in dossier["ad_limits"]
    }

    min_qo = rules.min_confirmed_outcomes if rules.min_confirmed_outcomes is not None else 1

    eligible_cands: list[DecisionMetricItem] = []
    for dm in decision_metrics:
        ad_id = dm.ad_variant_id
        scope_id = dm.scope.scope_id
        if dm.secondary.meets_limit is not True:
            continue
        if dm.primary.status != "confirmed" or dm.primary.value is None:
            continue
        if dm.qualifying_outcomes is None or dm.qualifying_outcomes < min_qo:
            continue
        if objective == "net_value" and float(dm.primary.value) <= 0:
            continue
        if rules.approved_ad_ids is not None and ad_id not in rules.approved_ad_ids:
            continue
        audit_bounds = candidate_meta[(ad_id, scope_id)].get("audit_bounds")
        if rules.defer_if_pending_audit and audit_bounds and audit_bounds["unresolved"] > 0:
            continue
        lim = ad_limit_map.get((ad_id, scope_id))
        if lim is not None:
            if lim.get("remaining_capacity") is not None and int(lim["remaining_capacity"]) == 0:
                continue
            if lim.get("max_spend_usd") is not None and float(lim["max_spend_usd"]) <= 0:
                continue
        if scope_caps.get(scope_id, 0) <= 0:
            continue
        eligible_cands.append(dm)

    def _rank_key(dm: DecisionMetricItem) -> tuple[Any, ...]:
        val = float(dm.primary.value or 0.0)
        qo = int(dm.qualifying_outcomes or 0)
        spend = float(dm.spend_usd or 0.0)
        if objective == "cost_per_outcome":
            return (val, -qo, dm.ad_variant_id, dm.scope.scope_id)
        if objective == "net_value":
            eff = (val / spend) if spend > 0 else 0.0
            return (-round(eff, 6), -val, dm.ad_variant_id, dm.scope.scope_id)
        # max_confirmed_outcomes
        return (-val, spend, dm.ad_variant_id, dm.scope.scope_id)

    ranked = sorted(eligible_cands, key=_rank_key)

    # Track active shared caps (effective_on <= as_of)
    active_shared_caps: list[dict[str, Any]] = []
    for cap in rules.shared_caps:
        eff_on = cap.get("effective_on")
        if eff_on and eff_on > as_of:
            continue
        active_shared_caps.append(
            {
                "ad_ids": set(cap.get("ad_ids", [])),
                "remaining": int(round(float(cap["max_spend_usd"]))),
            }
        )

    remaining_budget = total_budget
    scope_remaining = dict(scope_caps)
    allocations: list[AllocationItem] = []

    for dm in ranked:
        if remaining_budget <= 0:
            break
        ad_id = dm.ad_variant_id
        scope_id = dm.scope.scope_id

        cap_choices = [remaining_budget, scope_remaining.get(scope_id, 0)]
        lim = ad_limit_map.get((ad_id, scope_id))
        if lim is not None and lim.get("max_spend_usd") is not None:
            cap_choices.append(int(round(float(lim["max_spend_usd"]))))
        for sc in active_shared_caps:
            if ad_id in sc["ad_ids"]:
                cap_choices.append(sc["remaining"])

        alloc = max(0, min(cap_choices))
        if alloc <= 0:
            continue

        allocations.append(
            AllocationItem(
                ad_variant_id=ad_id,
                scope=ScopeRef(scope_id=scope_id),
                allocation_usd=alloc,
            )
        )
        remaining_budget -= alloc
        scope_remaining[scope_id] = scope_remaining.get(scope_id, 0) - alloc
        for sc in active_shared_caps:
            if ad_id in sc["ad_ids"]:
                sc["remaining"] -= alloc

    unallocated = total_budget - sum(a.allocation_usd for a in allocations)
    return allocations, unallocated


def summarize_ab_tests(dossier: dict[str, Any]) -> list[dict[str, Any]]:
    """Aggregate A/B arm metrics across deliveries ONLY when poolable=True."""
    req = dossier["request"]
    success_event = req["success_event"]
    sec_metric = req["secondary_metric"]

    deliv_map = {d["delivery_id"]: d for d in dossier["deliveries"] + dossier["peer_deliveries"]}
    out_map = {
        o["delivery_id"]: o
        for o in dossier["outcome_reports"]
        if o["stage"] == "outcome" and o["event"] == success_event
    }
    sec_map = {
        s["delivery_id"]: s
        for s in dossier["secondary_reports"]
        if s["metric"] == sec_metric
    }

    summaries: list[dict[str, Any]] = []
    for ab in dossier["ab_tests"]:
        comp_summary: dict[str, Any] = {"comparison_id": ab["comparison_id"], "arms": {}}
        for arm_id, arm_info in ab["arms"].items():
            dids = arm_info["delivery_ids"]
            if arm_info["poolable"]:
                spend = round(sum(float(deliv_map[did]["spend_usd"]) for did in dids if did in deliv_map), 2)
                outs = [out_map.get(did) for did in dids]
                qo = (
                    sum(int(o["count"]) for o in outs if o is not None)
                    if all(o is not None and o["status"] == "confirmed" for o in outs)
                    else None
                )
                secs = [sec_map.get(did) for did in dids]
                if all(s is not None and s["status"] == "confirmed" for s in secs):
                    num = sum(int(s["numerator"]) for s in secs if s is not None)
                    den = sum(int(s["denominator"]) for s in secs if s is not None)
                    sec_rate = round(100.0 * num / den, 2) if den > 0 else None
                else:
                    num, den, sec_rate = None, None, None

                comp_summary["arms"][arm_id] = {
                    "poolable": True,
                    "delivery_ids": dids,
                    "spend_usd": spend,
                    "qualifying_outcomes": qo,
                    "cost_per_outcome": round(spend / qo, 2) if (qo and qo > 0) else None,
                    "secondary_numerator": num,
                    "secondary_denominator": den,
                    "secondary_rate_pct": sec_rate,
                }
            else:
                per_delivery = []
                for did in dids:
                    d = deliv_map.get(did)
                    o = out_map.get(did)
                    s = sec_map.get(did)
                    per_delivery.append(
                        {
                            "delivery_id": did,
                            "spend_usd": float(d["spend_usd"]) if d else None,
                            "qualifying_outcomes": o["count"] if (o and o["status"] == "confirmed") else None,
                            "outcome_status": o["status"] if o else "unavailable",
                            "secondary_rate_pct": s["rate_pct"] if (s and s["status"] == "confirmed") else None,
                            "secondary_status": s["status"] if s else "unavailable",
                        }
                    )
                comp_summary["arms"][arm_id] = {
                    "poolable": False,
                    "confounding_reasons": arm_info["confounding_reasons"],
                    "delivery_ids": dids,
                    "unpooled_deliveries": per_delivery,
                }
        summaries.append(comp_summary)
    return summaries


def assess_proposed_test(
    unallocated_budget_usd: int,
    as_of: str,
    proposed_test_params: dict[str, Any],
) -> dict[str, Any]:
    """Compute budget and deadline feasibility for a proposed A/B test."""
    media_per_arm = float(proposed_test_params.get("media_per_arm_usd", 0.0))
    setup_fee = float(proposed_test_params.get("setup_fee_usd", 0.0))
    est_cost = round(2.0 * media_per_arm + setup_fee, 2)
    est_out: float | int = int(est_cost) if est_cost.is_integer() else est_cost
    fits_budget = float(unallocated_budget_usd) >= est_cost

    result: dict[str, Any] = {
        "estimated_cost_usd": est_out,
        "available_for_test_usd": unallocated_budget_usd,
        "fits_budget": fits_budget,
    }

    review_date_str = proposed_test_params.get("review_date")
    if review_date_str:
        delivery_days = int(proposed_test_params.get("delivery_days", 0))
        reporting_days = int(proposed_test_params.get("reporting_days", 0))
        settles_date = date.fromisoformat(as_of) + timedelta(days=delivery_days + reporting_days)
        review_date = date.fromisoformat(review_date_str)
        result["settles_on"] = settles_date.isoformat()
        result["fits_deadline"] = settles_date <= review_date

    return result

