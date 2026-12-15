"""Unit tests for code/src/schemas.py and code/src/math_tools.py."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = next(
    (p / "dataset" for p in (CODE_DIR, CODE_DIR.parent, Path.cwd()) if (p / "dataset").exists()),
    CODE_DIR.parent / "dataset",
)
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.db_tools import load_case_dossier
from src.math_tools import (
    allocate_budget,
    assess_proposed_test,
    evaluate_candidates,
    summarize_ab_tests,
)
from src.schemas import ExtractedCaseRules


def _load_sample_data() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    with (DATASET_DIR / "sample_marketing_requests.csv").open(newline="", encoding="utf-8") as f:
        reqs = {r["case_id"]: r for r in csv.DictReader(f)}
    with (DATASET_DIR / "sample_output.csv").open(newline="", encoding="utf-8") as f:
        outs = {r["case_id"]: r for r in csv.DictReader(f)}
    return reqs, outs


def _make_synthetic_dossier(
    *,
    objective: str = "cost_per_outcome",
    budget_usd: str = "150",
    as_of: str = "2026-06-10",
    sec_op: str = "<=",
    sec_limit: str = "10",
    outcome_value_usd: str = "",
    incentive_cost_usd: str = "",
    ad_limits: list[dict] | None = None,
    ab_tests: list[dict] | None = None,
) -> dict:
    return {
        "case_id": "case_syn",
        "campaign_id": "campaign_01",
        "as_of": as_of,
        "request": {
            "case_id": "case_syn",
            "campaign_id": "campaign_01",
            "as_of": as_of,
            "budget_usd": budget_usd,
            "objective": objective,
            "success_event": "order",
            "outcome_value_usd": outcome_value_usd,
            "incentive_cost_usd": incentive_cost_usd,
            "secondary_metric": "return_rate",
            "secondary_operator": sec_op,
            "secondary_limit_pct": sec_limit,
        },
        "eligible_scopes": [
            {"scope_id": "sc_1", "eligible": 1, "max_spend_usd": 100.0},
            {"scope_id": "sc_2", "eligible": 1, "max_spend_usd": 100.0},
        ],
        "ineligible_scopes": [],
        "peer_scopes": [],
        "ads": [
            {"ad_id": "ad_a", "ad_source": "campaign"},
            {"ad_id": "ad_b", "ad_source": "campaign"},
        ],
        "deliveries": [
            {"delivery_id": "del_1", "scope_id": "sc_1", "ad_id": "ad_a", "spend_usd": 50.0},
            {"delivery_id": "del_2", "scope_id": "sc_2", "ad_id": "ad_b", "spend_usd": 60.0},
        ],
        "peer_deliveries": [],
        "outcome_reports": [
            {"report_id": "or_1", "delivery_id": "del_1", "event": "order", "stage": "outcome", "count": 10, "status": "confirmed"},
            {"report_id": "or_2", "delivery_id": "del_2", "event": "order", "stage": "outcome", "count": 15, "status": "confirmed"},
        ],
        "secondary_reports": [
            {"report_id": "sr_1", "delivery_id": "del_1", "metric": "return_rate", "numerator": 1, "denominator": 20, "status": "confirmed", "rate_pct": 5.0},
            {"report_id": "sr_2", "delivery_id": "del_2", "metric": "return_rate", "numerator": 18, "denominator": 20, "status": "confirmed", "rate_pct": 90.0},
        ],
        "ad_limits": ad_limits or [],
        "ab_tests": ab_tests or [],
        "video_segments": [],
        "valid_source_ids": set(),
    }


def test_sample_cases_match_ground_truth_allocations() -> None:
    reqs, outs = _load_sample_data()
    for cid in ("case_01", "case_02", "case_03", "case_12"):
        dossier = load_case_dossier(cid, reqs[cid], DATASET_DIR)
        dm, meta = evaluate_candidates(dossier)
        allocs, unalloc = allocate_budget(dm, meta, dossier)

        expected_allocs = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
            for a in json.loads(outs[cid]["allocations_json"])
        }
        got_allocs = {
            (a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in allocs
        }
        assert got_allocs == expected_allocs, f"{cid}: {got_allocs} != {expected_allocs}"
        assert unalloc == int(outs[cid]["unallocated_budget_usd"]), f"{cid}: unalloc={unalloc}"


def test_objectives_net_value_override_and_max_outcomes() -> None:
    # net_value with per-ad override + incentive_cost_usd
    dossier_nv = _make_synthetic_dossier(
        objective="net_value",
        budget_usd="150",
        sec_op="<=",
        sec_limit="95",
        incentive_cost_usd="1.0",
    )
    rules = ExtractedCaseRules(per_ad_outcome_value_usd={"ad_a": 20.0, "ad_b": 10.0})
    dm, meta = evaluate_candidates(dossier_nv, rules)
    by_ad = {d.ad_variant_id: d for d in dm}
    # ad_a: 10 * 20 - 50 - 10*1 = 140.0
    assert by_ad["ad_a"].primary.value == 140.0
    # ad_b: 15 * 10 - 60 - 15*1 = 75.0
    assert by_ad["ad_b"].primary.value == 75.0

    # max_confirmed_outcomes
    dossier_mco = _make_synthetic_dossier(objective="max_confirmed_outcomes", sec_limit="95")
    dm2, _ = evaluate_candidates(dossier_mco)
    by_ad2 = {d.ad_variant_id: d for d in dm2}
    assert by_ad2["ad_a"].primary.value == 10
    assert by_ad2["ad_a"].primary.unit == "count"
    assert by_ad2["ad_b"].primary.value == 15


def test_bidirectional_guardrails_and_pending() -> None:
    # >= operator (e.g. success rate >= 85%)
    dossier = _make_synthetic_dossier(sec_op=">=", sec_limit="85")
    dossier["secondary_reports"][0]["status"] = "pending"
    dossier["secondary_reports"][0]["numerator"] = None
    dm, _ = evaluate_candidates(dossier)
    by_ad = {d.ad_variant_id: d for d in dm}
    assert by_ad["ad_a"].secondary.status == "pending"
    assert by_ad["ad_a"].secondary.value is None
    assert by_ad["ad_a"].secondary.meets_limit is None
    # ad_b has 90.0% >= 85 -> True
    assert by_ad["ad_b"].secondary.meets_limit is True


def test_cohort_audit_worst_case_bounds() -> None:
    # Observed 1/10 = 10% (passes <= 15%), but 2 unresolved out of 12 total -> worst case 3/12 = 25% (fails)
    dossier = _make_synthetic_dossier(sec_op="<=", sec_limit="15")
    rules_fail = ExtractedCaseRules(
        cohort_audits=[
            {"ad_id": "ad_a", "scope_id": "sc_1", "total_cohort": 12, "adjudicated": 10, "unresolved": 2, "observed_failures": 1}
        ]
    )
    dm_fail, meta_fail = evaluate_candidates(dossier, rules_fail)
    by_ad_fail = {d.ad_variant_id: d for d in dm_fail}
    assert by_ad_fail["ad_a"].secondary.meets_limit is False
    assert meta_fail[("ad_a", "sc_1")]["audit_bounds"]["worst_case_pct"] == 25.0

    # Passing worst case: 1 observed + 0 unresolved / 12 = 8.33% <= 15%
    rules_pass = ExtractedCaseRules(
        cohort_audits=[
            {"ad_id": "ad_a", "scope_id": "sc_1", "total_cohort": 12, "adjudicated": 12, "unresolved": 0, "observed_failures": 1}
        ]
    )
    dm_pass, _ = evaluate_candidates(dossier, rules_pass)
    by_ad_pass = {d.ad_variant_id: d for d in dm_pass}
    assert by_ad_pass["ad_a"].secondary.meets_limit is True


def test_shared_caps_and_remaining_capacity_lockout() -> None:
    # Shared cap effective <= as_of ($110 across ad_a + ad_b), plus future cap ($133 > as_of ignored)
    # Also test remaining_capacity == 0 lockout on ad_b
    dossier = _make_synthetic_dossier(
        budget_usd="200",
        as_of="2026-06-10",
        sec_limit="95",
        ad_limits=[{"ad_id": "ad_b", "scope_id": "sc_2", "max_spend_usd": 80.0, "remaining_capacity": 0}],
    )
    rules = ExtractedCaseRules(
        shared_caps=[
            {"ad_ids": ["ad_a", "ad_b"], "max_spend_usd": 110.0, "effective_on": "2026-06-09"},
            {"ad_ids": ["ad_a", "ad_b"], "max_spend_usd": 50.0, "effective_on": "2026-06-15"},
        ]
    )
    dm, meta = evaluate_candidates(dossier, rules)
    allocs, unalloc = allocate_budget(dm, meta, dossier, rules)
    # ad_b locked out (remaining_capacity=0); ad_a gets min(100 scope cap, 110 shared cap, 200 budget) = 100
    assert len(allocs) == 1
    assert allocs[0].ad_variant_id == "ad_a"
    assert allocs[0].allocation_usd == 100
    assert unalloc == 100


def test_ab_pooling_and_proposed_test_feasibility() -> None:
    dossier = _make_synthetic_dossier(
        as_of="2026-06-10",
        ab_tests=[
            {
                "comparison_id": "ab_1",
                "arms": {
                    "arm_01": {"delivery_ids": ["del_1", "del_2"], "poolable": True, "confounding_reasons": []},
                    "arm_02": {"delivery_ids": ["del_1", "del_2"], "poolable": False, "confounding_reasons": ["unlinked roster"]},
                },
            }
        ],
    )
    ab_sum = summarize_ab_tests(dossier)
    assert ab_sum[0]["arms"]["arm_01"]["poolable"] is True
    assert ab_sum[0]["arms"]["arm_01"]["spend_usd"] == 110.0
    assert ab_sum[0]["arms"]["arm_01"]["qualifying_outcomes"] == 25
    assert ab_sum[0]["arms"]["arm_02"]["poolable"] is False
    assert len(ab_sum[0]["arms"]["arm_02"]["unpooled_deliveries"]) == 2

    feas_ok = assess_proposed_test(
        unallocated_budget_usd=60,
        as_of="2026-06-10",
        proposed_test_params={
            "media_per_arm_usd": 24,
            "setup_fee_usd": 12,
            "delivery_days": 2,
            "reporting_days": 3,
            "review_date": "2026-06-15",
        },
    )
    assert feas_ok["estimated_cost_usd"] == 60
    assert feas_ok["fits_budget"] is True
    assert feas_ok["fits_deadline"] is True

    feas_late = assess_proposed_test(
        unallocated_budget_usd=50,
        as_of="2026-06-10",
        proposed_test_params={
            "media_per_arm_usd": 24,
            "setup_fee_usd": 12,
            "delivery_days": 3,
            "reporting_days": 3,
            "review_date": "2026-06-15",
        },
    )
    assert feas_late["fits_budget"] is False
    assert feas_late["fits_deadline"] is False


if __name__ == "__main__":
    tests = [
        test_sample_cases_match_ground_truth_allocations,
        test_objectives_net_value_override_and_max_outcomes,
        test_bidirectional_guardrails_and_pending,
        test_cohort_audit_worst_case_bounds,
        test_shared_caps_and_remaining_capacity_lockout,
        test_ab_pooling_and_proposed_test_feasibility,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"All {len(tests)} tests passed.")

