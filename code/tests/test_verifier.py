"""Unit tests for code/src/verifier.py."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.schemas import (
    AllocationItem,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    ExtractedCaseRules,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
)
from src.verifier import verify_case_output


def _base_fixture() -> tuple[dict, ExtractedCaseRules, list[AllocationItem], int, list[DecisionMetricItem], list[CreativeRecommendationItem], list[ComparisonItem], list[EvidenceRefItem]]:
    dossier = {
        "case_id": "case_test",
        "campaign_id": "campaign_01",
        "as_of": "2026-06-10",
        "request": {"case_id": "case_test", "budget_usd": "100"},
        "eligible_scopes": [{"scope_id": "sc_1", "eligible": 1, "max_spend_usd": 80.0}],
        "ineligible_scopes": [{"scope_id": "sc_bad", "eligible": 0, "max_spend_usd": 50.0}],
        "ads": [{"ad_id": "ad_1", "ad_source": "campaign"}],
        "ad_limits": [],
        "ab_tests": [{"comparison_id": "ab_1"}],
        "valid_source_ids": {"case_test", "sc_1", "ad_1", "or_1", "sr_1", "ab_1"},
    }
    rules = ExtractedCaseRules()
    allocs = [AllocationItem(ad_variant_id="ad_1", scope=ScopeRef(scope_id="sc_1"), allocation_usd=80)]
    unalloc = 20
    dms = [
        DecisionMetricItem(
            ad_variant_id="ad_1",
            scope=ScopeRef(scope_id="sc_1"),
            spend_usd=50.0,
            qualifying_outcomes=10,
            primary=PrimaryMetric(name="cost_per_outcome", value=5.0, unit="USD", status="confirmed"),
            secondary=SecondaryMetric(
                name="return_rate",
                value=4.0,
                unit="percent",
                status="confirmed",
                operator="<=",
                limit=10,
                meets_limit=True,
            ),
        )
    ]
    crs = [CreativeRecommendationItem(ad_variant_id="ad_1", element="opening", proposed_change="Keep", source_id="ad_1")]
    comps = [ComparisonItem(status="proposed", comparison_id=None, arms=["A", "B"], varied=["hook"], held_fixed=["copy"])]
    refs = [EvidenceRefItem(source_id="case_test", detail="Budget $100")]
    return dossier, rules, allocs, unalloc, dms, crs, comps, refs


def test_verifier_accepts_valid_output() -> None:
    dossier, rules, allocs, unalloc, dms, crs, comps, refs = _base_fixture()
    ok, errors = verify_case_output(dossier, rules, allocs, unalloc, dms, crs, comps, refs)
    assert ok is True, errors
    assert errors == []


def test_verifier_rejects_bad_budget_and_invalid_source_id() -> None:
    dossier, rules, allocs, unalloc, dms, crs, comps, refs = _base_fixture()
    refs_bad = [EvidenceRefItem(source_id="nonexistent_99", detail="Fake")]
    ok, errors = verify_case_output(dossier, rules, allocs, unalloc + 5, dms, crs, comps, refs_bad)
    assert ok is False
    assert any("Budget mismatch" in e for e in errors)
    assert any("Invalid evidence source_id" in e for e in errors)


def test_verifier_rejects_ineligible_scope_and_pending_non_null() -> None:
    dossier, rules, allocs, unalloc, dms, crs, comps, refs = _base_fixture()
    allocs_bad = [AllocationItem(ad_variant_id="ad_1", scope=ScopeRef(scope_id="sc_bad"), allocation_usd=80)]
    dms[0].secondary.status = "pending"
    dms[0].secondary.value = 0.0
    dms[0].secondary.meets_limit = False
    ok, errors = verify_case_output(dossier, rules, allocs_bad, unalloc, dms, crs, comps, refs)
    assert ok is False
    assert any("ineligible scope" in e for e in errors)
    assert any("must have null value and meets_limit" in e for e in errors)


if __name__ == "__main__":
    for fn in (
        test_verifier_accepts_valid_output,
        test_verifier_rejects_bad_budget_and_invalid_source_id,
        test_verifier_rejects_ineligible_scope_and_pending_non_null,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    print("All 3 verifier tests passed.")

