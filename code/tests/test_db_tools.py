"""Verification tests for code/src/db_tools.py."""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = next(
    (p / "dataset" for p in (CODE_DIR, CODE_DIR.parent, Path.cwd()) if (p / "dataset").exists()),
    CODE_DIR.parent / "dataset",
)
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.db_tools import _assess_arm_poolability, get_campaign_brief, load_case_dossier


def _load_csv(name: str) -> list[dict[str, str]]:
    with (DATASET_DIR / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _assert_no_post_cutoff_leak(dossier: dict) -> None:
    as_of = dossier["as_of"]
    for d in dossier["deliveries"] + dossier["peer_deliveries"]:
        assert d["delivery_date"] <= as_of
    for o in dossier["outcome_reports"]:
        assert o["reported_on"] <= as_of
        if o["status"] != "confirmed":
            assert o["count"] is None
    for s in dossier["secondary_reports"]:
        assert s["reported_on"] <= as_of
        if s["status"] != "confirmed":
            assert s["rate_pct"] is None
        if s["status"] == "pending":
            assert s["numerator"] is None
    for lim in dossier["ad_limits"]:
        assert lim["reported_on"] <= as_of
        assert lim["effective_on"] <= as_of
    for vs in dossier["video_segments"]:
        assert vs["reported_on"] <= as_of
    for ab in dossier["ab_tests"]:
        for arm in ab["arms"].values():
            for row in arm["rows"]:
                assert row["reported_on"] <= as_of


def test_all_30_campaign_briefs_mapped() -> None:
    for idx in range(1, 31):
        cid = f"campaign_{idx:02d}"
        brief = get_campaign_brief(cid, DATASET_DIR)
        assert brief["campaign_id"] == cid
        assert brief["filename"].endswith(".md")
        assert cid in brief["text"]


def test_no_cutoff_leaks_sample_and_scored() -> None:
    sample_reqs = _load_csv("sample_marketing_requests.csv")
    scored_reqs = _load_csv("marketing_requests.csv")

    for req in sample_reqs:
        dossier = load_case_dossier(req["case_id"], req, DATASET_DIR)
        _assert_no_post_cutoff_leak(dossier)

    # Check every 5th scored request (100 diverse cases across all campaigns)
    for req in scored_reqs[::5]:
        dossier = load_case_dossier(req["case_id"], req, DATASET_DIR)
        _assert_no_post_cutoff_leak(dossier)


def test_sample_output_source_ids_recovered() -> None:
    sample_reqs = {r["case_id"]: r for r in _load_csv("sample_marketing_requests.csv")}
    sample_outs = {r["case_id"]: r for r in _load_csv("sample_output.csv")}

    for cid in ("case_01", "case_02", "case_12", "case_30"):
        dossier = load_case_dossier(cid, sample_reqs[cid], DATASET_DIR)
        refs = json.loads(sample_outs[cid]["evidence_refs_json"])
        expected_ids = {ref["source_id"] for ref in refs}
        missing = expected_ids - dossier["valid_source_ids"]
        assert not missing, f"{cid} missing source_ids: {missing}"


def test_ab_multi_delivery_poolability_flags() -> None:
    conn = sqlite3.connect(f"file:{DATASET_DIR / 'ab_tests.sqlite'}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM ab_tests").fetchall()]
    conn.close()

    by_comp_arm: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        by_comp_arm.setdefault((row["comparison_id"], row["arm_id"]), []).append(row)

    confounded = {"ab-test_219", "ab-test_52", "ab-test_541", "ab-test_596", "ab-test_58"}
    valid_multi = {"ab-test_107", "ab-test_161", "ab-test_355", "ab-test_412", "ab-test_449", "ab-test_457", "ab-test_565", "ab-test_638", "ab-test_639"}

    for comp_id in confounded:
        poolable, reasons = _assess_arm_poolability(by_comp_arm[(comp_id, "arm_02")])
        assert poolable is False, f"{comp_id} arm_02 should be poolable=False"
        assert reasons

    for comp_id in valid_multi:
        poolable, reasons = _assess_arm_poolability(by_comp_arm[(comp_id, "arm_02")])
        assert poolable is True, f"{comp_id} arm_02 should be poolable=True, got {reasons}"


def test_carousel_media_paths_split() -> None:
    sample_reqs = _load_csv("sample_marketing_requests.csv")
    # Check across campaigns that carousel ads split into multiple existing files
    checked = 0
    for req in sample_reqs:
        dossier = load_case_dossier(req["case_id"], req, DATASET_DIR)
        for ad in dossier["ads"]:
            if len(ad["media_paths"]) > 1:
                checked += 1
                for rel_path in ad["media_paths"]:
                    assert (DATASET_DIR / rel_path).exists(), f"Missing {rel_path}"
    assert checked > 0


if __name__ == "__main__":
    tests = [
        test_all_30_campaign_briefs_mapped,
        test_no_cutoff_leaks_sample_and_scored,
        test_sample_output_source_ids_recovered,
        test_ab_multi_delivery_poolability_flags,
        test_carousel_media_paths_split,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"All {len(tests)} tests passed.")
