"""Deterministic read-only data retrieval layer for the campaign budget agent."""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

def _resolve_dataset_dir() -> Path:
    here = Path(__file__).resolve()
    for base in (here.parents[1], here.parents[2], Path.cwd()):
        if (base / "dataset").exists():
            return base / "dataset"
    return here.parents[2] / "dataset"


DEFAULT_DATASET_DIR = _resolve_dataset_dir()

_CONFOUNDING_PATTERNS = (
    re.compile(r"automatic audience expansion", re.I),
    re.compile(r"never used the first-install assignment roster", re.I),
    re.compile(r"no cross-list receipt or shopper key has been signed off", re.I),
    re.compile(r"contains repeat shoppers", re.I),
    re.compile(r"cannot be joined back to the original subject keys", re.I),
    re.compile(r"unlinked roster", re.I),
    re.compile(r"cannot clear household overlap", re.I),
    re.compile(r"legacy crm household mapping", re.I),
    re.compile(r"still open at the booking cutoff", re.I),
)


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite database in strict read-only mode."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _id_sort_key(identifier: str | None) -> tuple[int, str]:
    """Sort key that orders trailing numeric suffixes numerically (e.g. _10 > _9)."""
    if not identifier:
        return (0, "")
    match = re.search(r"(\d+)$", identifier)
    return (int(match.group(1)) if match else 0, identifier)


def _latest_snapshots(
    rows: list[dict[str, Any]],
    key_fn: Any,
    date_col: str,
    id_col: str,
) -> list[dict[str, Any]]:
    """Keep only the latest snapshot per key by (date_col, numeric id_col)."""
    best: dict[Any, dict[str, Any]] = {}
    for row in rows:
        k = key_fn(row)
        cur = best.get(k)
        if cur is None:
            best[k] = row
            continue
        row_rank = (row.get(date_col) or "", _id_sort_key(row.get(id_col)))
        cur_rank = (cur.get(date_col) or "", _id_sort_key(cur.get(id_col)))
        if row_rank > cur_rank:
            best[k] = row
    return list(best.values())


@lru_cache(maxsize=4)
def _load_brief_index(dataset_dir_str: str) -> dict[str, dict[str, str]]:
    """Build a cached mapping from campaign_id to brief metadata and markdown text."""
    briefs_dir = Path(dataset_dir_str) / "campaign_briefs"
    index: dict[str, dict[str, str]] = {}
    for md_path in sorted(briefs_dir.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        match = re.search(r"\b(campaign_\d+)\b", text)
        if match:
            cid = match.group(1)
            index[cid] = {
                "campaign_id": cid,
                "filename": md_path.name,
                "path": str(md_path),
                "text": text,
            }
    return index


def get_campaign_brief(
    campaign_id: str,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, str]:
    """Return the markdown text and filename for a given campaign_id."""
    index = _load_brief_index(str(Path(dataset_dir).resolve()))
    if campaign_id not in index:
        raise KeyError(f"No campaign brief found for {campaign_id!r}")
    return dict(index[campaign_id])


def _classify_outcome_status(row: dict[str, Any], as_of: str) -> str:
    """Classify an outcome_reports row at the as_of cutoff."""
    settles_on = row.get("settles_on")
    if settles_on and settles_on > as_of:
        return "pending"
    if row.get("count") is None:
        defn = (row.get("measurement_definition") or "").lower()
        if "open" in defn or "pending" in defn:
            return "pending"
        return "unavailable"
    return "confirmed"


def _classify_secondary_status(row: dict[str, Any], as_of: str) -> str:
    """Classify a secondary_reports row at the as_of cutoff."""
    settles_on = row.get("settles_on")
    if settles_on and settles_on > as_of:
        return "pending"
    num = row.get("numerator")
    den = row.get("denominator")
    if num is None or den is None or den == 0:
        return "unavailable"
    return "confirmed"


def _assess_arm_poolability(arm_rows: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    """Determine whether a (comparison_id, arm_id) group can be safely pooled."""
    if len(arm_rows) <= 1:
        return True, []
    reasons: list[str] = []
    for row in arm_rows:
        method = row.get("assignment_method") or ""
        for pat in _CONFOUNDING_PATTERNS:
            if pat.search(method):
                reasons.append(method)
                break
    return (len(reasons) == 0), reasons


def _fetch_by_ids(
    conn: sqlite3.Connection,
    query_prefix: str,
    ids: list[str],
    extra_clause: str = "",
    extra_params: tuple[Any, ...] = (),
) -> list[dict[str, Any]]:
    """Execute an IN (...) query safely for a non-empty list of IDs."""
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    sql = f"{query_prefix} ({placeholders}) {extra_clause}"
    rows = conn.execute(sql, tuple(ids) + extra_params).fetchall()
    return [dict(r) for r in rows]


def load_case_dossier(
    case_id: str,
    request_row: dict[str, Any],
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Load the complete cutoff-filtered evidence dossier for a single case."""
    ds_dir = Path(dataset_dir).resolve()
    as_of = str(request_row["as_of"])
    campaign_id = str(request_row["campaign_id"])

    brief = get_campaign_brief(campaign_id, ds_dir)

    # 1. Ads for this campaign (both campaign and peer)
    with _connect_ro(ds_dir / "ads.sqlite") as conn:
        ads_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM ads WHERE campaign_id = ?", (campaign_id,)
            ).fetchall()
        ]
    for ad in ads_rows:
        raw_media = ad.get("media_path") or ""
        ad["media_paths"] = [p.strip() for p in raw_media.split("\n") if p.strip()]
    peer_ad_ids = [ad["ad_id"] for ad in ads_rows if ad.get("ad_source") == "peer"]

    # 2. Case scopes (eligible vs ineligible)
    with _connect_ro(ds_dir / "case_scopes.sqlite") as conn:
        case_scope_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ?", (case_id,)
            ).fetchall()
        ]

    eligible_scopes = [s for s in case_scope_rows if s.get("eligible") == 1]
    ineligible_scopes = [s for s in case_scope_rows if s.get("eligible") == 0]
    case_scope_ids = [s["scope_id"] for s in case_scope_rows]

    # 3. Deliveries for case scopes (delivery_date <= as_of) + peer deliveries for campaign
    with _connect_ro(ds_dir / "delivery_report.sqlite") as conn:
        case_deliveries = _fetch_by_ids(
            conn,
            "SELECT * FROM delivery_report WHERE scope_id IN",
            case_scope_ids,
            "AND delivery_date <= ?",
            (as_of,),
        )
        peer_deliveries_raw = _fetch_by_ids(
            conn,
            "SELECT * FROM delivery_report WHERE ad_id IN",
            peer_ad_ids,
            "AND delivery_date <= ?",
            (as_of,),
        )

    peer_scope_ids_cand = sorted({d["scope_id"] for d in peer_deliveries_raw})
    peer_scopes: list[dict[str, Any]] = []
    if peer_scope_ids_cand:
        with _connect_ro(ds_dir / "case_scopes.sqlite") as conn:
            peer_scopes = _fetch_by_ids(
                conn,
                "SELECT * FROM case_scopes WHERE scope_id IN",
                peer_scope_ids_cand,
                "AND case_id IS NULL",
            )
    valid_peer_scope_ids = {s["scope_id"] for s in peer_scopes}
    peer_deliveries = [d for d in peer_deliveries_raw if d["scope_id"] in valid_peer_scope_ids]

    all_deliveries = case_deliveries + peer_deliveries
    all_delivery_ids = sorted({d["delivery_id"] for d in all_deliveries})

    # 4. Outcome reports (reported_on <= as_of, latest snapshot per (delivery_id, event, stage))
    with _connect_ro(ds_dir / "outcome_reports.sqlite") as conn:
        raw_outcomes = _fetch_by_ids(
            conn,
            "SELECT * FROM outcome_reports WHERE delivery_id IN",
            all_delivery_ids,
            "AND reported_on <= ?",
            (as_of,),
        )
    outcome_reports = _latest_snapshots(
        raw_outcomes,
        key_fn=lambda r: (r["delivery_id"], r["event"], r["stage"]),
        date_col="reported_on",
        id_col="report_id",
    )
    for row in outcome_reports:
        status = _classify_outcome_status(row, as_of)
        row["status"] = status
        if status != "confirmed":
            row["count"] = None

    # 5. Secondary reports (reported_on <= as_of, latest snapshot per (delivery_id, metric))
    with _connect_ro(ds_dir / "secondary_reports.sqlite") as conn:
        raw_secondaries = _fetch_by_ids(
            conn,
            "SELECT * FROM secondary_reports WHERE delivery_id IN",
            all_delivery_ids,
            "AND reported_on <= ?",
            (as_of,),
        )
    secondary_reports = _latest_snapshots(
        raw_secondaries,
        key_fn=lambda r: (r["delivery_id"], r["metric"]),
        date_col="reported_on",
        id_col="report_id",
    )
    for row in secondary_reports:
        status = _classify_secondary_status(row, as_of)
        row["status"] = status
        if status == "confirmed":
            row["rate_pct"] = round(100.0 * row["numerator"] / row["denominator"], 2)
        else:
            if status == "pending":
                row["numerator"] = None
            row["rate_pct"] = None

    # 6. Ad limits (reported_on <= as_of AND effective_on <= as_of, latest per (scope_id, ad_id))
    with _connect_ro(ds_dir / "ad_limits.sqlite") as conn:
        raw_limits = _fetch_by_ids(
            conn,
            "SELECT * FROM ad_limits WHERE scope_id IN",
            case_scope_ids,
            "AND reported_on <= ? AND effective_on <= ?",
            (as_of, as_of),
        )
    ad_limits = _latest_snapshots(
        raw_limits,
        key_fn=lambda r: (r["scope_id"], r["ad_id"]),
        date_col="reported_on",
        id_col="limit_id",
    )

    # 7. A/B tests (reported_on <= as_of, linked to case/peer deliveries)
    with _connect_ro(ds_dir / "ab_tests.sqlite") as conn:
        linked_ab = _fetch_by_ids(
            conn,
            "SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN",
            all_delivery_ids,
            "AND reported_on <= ?",
            (as_of,),
        )
        comp_ids = sorted({r["comparison_id"] for r in linked_ab})
        ab_rows = _fetch_by_ids(
            conn,
            "SELECT * FROM ab_tests WHERE comparison_id IN",
            comp_ids,
            "AND reported_on <= ?",
            (as_of,),
        )

    ab_grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in ab_rows:
        ab_grouped[row["comparison_id"]][row["arm_id"]].append(row)

    ab_tests: list[dict[str, Any]] = []
    for comp_id in sorted(ab_grouped):
        arms_dict: dict[str, Any] = {}
        for arm_id in sorted(ab_grouped[comp_id]):
            arm_rows = ab_grouped[comp_id][arm_id]
            poolable, reasons = _assess_arm_poolability(arm_rows)
            arms_dict[arm_id] = {
                "arm_id": arm_id,
                "delivery_ids": [r["delivery_id"] for r in arm_rows],
                "poolable": poolable,
                "confounding_reasons": reasons,
                "rows": arm_rows,
            }
        ab_tests.append({"comparison_id": comp_id, "arms": arms_dict})

    # 8. Video segment metrics (reported_on <= as_of)
    with _connect_ro(ds_dir / "video_segment_metrics.sqlite") as conn:
        video_segments = _fetch_by_ids(
            conn,
            "SELECT * FROM video_segment_metrics WHERE delivery_id IN",
            all_delivery_ids,
            "AND reported_on <= ?",
            (as_of,),
        )

    # 9. Valid source ID registry for deterministic citation verification
    valid_source_ids: set[str] = {case_id}
    valid_source_ids.update(s["scope_id"] for s in case_scope_rows + peer_scopes)
    valid_source_ids.update(ad["ad_id"] for ad in ads_rows)
    valid_source_ids.update(all_delivery_ids)
    valid_source_ids.update(r["report_id"] for r in outcome_reports)
    valid_source_ids.update(r["report_id"] for r in secondary_reports)
    valid_source_ids.update(r["limit_id"] for r in ad_limits)
    valid_source_ids.update(r["segment_report_id"] for r in video_segments)
    valid_source_ids.update(ab["comparison_id"] for ab in ab_tests)

    return {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "as_of": as_of,
        "request": dict(request_row),
        "brief": brief,
        "eligible_scopes": eligible_scopes,
        "ineligible_scopes": ineligible_scopes,
        "peer_scopes": peer_scopes,
        "ads": ads_rows,
        "deliveries": case_deliveries,
        "peer_deliveries": peer_deliveries,
        "outcome_reports": outcome_reports,
        "secondary_reports": secondary_reports,
        "ad_limits": ad_limits,
        "ab_tests": ab_tests,
        "video_segments": video_segments,
        "valid_source_ids": valid_source_ids,
    }

