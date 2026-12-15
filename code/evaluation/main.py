"""End-to-end evaluator for Evidence, Reasoning, and Decision checks."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = next(
    (p for p in (CODE_DIR, CODE_DIR.parent, Path.cwd()) if (p / "dataset").exists()),
    CODE_DIR.parent,
)
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.db_tools import load_case_dossier
from src.math_tools import evaluate_candidates
from src.schemas import (
    AllocationItem,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    ExtractedCaseRules,
)
from src.verifier import verify_case_output


def evaluate_case(
    req: dict[str, str],
    out_row: dict[str, str],
    dataset_dir: Path,
    trace_dir: Path | None = None,
    gt_row: dict[str, str] | None = None,
) -> dict[str, Any]:
    case_id = req["case_id"]
    dossier = load_case_dossier(case_id, req, dataset_dir)

    rules = ExtractedCaseRules()
    trace_info: dict[str, Any] = {}
    if trace_dir is not None:
        tpath = trace_dir / f"{case_id}.json"
        if tpath.exists():
            trace_info = json.loads(tpath.read_text(encoding="utf-8"))
            if isinstance(trace_info.get("extracted_rules"), dict):
                rules = ExtractedCaseRules.model_validate(trace_info["extracted_rules"])

    allocations = [AllocationItem.model_validate(x) for x in json.loads(out_row["allocations_json"])]
    unallocated = int(out_row["unallocated_budget_usd"])
    decision_metrics = [
        DecisionMetricItem.model_validate(x) for x in json.loads(out_row["decision_metrics_json"])
    ]
    creative_recs = [
        CreativeRecommendationItem.model_validate(x)
        for x in json.loads(out_row["creative_recommendations_json"])
    ]
    comparisons = [ComparisonItem.model_validate(x) for x in json.loads(out_row["comparisons_json"])]
    evidence_refs = [EvidenceRefItem.model_validate(x) for x in json.loads(out_row["evidence_refs_json"])]

    # 1. Evidence & Decision deterministic verification
    ok, errors = verify_case_output(
        dossier=dossier,
        rules=rules,
        allocations=allocations,
        unallocated_budget_usd=unallocated,
        decision_metrics=decision_metrics,
        creative_recommendations=creative_recs,
        comparisons=comparisons,
        evidence_refs=evidence_refs,
    )

    # 2. Reasoning: recalculate expected decision_metrics from dossier + rules and compare
    expected_dm, _ = evaluate_candidates(dossier, rules)
    exp_map = {(d.ad_variant_id, d.scope.scope_id): d for d in expected_dm}
    got_map = {(d.ad_variant_id, d.scope.scope_id): d for d in decision_metrics}
    reasoning_notes: list[str] = []

    if set(exp_map.keys()) != set(got_map.keys()):
        errors.append(
            f"Decision metric pair mismatch: expected {len(exp_map)}, got {len(got_map)}"
        )
    else:
        for key, exp_d in exp_map.items():
            got_d = got_map[key]
            if exp_d.primary.value != got_d.primary.value or exp_d.primary.status != got_d.primary.status:
                errors.append(f"Primary metric mismatch for {key}: {got_d.primary} != {exp_d.primary}")
            if exp_d.secondary.value != got_d.secondary.value or exp_d.secondary.meets_limit != got_d.secondary.meets_limit:
                errors.append(f"Secondary metric mismatch for {key}: {got_d.secondary} != {exp_d.secondary}")

    # Check A/B pooling compliance
    for ab in dossier["ab_tests"]:
        for arm_id, arm in ab["arms"].items():
            if not arm["poolable"]:
                reasoning_notes.append(f"Confounded arm {ab['comparison_id']}/{arm_id} kept unpooled")

    warnings: list[str] = []
    if not (out_row.get("rationale") or "").strip():
        errors.append("Empty rationale")
    if trace_info.get("repaired"):
        warnings.append("Required 1 verifier repair turn")

    # Optional ground-truth comparison (for 37-sample gate)
    gt_match = None
    if gt_row is not None:
        exp_allocs = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
            for a in json.loads(gt_row["allocations_json"])
        }
        got_allocs = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in allocations}
        exp_unalloc = int(gt_row["unallocated_budget_usd"])
        gt_match = (exp_allocs == got_allocs) and (exp_unalloc == unallocated)
        if not gt_match:
            warnings.append(
                f"Sample GT diff: got={got_allocs} (unalloc={unallocated}) vs exp={exp_allocs} (unalloc={exp_unalloc})"
            )

    if errors:
        verdict = "FAIL"
    elif warnings:
        verdict = "WARN"
    else:
        verdict = "PASS"

    evidence_status = "PASS" if not any("source_id" in e for e in errors) else "FAIL"
    reasoning_status = "PASS" if not any("metric" in e.lower() or "comparison" in e.lower() for e in errors) else "FAIL"
    decision_status = "PASS" if not any("Budget" in e or "Allocated" in e or "Scope" in e or "Shared cap" in e for e in errors) else "FAIL"

    reason_parts = errors + warnings + reasoning_notes
    if not reason_parts:
        reason_parts.append(
            f"All checks passed (allocations={len(allocations)}, unallocated=${unallocated}, refs={len(evidence_refs)})."
        )

    return {
        "case_id": case_id,
        "verdict": verdict,
        "evidence": evidence_status,
        "reasoning": reasoning_status,
        "decision": decision_status,
        "gt_match": gt_match,
        "reason": "; ".join(reason_parts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate campaign budget agent outputs.")
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "dataset" / "marketing_requests.csv")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "output.csv")
    parser.add_argument("--trace-dir", type=Path, default=CODE_DIR / "traces")
    parser.add_argument("--report", type=Path, default=CODE_DIR / "evaluation" / "evaluation.md")
    parser.add_argument("--ground-truth", type=Path, default=None)
    args = parser.parse_args()

    input_path = args.input if args.input.is_absolute() else (REPO_ROOT / args.input)
    output_path = args.output if args.output.is_absolute() else (REPO_ROOT / args.output)
    trace_dir = args.trace_dir if args.trace_dir.is_absolute() else (REPO_ROOT / args.trace_dir)
    report_path = args.report if args.report.is_absolute() else (REPO_ROOT / args.report)
    dataset_dir = REPO_ROOT / "dataset"

    csv.field_size_limit(10_000_000)
    with input_path.open(newline="", encoding="utf-8") as f:
        reqs = list(csv.DictReader(f))
    with output_path.open(newline="", encoding="utf-8") as f:
        outs = {r["case_id"]: r for r in csv.DictReader(f)}

    gt_map: dict[str, dict[str, str]] = {}
    if args.ground_truth is not None:
        gt_path = args.ground_truth if args.ground_truth.is_absolute() else (REPO_ROOT / args.ground_truth)
        with gt_path.open(newline="", encoding="utf-8") as f:
            gt_map = {r["case_id"]: r for r in csv.DictReader(f)}

    results: list[dict[str, Any]] = []
    for req in reqs:
        cid = req["case_id"]
        if cid not in outs:
            results.append(
                {
                    "case_id": cid,
                    "verdict": "FAIL",
                    "evidence": "FAIL",
                    "reasoning": "FAIL",
                    "decision": "FAIL",
                    "gt_match": False if gt_map else None,
                    "reason": "Missing row in output CSV.",
                }
            )
            continue
        results.append(evaluate_case(req, outs[cid], dataset_dir, trace_dir, gt_map.get(cid)))

    counts = Counter(r["verdict"] for r in results)
    gt_matches = sum(1 for r in results if r["gt_match"] is True)
    gt_total = sum(1 for r in results if r["gt_match"] is not None)

    lines = [
        "# Agent Evaluation Report",
        "",
        f"- **Input:** `{input_path.name}` ({len(reqs)} requests)",
        f"- **Output:** `{output_path.name}` ({len(outs)} rows)",
        f"- **Verdicts:** PASS={counts['PASS']}, WARN={counts['WARN']}, FAIL={counts['FAIL']}",
    ]
    if gt_total > 0:
        lines.append(f"- **Ground-Truth Allocation Exact Match:** {gt_matches}/{gt_total}")
    lines.extend(
        [
            "",
            "| case_id | Verdict | Evidence | Reasoning | Decision | Details |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in results:
        detail = r["reason"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{r['case_id']}` | **{r['verdict']}** | {r['evidence']} | {r['reasoning']} | {r['decision']} | {detail} |"
        )
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(
        f"Evaluation complete: PASS={counts['PASS']}, WARN={counts['WARN']}, FAIL={counts['FAIL']}"
        + (f", GT_MATCH={gt_matches}/{gt_total}" if gt_total else "")
    )


if __name__ == "__main__":
    main()

