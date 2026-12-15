"""CLI entry point to run the campaign budget agent and generate output.csv."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(
    (p for p in (CODE_DIR, CODE_DIR.parent, Path.cwd()) if (p / "dataset").exists()),
    CODE_DIR.parent,
)
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.agent import (
    FLASH_LITE_MODEL,
    FLASH_MODEL,
    GROQ_FLASH_MODEL,
    GROQ_LITE_MODEL,
    OPENROUTER_FLASH_MODEL,
    OPENROUTER_LITE_MODEL,
    _RateLimiter,
    run_case,
)
from src.telemetry import UsageTracker, generate_usage_report

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _ensure_creative_index(cache_dir: Path) -> dict[str, Any]:
    index_path = cache_dir / "creative_index.json"
    if not index_path.exists():
        print("creative_index.json not found; running creative_indexer.py...", file=sys.stderr)
        subprocess.run(
            [sys.executable, str(CODE_DIR / "src" / "creative_indexer.py"), "--output", str(index_path)],
            check=True,
        )
    return json.loads(index_path.read_text(encoding="utf-8"))


def main() -> None:
    load_dotenv(REPO_ROOT / ".env", override=False)

    parser = argparse.ArgumentParser(description="Run the campaign budget agent on marketing requests.")
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "dataset" / "marketing_requests.csv")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "output.csv")
    parser.add_argument("--trace-dir", type=Path, default=CODE_DIR / "traces")
    parser.add_argument("--cache-dir", type=Path, default=CODE_DIR / "cache")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true", help="Ignore cached case results and re-run.")
    parser.add_argument("--provider", choices=["auto", "gemini", "openrouter", "groq"], default="auto")
    parser.add_argument("--flash-lite-interval", type=float, default=float(os.environ.get("FLASH_LITE_INTERVAL", "4.2")))
    parser.add_argument("--flash-interval", type=float, default=float(os.environ.get("FLASH_INTERVAL", "12.5")))
    args = parser.parse_args()

    input_path = args.input if args.input.is_absolute() else (REPO_ROOT / args.input)
    output_path = args.output if args.output.is_absolute() else (REPO_ROOT / args.output)
    trace_dir = args.trace_dir if args.trace_dir.is_absolute() else (REPO_ROOT / args.trace_dir)
    cache_dir = args.cache_dir if args.cache_dir.is_absolute() else (REPO_ROOT / args.cache_dir)
    dataset_dir = REPO_ROOT / "dataset"
    split_name = input_path.stem
    resume = not args.no_resume

    with input_path.open(newline="", encoding="utf-8") as f:
        requests = list(csv.DictReader(f))
    if args.limit is not None:
        requests = requests[: args.limit]

    creative_index = _ensure_creative_index(cache_dir)

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if args.provider == "gemini" and not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Set it in .env or environment variables.")
    if args.provider == "openrouter" and not openrouter_key:
        raise RuntimeError("OPENROUTER_API_KEY is missing. Set it in .env or environment variables.")
    if args.provider == "groq" and not groq_key:
        raise RuntimeError("GROQ_API_KEY is missing. Set it in .env or environment variables.")
    if args.provider == "auto" and not api_key and not openrouter_key and not groq_key:
        raise RuntimeError("Set GEMINI_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY in .env.")

    client = genai.Client(api_key=api_key) if api_key else None
    limiter = _RateLimiter(
        {
            FLASH_LITE_MODEL: args.flash_lite_interval,
            FLASH_MODEL: args.flash_interval,
            OPENROUTER_LITE_MODEL: 3.2,
            OPENROUTER_FLASH_MODEL: 3.2,
            GROQ_LITE_MODEL: 14.0,
            GROQ_FLASH_MODEL: 14.0,
        }
    )

    agent_usage_path = cache_dir / f"agent_usage_{split_name}.json"
    initial_usage = (
        json.loads(agent_usage_path.read_text(encoding="utf-8"))
        if (resume and agent_usage_path.exists())
        else None
    )
    tracker = UsageTracker(initial_usage)

    results_by_id: dict[str, dict[str, Any]] = {}
    total = len(requests)

    def _process(req: dict[str, Any]) -> dict[str, Any]:
        return run_case(
            req,
            dataset_dir=dataset_dir,
            creative_index=creative_index,
            client=client,
            limiter=limiter,
            tracker=tracker,
            split_name=split_name,
            cache_dir=cache_dir,
            trace_dir=trace_dir,
            resume=resume,
            provider=args.provider,
            openrouter_api_key=openrouter_key or None,
            groq_api_key=groq_key or None,
        )

    if args.workers <= 1:
        for idx, req in enumerate(requests, start=1):
            row = _process(req)
            results_by_id[req["case_id"]] = row
            if idx % 10 == 0 or idx == total:
                tracker.save(agent_usage_path)
                print(f"[{idx}/{total}] Completed {req['case_id']}")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_process, req): req["case_id"] for req in requests}
            for idx, fut in enumerate(as_completed(futs), start=1):
                cid = futs[fut]
                results_by_id[cid] = fut.result()
                if idx % 10 == 0 or idx == total:
                    tracker.save(agent_usage_path)
                    print(f"[{idx}/{total}] Completed {cid}")

    tracker.save(agent_usage_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for req in requests:
            writer.writerow(results_by_id[req["case_id"]])

    if split_name == "marketing_requests" and len(requests) == 500:
        generate_usage_report(
            agent_usage_path=agent_usage_path,
            indexer_usage_path=cache_dir / "indexer_usage.json",
            report_path=CODE_DIR / "evaluation" / "usage_report.md",
            num_requests=len(requests),
        )

    print(f"Wrote {len(requests)} rows to {output_path}")


if __name__ == "__main__":
    main()

