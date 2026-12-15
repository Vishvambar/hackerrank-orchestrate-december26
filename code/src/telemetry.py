"""Execution trace logging and token/cost telemetry for the campaign budget agent."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

# Published standard Gemini API rates (USD per 1M tokens) used for cost estimation.
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "google/gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.7-flash": (0.30, 2.50),
    "gemini-3.8-flash": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "google/gemini-2.5-flash": (0.30, 2.50),
    "gemini-4-argon": (0.30, 2.50),
    "gemini-4-carbon": (0.30, 2.50),
    "gemini-4-hydrogen": (0.30, 2.50),
    "gemini-4-neon": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "openai/gpt-oss-20b": (0.00, 0.00),
    "openai/gpt-oss-120b": (0.00, 0.00),
    "qwen/qwen3.8-27b": (0.00, 0.00),
}
DEFAULT_PRICING = (0.30, 2.50)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


class UsageTracker:
    """Thread-safe per-model API call and token counter."""

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self._lock = threading.Lock()
        self.models: dict[str, dict[str, int]] = {}
        if initial and isinstance(initial.get("models"), dict):
            for model, stats in initial["models"].items():
                self.models[model] = {
                    "api_calls": int(stats.get("api_calls", 0)),
                    "input_tokens": int(stats.get("input_tokens", 0)),
                    "output_tokens": int(stats.get("output_tokens", 0)),
                }

    def record(self, model: str, input_tokens: int, output_tokens: int, calls: int = 1) -> None:
        with self._lock:
            bucket = self.models.setdefault(
                model, {"api_calls": 0, "input_tokens": 0, "output_tokens": 0}
            )
            bucket["api_calls"] += int(calls)
            bucket["input_tokens"] += int(input_tokens)
            bucket["output_tokens"] += int(output_tokens)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {"models": {k: dict(v) for k, v in sorted(self.models.items())}}

    def save(self, path: Path) -> None:
        atomic_write_json(path, self.to_dict())


def write_case_trace(trace_dir: Path, case_id: str, trace_payload: dict[str, Any]) -> Path:
    trace_path = trace_dir / f"{case_id}.json"
    atomic_write_json(trace_path, trace_payload)
    return trace_path


def _estimate_cost_usd(model: str, in_tok: int, out_tok: int) -> float:
    if model.endswith(":free") or model == "openrouter/free":
        return 0.0
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model, DEFAULT_PRICING)
    return (in_tok / 1_000_000.0) * in_rate + (out_tok / 1_000_000.0) * out_rate


def generate_usage_report(
    agent_usage_path: Path,
    indexer_usage_path: Path,
    report_path: Path,
    num_requests: int,
) -> None:
    """Write evaluation/usage_report.md combining indexer and agent run telemetry."""
    combined: dict[str, dict[str, int]] = {}

    if indexer_usage_path.exists():
        idx = json.loads(indexer_usage_path.read_text(encoding="utf-8"))
        m = idx.get("model", "gemini-2.5-flash")
        b = combined.setdefault(m, {"api_calls": 0, "input_tokens": 0, "output_tokens": 0})
        b["api_calls"] += int(idx.get("api_calls", 0))
        b["input_tokens"] += int(idx.get("input_tokens", 0))
        b["output_tokens"] += int(idx.get("output_tokens", 0))

    if agent_usage_path.exists():
        ag = json.loads(agent_usage_path.read_text(encoding="utf-8"))
        for m, stats in ag.get("models", {}).items():
            b = combined.setdefault(m, {"api_calls": 0, "input_tokens": 0, "output_tokens": 0})
            b["api_calls"] += int(stats.get("api_calls", 0))
            b["input_tokens"] += int(stats.get("input_tokens", 0))
            b["output_tokens"] += int(stats.get("output_tokens", 0))

    total_calls = 0
    total_in = 0
    total_out = 0
    total_cost = 0.0

    rows_md: list[str] = []
    for model in sorted(combined):
        st = combined[model]
        calls = st["api_calls"]
        in_tok = st["input_tokens"]
        out_tok = st["output_tokens"]
        tot_tok = in_tok + out_tok
        cost = _estimate_cost_usd(model, in_tok, out_tok)
        total_calls += calls
        total_in += in_tok
        total_out += out_tok
        total_cost += cost
        if model.startswith("openai/gpt-oss") or model.startswith("qwen/"):
            provider = "Groq"
        elif "/" in model:
            provider = "OpenRouter"
        else:
            provider = "Google Gemini (`google-genai`)"
        rows_md.append(
            f"| {provider} | `{model}` | {calls:,} | {in_tok:,} | {out_tok:,} | {tot_tok:,} | ${cost:.4f} |"
        )

    total_tokens = total_in + total_out
    denom = max(1, num_requests)
    avg_tokens = total_tokens / denom
    avg_cost = total_cost / denom

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"Run scope: **{num_requests}** scored requests in `dataset/marketing_requests.csv` (including one-time multimodal creative indexing in `code/src/creative_indexer.py`).",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        *rows_md,
        f"| **Total** | **All Models** | **{total_calls:,}** | **{total_in:,}** | **{total_out:,}** | **{total_tokens:,}** | **${total_cost:.4f}** |",
        "",
        "## Per-Request Averages",
        "",
        f"- **Scored Requests:** {num_requests:,}",
        f"- **Total Tokens:** {total_tokens:,}",
        f"- **Average Tokens per Request:** {avg_tokens:,.1f}",
        f"- **Estimated Total Cost:** ${total_cost:.4f}",
        f"- **Estimated Cost per Request:** ${avg_cost:.6f}",
        "",
        "## Pricing Basis",
        "",
        "- `gemini-2.5-flash-lite`: $0.10 / 1M input tokens, $0.40 / 1M output tokens",
        "- `gemini-2.5-flash`: $0.30 / 1M input tokens, $2.50 / 1M output tokens",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

