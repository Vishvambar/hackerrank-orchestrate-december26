# Campaign Budget Allocation Agent & Evaluator

Production solution for the **HackerRank Orchestrate — December 2026** challenge (*"Are the Campaigns Working?"*).

## 1. Approach Overview & System Architecture

The system uses a **4-stage hybrid architecture** that keeps all data filtering, KPI arithmetic, guardrail enforcement, and budget allocation 100% deterministic while delegating only unstructured prose extraction, multimodal indexing, and narrative synthesis to LLMs:

1. **Read-Only Deterministic Retrieval (`src/db_tools.py`):**
   - Opens all 8 `dataset/*.sqlite` databases in strict read-only URI mode (`?mode=ro`) and maps all 30 `campaign_id`s to `dataset/campaign_briefs/*.md`.
   - Enforces the `as_of` cutoff (`delivery_date <= as_of`, `reported_on <= as_of`, `effective_on <= as_of`) and deduplicates to the latest snapshot per `(delivery_id, event, stage)`, `(delivery_id, metric)`, and `(scope_id, ad_id)`.
   - Separates `eligible_scopes` (`eligible == 1`), `ineligible_scopes` (`eligible == 0`), and `peer_scopes` (`case_id IS NULL` for `ad_source == 'peer'`).
   - Classifies `pending` (`settles_on > as_of`) and `unavailable` (`count`/`numerator` is `None`, including open qualification reviews) without converting `None` to `0`, and builds `valid_source_ids` for deterministic citation checking.

2. **One-Time Media-Deduplicated Multimodal Indexer (`src/creative_indexer.py`):**
   - Indexes all 221 ads in `dataset/ads.sqlite` on `gemini-2.5-flash` (using `MEDIA_RESOLUTION_LOW` for videos), deduplicating VLM calls by `tuple(media_paths)` in `cache/media_cache.json`.
   - Splits `\n`-separated carousel paths into ordered `slide_breakdown` descriptions, aligns exact `video_segment_metrics` millisecond windows into `MM:SS` `measured_segments`, and extracts `detected_languages`, `opening_hook`, `product_demo_timing`, and `on_screen_text_verbatim`.

3. **Structured Rule Extraction + Deterministic Financial Solver (`src/agent.py`, `src/schemas.py`, `src/math_tools.py`):**
   - Wraps untrusted text (`question`, brief, creative evidence) in XML delimiters (`<client_question>`, `<campaign_brief>`, `<creative_evidence>`) and uses Pydantic v2 schemas (`ExtractedCaseRulesLLM`) to extract inline economic overrides, effective-dated shared caps, partial-cohort audits, placement gates (`approved_ad_ids`), and test pricing/timing parameters (skipping Step 2 via a deterministic pre-screen when unnecessary).
   - Python deterministically computes all 3 primary objectives (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), bidirectional `<=`/`>=` secondary guardrails, worst-case bounds for partially adjudicated cohorts, effective-dated shared caps, `remaining_capacity == 0` / `max_spend_usd == 0` lockouts, and integer `allocations_json` / `unallocated_budget_usd`.

4. **Deterministic Verifier & Multi-Provider Resilience (`src/verifier.py`, `src/telemetry.py`):**
   - Enforces schema validity, exact budget conservation (`sum(allocations) + unallocated == budget`), `null`-vs-`0` pending semantics, and `valid_source_ids` citation grounding, with at most **1** targeted repair turn.
   - Supports per-case disk caching (`--resume` enabled by default), per-case trace logging (`traces/{case_id}.json`), rate-limit pacing, and multi-provider rollover (`Gemini`, `OpenRouter`, `Groq`).

---

## 2. Setup Instructions

Requires **Python 3.10+** (verified on Python 3.14).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` to configure your API keys:
- `GEMINI_API_KEY`: Required for multimodal creative indexing (`src/creative_indexer.py`) and primary Gemini inference.
- `OPENROUTER_API_KEY` / `GROQ_API_KEY`: Optional fallback providers supported via `--provider auto|gemini|openrouter|groq` (default `auto`).
- `INDEXER_MODEL`: Defaults to `gemini-2.5-flash`.

---

## 3. Single Command to Reproduce `output.csv`

**From an extracted `code.zip` directory** (with `dataset/` present or symlinked in the directory or its parent):

```bash
python3 main.py
```

**From the repository root:**

```bash
python3 code/main.py
```

Key CLI flags on `main.py`: `--input`, `--output`, `--trace-dir`, `--cache-dir`, `--workers`, `--limit`, `--no-resume`, `--provider {auto,gemini,openrouter,groq}`, `--flash-lite-interval`, `--flash-interval`. If `cache/creative_index.json` is absent, `main.py` automatically invokes `src/creative_indexer.py`.

**Run the 14 unit tests:**

```bash
python3 tests/test_db_tools.py
python3 tests/test_math_tools.py
python3 tests/test_verifier.py
```

**Run the end-to-end evaluator:**

```bash
python3 evaluation/main.py --input dataset/marketing_requests.csv --output output.csv --trace-dir traces --report evaluation/evaluation.md
```

---

## 4. How Comparison Results & Creative Evidence Are Used

- **Multi-Delivery A/B Pooling vs. Confounding:** `src/db_tools.py` inspects `ab_tests.assignment_method` for every multi-delivery arm and sets `poolable=False` whenever roster contamination, household overlap, repeat shoppers, audience expansion, or open publisher checks are detected. `summarize_ab_tests()` pools spend/outcomes/secondary counts across deliveries **only** when `poolable=True`, surfacing unpooled deliveries and confounding reasons otherwise.
- **Citation & Comparison Sanitization:** `_sanitize_comparisons()` deterministically drops any `status: "analyzed"` entry whose `comparison_id` is absent from `ab_tests.sqlite` and ensures `status: "proposed"` entries carry `comparison_id: null`.
- **Proposed Test Feasibility:** `assess_proposed_test()` deterministically computes `estimated_cost_usd = 2 * media_per_arm_usd + setup_fee_usd`, compares it against post-rollout `unallocated_budget_usd` (`available_for_test_usd`, `fits_budget`), and checks `as_of + delivery_days + reporting_days <= review_date` (`fits_deadline`) without deducting proposed test costs from `unallocated_budget_usd`.
- **Creative Evidence:** Compacted `CreativeProfile` records (`opening_hook`, `product_demo_timing`, `measured_segments`, `slide_breakdown`, `on_screen_text_verbatim`, `detected_languages`) are passed to rule extraction and synthesis so creative recommendations cite exact `MM:SS–MM:SS` timestamps, slide numbers, or verbatim copy lines.

---

## 5. How the Evaluator Reviews Decisions

`evaluation/main.py` audits every output row across three pillars:
- **Evidence:** Verifies brief retrieval, `as_of` cutoff compliance, and that every cited `source_id` in `evidence_refs_json` and `creative_recommendations_json` exists in `dossier["valid_source_ids"]`.
- **Reasoning:** Recalculates all primary and secondary metrics from `dossier + extracted_rules` via `evaluate_candidates()`, verifying exact `(ad_variant_id, scope_id)` coverage, `meets_limit`, `null` pending values, and valid `comparison_id`s.
- **Decision:** Verifies budget conservation, scope eligibility, guardrail compliance (`meets_limit is True`), `remaining_capacity == 0` lockouts, and all scope/ad/shared spend caps.

Results:
- **37-sample validation gate** (vs. `dataset/sample_output.csv`): **`37/37` exact ground-truth allocation & unallocated-budget matches** (`33 PASS, 4 WARN, 0 FAIL`).
- **Final 500-case scored run** (`evaluation/evaluation.md`): **`489 PASS, 11 WARN, 0 FAIL`** (all 11 `WARN` cases resolved cleanly after 1 deterministic verifier repair turn).

---

## 6. Model Usage, Costs & Nondeterminism Notes

From `evaluation/usage_report.md` (combining the one-time multimodal creative indexer and the 500-case scored run):
- **Total Model Calls:** `1,072`
- **Total Tokens:** `5,941,654` (`5,434,722` input / `506,932` output)
- **Average Tokens per Request:** `11,883.3` (`500` scored requests)
- **Estimated Total Cost:** `$0.9438` (**`$0.001888` per request**)
- **Multi-Provider Breakdown:** Google Gemini (`gemini-2.5-flash`, `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`, `gemini-4-hydrogen`: 884 calls, `$0.9438`), OpenRouter (`meta/muse-ember-1.1:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`: 69 calls, `$0.0000`), and Groq (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`: 119 calls, `$0.0000`).

**Deterministic vs. Nondeterministic Behavior:**
- **100% Deterministic:** SQL retrieval, `as_of` cutoff filtering, KPI formulas, `<=`/`>=` guardrails, worst-case cohort bounds, cap-aware integer allocations, `unallocated_budget_usd`, A/B arm pooling, test feasibility math, and verifier checks.
- **Potentially Variable Across Fresh Uncached Re-runs:** Free-text `rationale` phrasing, `evidence_refs_json` detail wording, and edge-case LLM rule extraction or free-tier provider/model routing when free-tier daily quotas roll over.
