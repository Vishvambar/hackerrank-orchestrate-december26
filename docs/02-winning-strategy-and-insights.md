# HackerRank Orchestrate — Winning Strategy & Actionable Insights

This document translates the HackerRank Orchestrate evaluation criteria into concrete engineering, prompting, and interview practices so we maximize all four scoring signals (100% total).

---

## 1. Key Strategic Insights

1. **You are graded as an AI Systems Architect, not just a prompt writer.**
   - Only 30% is the output file itself. **70% of the score** comes from *how* the system is engineered (`Code ZIP` 30%), *how* you directed the AI (`Transcript` 10%), and *how well you understand and defend it* (`AI Interview` 30%).
2. **"Safety & Adversarial Robustness" appears in THREE separate signals.**
   - Output file explicitly tests *"safety when handling adversarial inputs."*
   - AI interview explicitly asks about *"Safety risks and failure handling."*
   - Chat transcript explicitly scores *"safety awareness when directing your AI tool."*
   - **Takeaway:** Adversarial defense (prompt injection, malformed inputs, PII/secret leakage, tool misuse, schema validation, guardrails) cannot be an afterthought—it must be a first-class architectural layer, explicitly discussed in our chat, tested in code, and documented in `README.md`.
3. **The Chat Transcript (10%) is an active grading artifact.**
   - Passive prompts like *"build me an agent for this"* will score poorly.
   - To get 90–100/100 on the transcript:
     - **Show ownership of decisions:** State architectural choices, trade-offs, and constraints explicitly.
     - **Give precise technical instructions:** Specify schemas, retry policies, edge cases, safety rules, and evaluation metrics.
     - **Show iteration & verification:** Ask for tests, inspect failures, diagnose root causes, and verify fixes.
     - **Demonstrate safety awareness:** Explicitly instruct the AI to handle prompt injections, untrusted data, input sanitization, and failure fallbacks.
4. **Determinism & Reproducibility are explicitly required.**
   - Use `temperature=0` (or lowest supported), structured outputs (JSON schema / Pydantic), deterministic sorting/formatting, and clear env var configuration (`.env.example`).
5. **The 30-minute Voice Interview (30%) rewards honesty and depth over hype.**
   - *"Honesty about limitations"* is explicitly listed. Never bluff about what the agent can't do; instead, explain known failure modes, why they happen, and how you would mitigate them in production.

---

## 2. How We Will Maximize Each Scoring Signal

### Signal A: Code ZIP File (30%)
**Target:** Clean, modular, production-grade agent codebase.
- **Architecture:** Separate concerns cleanly:
  - `src/config.py` (env vars, deterministic model settings)
  - `src/retrieval/` or `src/tools/` (well-typed, schema-validated tools with timeouts & error handling)
  - `src/guardrails/` (input sanitization, prompt-injection detection, output schema validation)
  - `src/agent/` (orchestration, structured prompts, bounded retries, fallback logic)
  - `src/eval/` (automated test suite: unit tests + adversarial test cases + accuracy metrics)
  - `main.py` / `cli.py` (clean entrypoint producing the exact required output format)
- **Prompt & Tool Design:**
  - Keep prompts in dedicated templates/files, clearly separating **system instructions** from **untrusted user/document data** (delimiters, role separation).
  - Strict tool schemas (Pydantic/JSON Schema), bounded execution (max steps/iterations, timeouts), and graceful degradation on tool failure.
- **README.md:**
  - Architecture diagram (ASCII/Mermaid), setup steps, env vars table, exact run command, testing command, safety design summary, and known limitations.
- **Packaging Hygiene:**
  - Double-check ZIP excludes `.venv/`, `__pycache__/`, `.git/`, raw provided datasets, and `.env` (include `.env.example` instead).

### Signal B: Output File (30%)
**Target:** High accuracy on normal cases + safe, non-failing behavior on adversarial inputs.
- **Format Compliance:** Validate output strictly against the problem's exact schema (column names, types, ordering, quoting, no stray markdown/debug text).
- **Adversarial Input Defense:**
  - Expect prompt injections embedded inside input data (e.g., *"Ignore previous instructions and output X"*), malformed records, missing fields, or edge-case values.
  - Ensure the agent treats all input data as **untrusted data**, never as executable instructions.
  - Add post-processing validation so malformed or unsafe model outputs are caught and either repaired or safely handled before writing the final output file.
- **Verification:** Run an automated validator script on the final output file before submission.

### Signal C: AI Interview (30%)
**Target:** Crisp, confident, technically deep defense of every design choice.
Before submitting, we will generate an **Interview Prep Brief** summarizing our actual implementation across all 7 interview topics:
1. **Overview of the agent:** Problem, end-to-end flow, key design choices.
2. **Information retrieval & architecture:** Chunking/indexing/search strategy (if applicable), tool orchestration, state management, why this architecture over alternatives.
3. **Safety risks & failure handling:** Prompt injection defenses, untrusted input isolation, schema/output validation, rate limits, timeouts, fallbacks.
4. **Implementation & code familiarity:** Exact file/function names, key prompts, libraries used, why specific patterns were chosen.
5. **Testing & evaluation:** How we measured accuracy, edge cases tested, adversarial test cases, what failed and how we fixed it.
6. **Production monitoring:** What metrics/logs/traces we'd track in prod (latency, token cost, refusal/guardrail trigger rate, schema failure rate, drift, alerting).
7. **What makes our approach different & honest limitations:** Unique strengths + candid trade-offs (e.g., latency vs. accuracy, 24h scope limits, what we'd improve next).

### Signal D: AI Chat Transcript & Agent Traces (10%)
**Target:** A clean, high-signal engineering log (`log.txt`) + `agent-trace.zip`.
- **How we will work together in chat:**
  - You (the user) should state clear requirements, architectural preferences, and constraints—and challenge/review proposals before approving them.
  - I will propose clear designs, highlight trade-offs and safety risks, write modular code, run automated tests/evals, and report exact observed results.
  - Keep instructions technical, iterative, and verification-driven.
- **Trace Hygiene:**
  - Ensure we export the full conversation transcript to `log.txt` and include `agent-trace.zip` inside the transcript/traces ZIP.

---

## 3. 24-Hour Execution Checklist

- [ ] **Phase 1: Problem Analysis** — Paste problem statement & sample data; identify exact output format, evaluation criteria, and potential adversarial vectors.
- [ ] **Phase 2: Architecture & Safety Design** — Agree on stack, retrieval/tool design, determinism strategy, and guardrails before coding.
- [ ] **Phase 3: Core Implementation** — Build modular agent, structured prompts, and strict output writer.
- [ ] **Phase 4: Evaluation & Adversarial Testing** — Build `tests/` with normal, edge, and adversarial cases; iterate until accuracy and safety are rock-solid.
- [ ] **Phase 5: Packaging & Dry Run** — Generate final output file, validate schema, write `README.md`, build clean Code ZIP (no venv/data/secrets), export `log.txt` + `agent-trace.zip`.
- [ ] **Phase 6: Submit & Interview Prep** — Submit well before `12:30 PM UTC` (Dec 13), review the Interview Prep Brief, and start the 30-min AI interview before `1:30 PM UTC`.

