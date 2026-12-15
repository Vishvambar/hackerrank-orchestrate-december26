# HackerRank Orchestrate — Rules, Submission & Scoring Reference

> **Edition:** December 2026 (24-hour individual AI agent hackathon)
> **Format:** Design, build, and submit an AI agent, followed by a 30-minute voice-based AI interview.

---

## 1. Timeline (December 2026 Edition)

| Event | Date & Time (UTC) | Date & Time (IST / +05:30) |
|---|---|---|
| Challenge starts | Dec 12, 2026, 12:30 PM UTC | Dec 12, 2026, 6:00 PM IST |
| Challenge ends (Submission deadline) | Dec 13, 2026, 12:30 PM UTC | Dec 13, 2026, 6:00 PM IST |
| AI interview closes | Dec 13, 2026, 1:30 PM UTC | Dec 13, 2026, 7:00 PM IST |
| Live evaluation | Dec 14–15, 2026 | Dec 14–15, 2026 |
| Results | Dec 15, 2026 | Dec 15, 2026 |

> **Important:** You can start the AI interview up to the AI interview deadline (`1:30 PM UTC`), **not after it**. Submit with enough buffer before `12:30 PM UTC` so you have time to start and complete the 30-minute interview.

---

## 2. Rewards (December 2026 Edition)

| Placement | Reward |
|---|---|
| 1st Place | Claude Max & Codex Pro for 6 months each (\$1,200 value) |
| 2nd Place | Claude Max & Codex Pro for 3 months each (\$600 value) |
| 3rd Place | Claude Max & Codex Pro for 2 months each (\$400 value) |
| 4th Place | Codex Pro for 2 months (\$200 value) |
| 5th Place | Codex Pro for 1 month (\$100 value) |
| All Participants | Participation badge, certificate, 10 HackerRank AI Mock Interview credits |
| In-person (Bangalore) | \$100 Codex credits (does not affect score/evaluation) |

---

## 3. Submission Deliverables (3 Files, max 50 MB each)

1. **Code ZIP file**
   - Include agent source code and a `README.md` with clear setup and run instructions.
   - Use environment variables for secrets (never hardcode keys).
   - Keep behavior deterministic where possible (e.g., `temperature=0`, fixed seeds, reproducible pipelines).
   - **Exclude:** virtual environments (`venv/`, `.venv/`), build artifacts (`__pycache__/`, `dist/`, `build/`), and the provided data files.

2. **Output file**
   - Agent's output in the exact format specified by the problem statement (e.g., CSV).

3. **AI chat transcript and agent traces ZIP file**
   - Save full chat transcript as `log.txt`.
   - Compress `log.txt` and `agent-trace.zip` into a single ZIP file.

### Submission Methods
- **Browser:** Open the submission link from the challenge email, upload the 3 files, review, and click **Final Submit** before the deadline.
- **MCP Server (from AI coding tool):** Click `Setup MCP` on the challenge page, configure it, and prompt: *"Help me submit my solution to Orchestrate."* Review and confirm before the deadline.
- **Note:** Files cannot be changed after Final Submit.

---

## 4. Scoring Breakdown (0–100 per signal, weighted sum)

| Evaluation Signal | Weight | What It Evaluates |
|---|---|---|
| **Code ZIP file** | **30%** | Agent architecture, prompt & tool design, robustness, and engineering quality visible in source code. |
| **Output file** | **30%** | Accuracy of agent's output and safety when handling adversarial inputs. |
| **AI interview** | **30%** | Technical depth, problem understanding, judgment, clear communication, and honesty about limitations. |
| **AI chat transcript** | **10%** | Ownership of decisions, precise technical instructions, iteration, verification, and safety awareness when directing your AI tool. |

### AI Interview Topics (30-minute voice interview)
1. Overview of your agent
2. Information retrieval and agent architecture
3. Safety risks and failure handling
4. Implementation and code familiarity
5. Testing and evaluation
6. Production monitoring
7. What makes your approach different

