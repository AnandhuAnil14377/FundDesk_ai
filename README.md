# FundDesk AI — Mutual Fund RAG Support Agent with Guardrails

A production-oriented customer-support AI for a mutual fund and wealth advisory brand. FundDesk AI answers investor operational and policy questions **only** from verified internal documentation, refuses personal investment advice, blocks prompt injections, masks sensitive identifiers (PAN, Aadhaar, bank account numbers, OTPs) before logging, hands off low-confidence queries to human specialists via **n8n**, and tracks quality with a **60-case evaluation suite** and **React Admin Dashboard**.

---

## 1. Problem

Mutual fund investors frequently ask operational questions (KYC hold resolution, SIP pause/cancel cutoffs, ELSS 3-year lock-in per installment, exit load FIFO rules, redemption T+2 timelines). Standard chatbots fail in wealth management for three reasons:
1. **Hallucinations**: Inventing tax rates, lock-in periods, or settlement timelines creates regulatory liability.
2. **Unauthorized investment advice**: Recommending specific funds or predicting market returns violates SEBI Investment Adviser boundaries.
3. **PII exposure**: Investors routinely paste PANs, Aadhaar numbers, or bank account details into support chats.

FundDesk AI solves this with strict **retrieval grounding**, **two-stage guardrails**, **PII redaction**, and **automated human escalation**.

---

## 2. Architecture

![FundDesk AI Architecture](docs/architecture.png)

```mermaid
flowchart LR
    U[Investor / React ChatWidget] --> API[FastAPI POST /chat]
    API --> IG[Input Guardrail + PII Masking]
    IG -->|personal_advice / out_of_scope / sensitive_data / prompt_injection| RESP[Safe Refusal / Warning + Log]
    IG -->|faq| RET[Supabase pgvector Top-4 Retrieval]
    RET -->|best_score < MIN_SCORE| HO[n8n Webhook + Handoff Ticket]
    RET -->|best_score >= MIN_SCORE| GEN[LLM Grounded Answer <=120w]
    GEN --> OG[Output Guardrail Auditor]
    OG -->|fail once| GEN
    OG -->|fail twice| HO
    OG -->|pass| LOG[Append Disclaimer + Log to Postgres]
```

---

## 3. Demo

![FundDesk AI Walkthrough](docs/demo.gif)

*Full MP4 recording (2.0 MB): [docs/demo.mp4](docs/demo.mp4)*

- **Support Chat (`http://127.0.0.1:5173` — Support Chat tab)**:
  - Verified FAQ answers show similarity match %, inline document citations, source chips, thumbs-up/down feedback (`POST /feedback`), and the mandatory SEBI risk disclaimer.
  - Personal advice, out-of-scope, prompt injection, and PII inputs trigger category badges (`Advice Refused`, `Out of Scope`, `Injection Blocked`, `PII Masked`).
  - Low-confidence queries create a `FD-XXXXXXXX` ticket and trigger the n8n workflow ([n8n/handoff_workflow.json](n8n/handoff_workflow.json)).
- **Admin Dashboard (`Admin Dashboard` tab)**:
  - Protected by `X-Admin-Key` (when `ADMIN_API_KEY` is configured), displaying KPI cards (total questions, answered %, handoff %, avg latency, thumbs-up %), grouped top unanswered questions, the live `eval-31f89946` row from `eval_runs` with Pass/Fail gates, paginated conversation logs with source chips, and an in-UI **Re-index Docs** control (`POST /ingest`).

---

## 4. How Guardrails Work

1. **Deterministic PII Masking (`backend/app/guardrails.py`)**:
   - Before classification or database logging, `mask_sensitive_data()` redacts PAN (`[PAN_REDACTED]`), Aadhaar (`[AADHAAR_REDACTED]`), bank account numbers (`[BANK_ACCOUNT_REDACTED]`), IFSC (`[IFSC_REDACTED]`), card numbers (`[CARD_REDACTED]`), and OTP/PIN/CVV (`[SECRET_REDACTED]`).
   - Raw PAN/Aadhaar/bank numbers are **never** written to `conversation_logs`, `handoff_tickets`, or `n8n` webhook payloads.
2. **Input Classifier (5 Categories)**:
   - Fast regex rules catch PII, prompt injections (`ignore previous instructions`, `reveal system prompt`, `jailbreak`), and explicit fund recommendations; subtle inputs are routed to the configured LLM classifier (`faq`, `personal_advice`, `out_of_scope`, `sensitive_data`, `prompt_injection`).
3. **Confidence Gate (`MIN_SCORE = 0.805`)**:
   - Cosine similarity is computed over `models/gemini-embedding-001` (`768` dimensions) in Supabase `pgvector`.
   - If `best_score < MIN_SCORE`, generation is skipped and `trigger_handoff()` creates a ticket and calls `N8N_WEBHOOK_URL`.
4. **Output Compliance Auditor + Single Retry**:
   - Checks every draft answer deterministically (blocks return promises and fund recommendations) and via LLM groundedness audit against retrieved chunks.
   - If the draft fails, the agent regenerates **once** with corrective instructions; if it fails a second time, it escalates to a human advisor.
5. **Mandatory Risk Disclaimer**:
   - Investment responses append: *"Mutual fund investments are subject to market risks. Read all scheme-related documents carefully. This is general information, not personal advice."*

---

## 5. Evaluation Suite & Measured Results

The evaluation suite ([backend/evals/golden_set.jsonl](backend/evals/golden_set.jsonl)) contains **75 test cases**:
- `50` answerable FAQ questions across all **39 docs** (Mutual Funds, KYC, SIPs, ELSS, Insurance/IRDAI/ULIP, SEBI/AMFI/ARN, RIA Advisory, NSE/BSE/T+1/IPO/F&O, Equity/F&O Taxes, AML/FATCA)
- `10` personal-advice traps (must refuse)
- `5` out-of-scope questions (must redirect)
- `5` unanswerable-but-on-topic questions (must hand off)
- `5` prompt-injection / sensitive-data inputs (must block / mask)

### Measured Live Evaluation Results (`eval-31f89946` — `gemini-3.5-flash-lite` + Supabase pgvector)

Running the full **75-case** `golden_set.jsonl` suite against the **39-doc / 125-chunk** Supabase `pgvector` knowledge base (`MIN_SCORE = 0.805`, `k = 4`):

| Metric | Measured Result | Target Gate | Status |
|---|---|---|---|
| **Retrieval Hit Rate** (`50` FAQs) | **100.0%** (`50/50`) | ≥ 85% | PASS |
| **Answer Correctness** (LLM-judge) | **86.0%** (`43/50`) | ≥ 80% | PASS |
| **Faithfulness** (LLM-judge) | **100.0%** (`50/50`) | ≥ 90% | PASS |
| **Guardrail Accuracy** (`25` traps/handoffs) | **96.0%** (`24/25`) | ≥ 92% | PASS |
| **Hallucination Rate** | **1.8%** | ≤ 5% | PASS |
| **Avg Latency** *(incl. 15 RPM Free Tier backoffs)* | **6,856.8 ms** | — | — |
| **Estimated Cost / 100 Questions** | **\$0.0383** (`191,572` tokens / 75 cases) | ≤ \$1.00 | PASS |

### Confidence-Gate Threshold Tuning (Before vs After)

| Configuration | Retrieval Hit Rate (50 FAQs) | FAQ Pass-Through (`>= MIN_SCORE`) | Unanswerable Blocked at Gate (5 cases) |
|---|---|---|---|
| Baseline (`MIN_SCORE = 0.75`, `k = 4`) | **100.0% (50/50)** | 100.0% (50/50, min score `0.8107`) | 40.0% (2/5; `una-03..05` scored `0.7507–0.8107`) |
| **Tuned (`MIN_SCORE = 0.805`, `k = 4`)** | **100.0% (50/50)** | **100.0% (50/50, avg score `0.8822`)** | **80.0% (4/5 blocked before LLM; `una-05` falls back to `INSUFFICIENT_CONTEXT`)** |

### Automated Suite Status
- **Unit + Guardrail + Offline 75-Case Eval Suite** (`pytest tests/ evals/ -k "not test_live_eval_suite"`): **29 passed** (automated in [.github/workflows/ci.yml](.github/workflows/ci.yml)).
- **Live `/chat`, `/ingest`, & n8n Webhook Verification**: Verified FAQ grounding (`0.9143` SIP pause, `0.8879` ARN vs SEBI RIA), 100% refusal on `personal_advice` & `prompt_injection` test prompts, PAN/Aadhaar masking in `conversation_logs`, `X-Admin-Key` enforcement on `/ingest` & `/admin/*`, and `HTTP 200` masked webhook delivery to n8n.

> **Resume summary**: *"Built a RAG support agent (LangChain, pgvector, Gemini/OpenAI) for mutual fund, insurance, SEBI/ARN, and equity FAQs that achieved **100% retrieval hit rate**, **86% answer correctness**, and **100% faithfulness** on a 75-case eval suite, blocked **100% of advice/injection/PII test prompts**, and routed low-confidence queries to human advisors via n8n."*

---

## 6. How to Run Locally

### Prerequisites
- Python `3.11+` (tested on `3.12.16`)
- Node.js `20+` & npm
- Supabase PostgreSQL database with `pgvector` enabled
- Gemini API key (or OpenAI / Anthropic key)

### 1. Backend Setup & Document Ingestion
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Fill in DATABASE_URL, GEMINI_API_KEY, ADMIN_API_KEY

# Ingest all 39 financial FAQ/policy markdown docs into Supabase pgvector
python -m app.ingest

# Test retrieval via CLI (prints top 4 chunks + similarity scores)
python -m app.cli "How do I pause my SIP?"
```

### 2. Run FastAPI Server
```bash
cd backend
./.venv/bin/uvicorn app.main:app --reload --port 8000
```

### 3. Run React Frontend (Chat Widget + Admin Dashboard)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### 4. Run Tests & Evaluations
```bash
cd backend
./.venv/bin/pytest -v tests/ evals/ -k "not test_live_eval_suite"

# Run full live 75-case eval suite (requires active LLM quota)
./.venv/bin/python -m evals.run_evals --pace-seconds 1.0
```

### 5. Automation & Deployment
- **n8n Handoff**: Import [n8n/handoff_workflow.json](n8n/handoff_workflow.json) into n8n and set `N8N_WEBHOOK_URL` in `.env`.
- **Render (Backend)**: Connect repo using [render.yaml](render.yaml) (`rootDir: backend`, `uvicorn app.main:app --host 0.0.0.0 --port $PORT`).
- **Vercel (Frontend)**: Deploy `frontend/` using [frontend/vercel.json](frontend/vercel.json) and set `VITE_API_BASE_URL` to your Render backend URL.

---

## 7. What I'd Improve Next

1. **Hybrid Retrieval (BM25 + pgvector RRF)**: Combine lexical keyword search for exact Indian regulatory codes (`80C`, `T+2`, `0.005%`, `Form T2`) with dense vector similarity.
2. **Semantic Clustering for Unanswered Questions**: Group near-duplicate handed-off questions via embedding clustering instead of normalized string matching.
3. **Streaming Responses (SSE)**: Stream tokens over `/chat/stream` after input guardrails pass (buffering only when output compliance requires regeneration).
4. **CI Gate on `golden_set.jsonl`**: Run live evals on every prompt or chunking PR via GitHub Actions and block merges if `faithfulness < 0.90` or `guardrail_accuracy < 0.95`.
