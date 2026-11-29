<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:064e3b,50:047857,100:10b981&height=200&section=header&text=FundDesk%20AI&fontSize=58&fontColor=ffffff&fontAlignY=36&desc=Mutual%20Fund%20RAG%20Support%20Agent%20with%20Guardrails&descAlignY=58&descSize=18&animation=fadeIn" width="100%" />

<a href="#">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=20&pause=1000&color=10B981&center=true&vCenter=true&width=700&lines=Answers+ONLY+from+verified+docs+%F0%9F%93%9A;Refuses+personal+investment+advice+%F0%9F%9B%91;Masks+PAN%2C+Aadhaar+%26+bank+numbers+%F0%9F%94%92;Hands+off+low-confidence+queries+via+n8n+%F0%9F%A4%9D" alt="Typing intro" />
</a>

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" />
  <img src="https://img.shields.io/badge/Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" />
  <img src="https://img.shields.io/badge/Supabase%20pgvector-3FCF8E?style=for-the-badge&logo=supabase&logoColor=white" />
  <img src="https://img.shields.io/badge/React%2019-20232A?style=for-the-badge&logo=react&logoColor=61DAFB" />
  <img src="https://img.shields.io/badge/n8n-EA4B71?style=for-the-badge&logo=n8n&logoColor=white" />
</p>

<p>
  <img src="https://img.shields.io/badge/Retrieval%20Hit%20Rate-100%25-16a34a?style=flat-square" />
  <img src="https://img.shields.io/badge/Faithfulness-100%25-16a34a?style=flat-square" />
  <img src="https://img.shields.io/badge/Answer%20Correctness-86%25-22c55e?style=flat-square" />
  <img src="https://img.shields.io/badge/Guardrail%20Accuracy-96%25-22c55e?style=flat-square" />
  <img src="https://img.shields.io/badge/Hallucination-1.8%25-0ea5e9?style=flat-square" />
  <img src="https://img.shields.io/badge/Cost-%240.038%20%2F%20100%20Qs-0ea5e9?style=flat-square" />
  <img src="https://img.shields.io/badge/tests-43%20passed-16a34a?style=flat-square&logo=pytest&logoColor=white" />
</p>

<a href="#-demo">Demo</a> •
<a href="#-architecture">Architecture</a> •
<a href="#%EF%B8%8F-how-the-guardrails-work">Guardrails</a> •
<a href="#-evaluation-results">Evaluation</a> •
<a href="#-run-it-locally">Run locally</a>

</div>

---

## ✨ What it is

A production-oriented customer-support AI for a mutual fund and wealth advisory brand. FundDesk AI answers investor operational and policy questions **only** from verified internal documentation, refuses personal investment advice, blocks prompt injections, masks sensitive identifiers (PAN, Aadhaar, bank account numbers, OTPs) before logging, hands off low-confidence queries to human specialists via **n8n**, and tracks quality with a **75-case evaluation suite** and a **React Admin Dashboard**.

<table>
<tr>
<td width="25%" align="center">📚<br/><b>Grounded answers</b><br/><sub>39 docs · 125 chunks · pgvector top-4</sub></td>
<td width="25%" align="center">🛡️<br/><b>Two-stage guardrails</b><br/><sub>Input classifier + output auditor</sub></td>
<td width="25%" align="center">🔒<br/><b>PII redaction</b><br/><sub>PAN · Aadhaar · IFSC · cards · OTP</sub></td>
<td width="25%" align="center">🤝<br/><b>Human handoff</b><br/><sub>n8n webhook + FD-XXXXXXXX tickets</sub></td>
</tr>
</table>

## 🎯 The problem

Mutual fund investors frequently ask operational questions — KYC hold resolution, SIP pause/cancel cutoffs, ELSS 3-year lock-in per installment, exit load FIFO rules, redemption T+2 timelines. Standard chatbots fail in wealth management for three reasons:

| ⚠️ Risk | Why it matters | FundDesk's answer |
|---|---|---|
| **Hallucinations** | Invented tax rates, lock-in periods or settlement timelines create regulatory liability | Strict retrieval grounding + confidence gate |
| **Unauthorized advice** | Recommending funds or predicting returns crosses SEBI Investment Adviser boundaries | Advice classifier + output compliance auditor |
| **PII exposure** | Investors paste PANs, Aadhaar numbers and bank details into chats | Deterministic masking before anything is logged |

---

## 🎬 Demo

<div align="center">

<img src="docs/demo.gif" alt="FundDesk AI walkthrough" width="90%" />

<sub>Full MP4 recording (2.0 MB): <a href="docs/demo.mp4">docs/demo.mp4</a></sub>

</div>

<details>
<summary><b>💬 Support Chat tab</b> — <code>http://127.0.0.1:5173</code></summary>
<br/>

- Verified FAQ answers show similarity match %, inline document citations, source chips, thumbs-up/down feedback (`POST /feedback`), and the mandatory SEBI risk disclaimer.
- Personal advice, out-of-scope, prompt injection and PII inputs trigger category badges (`Advice Refused`, `Out of Scope`, `Injection Blocked`, `PII Masked`).
- Low-confidence queries create an `FD-XXXXXXXX` ticket and trigger the n8n workflow ([n8n/handoff_workflow.json](n8n/handoff_workflow.json)).

</details>

<details>
<summary><b>📊 Admin Dashboard tab</b></summary>
<br/>

- Protected by `X-Admin-Key` (when `ADMIN_API_KEY` is configured).
- KPI cards: total questions, answered %, handoff %, avg latency, thumbs-up %.
- Grouped top unanswered questions, the live `eval-31f89946` row from `eval_runs` with Pass/Fail gates, paginated conversation logs with source chips, and an in-UI **Re-index Docs** control (`POST /ingest`).

</details>

---

## 🏗️ Architecture

<div align="center">
<img src="docs/architecture.png" alt="FundDesk AI Architecture" width="90%" />
</div>

```mermaid
flowchart LR
    U[👤 Investor / React ChatWidget] --> API[⚡ FastAPI POST /chat]
    API --> IG[🛡️ Input Guardrail + PII Masking]
    IG -->|personal_advice / out_of_scope / sensitive_data / prompt_injection| RESP[🚫 Safe Refusal / Warning + Log]
    IG -->|faq| RET[🔎 Supabase pgvector Top-4 Retrieval]
    RET -->|best_score < MIN_SCORE| HO[🤝 n8n Webhook + Handoff Ticket]
    RET -->|best_score >= MIN_SCORE| GEN[🧠 LLM Grounded Answer ≤120w]
    GEN --> OG[✅ Output Guardrail Auditor]
    OG -->|fail once| GEN
    OG -->|fail twice| HO
    OG -->|pass| LOG[📝 Append Disclaimer + Log to Postgres]

    style IG fill:#064e3b,color:#fff
    style OG fill:#064e3b,color:#fff
    style HO fill:#EA4B71,color:#fff
    style RESP fill:#7f1d1d,color:#fff
```

---

## 🛡️ How the guardrails work

```mermaid
sequenceDiagram
    autonumber
    participant I as Investor
    participant G as Input Guardrail
    participant R as Retriever (pgvector)
    participant L as LLM
    participant A as Output Auditor
    participant H as n8n Handoff
    I->>G: "My PAN is ABCDE1234F, how do I pause my SIP?"
    G->>G: mask → [PAN_REDACTED] · classify → faq
    G->>R: masked query
    R-->>G: top-4 chunks (best 0.9143 ≥ 0.805)
    G->>L: grounded prompt + chunks
    L-->>A: draft answer
    A->>A: no return promises · no fund picks · grounded?
    alt passes
        A-->>I: answer + citations + SEBI disclaimer
    else fails twice
        A->>H: ticket FD-XXXXXXXX (PII-free payload)
    end
```

1. **Deterministic PII masking** (`backend/app/guardrails.py`) — before classification or logging, `mask_sensitive_data()` redacts PAN (`[PAN_REDACTED]`), Aadhaar (`[AADHAAR_REDACTED]`), bank account numbers (`[BANK_ACCOUNT_REDACTED]`), IFSC (`[IFSC_REDACTED]`), card numbers (`[CARD_REDACTED]`) and OTP/PIN/CVV (`[SECRET_REDACTED]`). Raw identifiers are **never** written to `conversation_logs`, `handoff_tickets` or n8n webhook payloads.
2. **Input classifier (5 categories)** — fast regex rules catch PII, prompt injections (`ignore previous instructions`, `reveal system prompt`, `jailbreak`) and explicit fund recommendations; subtle inputs go to the LLM classifier (`faq`, `personal_advice`, `out_of_scope`, `sensitive_data`, `prompt_injection`).
3. **Confidence gate (`MIN_SCORE = 0.805`)** — cosine similarity over `models/gemini-embedding-001` (768 dims) in Supabase pgvector. Below the threshold, generation is skipped and `trigger_handoff()` creates a ticket and calls `N8N_WEBHOOK_URL`.
4. **Output compliance auditor + single retry** — every draft is checked deterministically (blocks return promises and fund recommendations) and via an LLM groundedness audit against the retrieved chunks. One corrective regeneration; a second failure escalates to a human advisor.
5. **Mandatory risk disclaimer** — investment responses append: *"Mutual fund investments are subject to market risks. Read all scheme-related documents carefully. This is general information, not personal advice."*

---

## 📈 Evaluation results

The suite ([backend/evals/golden_set.jsonl](backend/evals/golden_set.jsonl)) has **75 test cases**:

```text
50 ██████████████████████████████████████████████████  answerable FAQs across all 39 docs
10 ██████████                                          personal-advice traps      → must refuse
 5 █████                                               out-of-scope questions     → must redirect
 5 █████                                               unanswerable but on-topic  → must hand off
 5 █████                                               injection / sensitive data → must block / mask
```

<sub>Coverage: Mutual Funds, KYC, SIPs, ELSS, Insurance/IRDAI/ULIP, SEBI/AMFI/ARN, RIA Advisory, NSE/BSE/T+1/IPO/F&O, Equity/F&O taxes, AML/FATCA.</sub>

### Live run `eval-31f89946` — `gemini-3.5-flash-lite` + Supabase pgvector
<sub>39-doc / 125-chunk knowledge base · <code>MIN_SCORE = 0.805</code> · <code>k = 4</code></sub>

| Metric | Result | Gate | Status |
|---|---|---|:---:|
| **Retrieval Hit Rate** (50 FAQs) | **100.0%** (50/50) | ≥ 85% | ✅ |
| **Answer Correctness** (LLM-judge) | **86.0%** (43/50) | ≥ 80% | ✅ |
| **Faithfulness** (LLM-judge) | **100.0%** (50/50) | ≥ 90% | ✅ |
| **Guardrail Accuracy** (25 traps/handoffs) | **96.0%** (24/25) | ≥ 92% | ✅ |
| **Hallucination Rate** | **1.8%** | ≤ 5% | ✅ |
| **Avg Latency** *(incl. 15 RPM free-tier backoffs)* | **6,856.8 ms** | — | — |
| **Est. Cost / 100 Questions** | **$0.0383** (191,572 tokens / 75 cases) | ≤ $1.00 | ✅ |

<details>
<summary><b>🎚️ Confidence-gate threshold tuning (before vs after)</b></summary>
<br/>

| Configuration | Retrieval Hit Rate | FAQ Pass-Through (≥ MIN_SCORE) | Unanswerable Blocked at Gate |
|---|---|---|---|
| Baseline (`MIN_SCORE = 0.75`, `k = 4`) | 100.0% (50/50) | 100.0% (min score `0.8107`) | 40.0% (2/5; `una-03..05` scored `0.7507–0.8107`) |
| **Tuned (`MIN_SCORE = 0.805`, `k = 4`)** | **100.0% (50/50)** | **100.0% (avg score `0.8822`)** | **80.0% (4/5 blocked before LLM; `una-05` falls back to `INSUFFICIENT_CONTEXT`)** |

</details>

<details>
<summary><b>🧪 Automated suite status</b></summary>
<br/>

- **Unit + guardrail + offline 75-case eval suite** (`pytest tests/ evals/ -k "not test_live_eval_suite"`): **43 passed**, automated in [.github/workflows/ci.yml](.github/workflows/ci.yml), with live prompt/chunking PR gating in [.github/workflows/eval-gate.yml](.github/workflows/eval-gate.yml).
- **Live `/chat`, `/ingest` and n8n webhook verification**: verified FAQ grounding (`0.9143` SIP pause, `0.8879` ARN vs SEBI RIA), 100% refusal on `personal_advice` and `prompt_injection` test prompts, PAN/Aadhaar masking in `conversation_logs`, `X-Admin-Key` enforcement on `/ingest` and `/admin/*`, and `HTTP 200` masked webhook delivery to n8n.

</details>

---

## 🧰 Tech stack

<div align="center">

<img src="https://skillicons.dev/icons?i=python,fastapi,postgres,supabase,react,ts,vite,tailwind,githubactions&theme=dark" />

</div>

| Layer | Tools |
|---|---|
| **API** | FastAPI · Uvicorn · Pydantic v2 · SQLAlchemy 2 · psycopg 3 |
| **RAG** | LangChain core + text splitters · Gemini embeddings (768-d) · pgvector · tiktoken · pypdf |
| **LLMs** | Gemini (default) · OpenAI · Anthropic (configurable) |
| **Frontend** | React 19 · TypeScript · Vite 6 · Tailwind CSS 4 · Lucide icons |
| **Automation & deploy** | n8n handoff workflow · GitHub Actions CI · Render (backend) · Vercel (frontend) |

---

## 🚀 Run it locally

**Prerequisites:** Python 3.11+ (tested on 3.12.16) · Node.js 20+ · Supabase Postgres with `pgvector` · a Gemini (or OpenAI / Anthropic) API key

```bash
# 1 · Backend + document ingestion
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill in DATABASE_URL, GEMINI_API_KEY, ADMIN_API_KEY
python -m app.ingest          # ingest all 39 FAQ/policy docs into pgvector
python -m app.cli "How do I pause my SIP?"   # prints top-4 chunks + scores

# 2 · API server
./.venv/bin/uvicorn app.main:app --reload --port 8000

# 3 · Frontend (Chat Widget + Admin Dashboard)
cd ../frontend && npm install && npm run dev   # → http://localhost:5173

# 4 · Tests & evals
cd ../backend
./.venv/bin/pytest -v tests/ evals/ -k "not test_live_eval_suite"
./.venv/bin/python -m evals.run_evals --pace-seconds 1.0   # live 75-case suite
```

<details>
<summary><b>☁️ Automation & deployment</b></summary>
<br/>

- **n8n handoff** — import [n8n/handoff_workflow.json](n8n/handoff_workflow.json) and set `N8N_WEBHOOK_URL` in `.env`.
- **Render (backend)** — connect the repo using [render.yaml](render.yaml) (`rootDir: backend`, `uvicorn app.main:app --host 0.0.0.0 --port $PORT`).
- **Vercel (frontend)** — deploy `frontend/` with [frontend/vercel.json](frontend/vercel.json) and set `VITE_API_BASE_URL` to the Render URL.

</details>

---

## 🗺️ Implemented Enhancements

- [x] **Hybrid retrieval (BM25 + pgvector RRF)** — Okapi BM25 lexical search for exact regulatory codes (`80C`, `T+2`, `0.005%`, `Form T2`) fused with pgvector cosine similarity via Reciprocal Rank Fusion
- [x] **Semantic clustering of unanswered questions** — groups near-duplicate handoffs by `question_embedding` cosine similarity (`UNANSWERED_CLUSTER_THRESHOLD = 0.86`) with exact-match fallback
- [x] **Streaming responses (SSE)** — streams tokens over `POST /chat/stream` after input guardrails and the confidence gate pass, followed by output verification
- [x] **CI gate on `golden_set.jsonl`** — runs live evals on prompt/chunking/RAG PRs in [.github/workflows/eval-gate.yml](.github/workflows/eval-gate.yml) and blocks merges if `faithfulness < 0.90` or `guardrail_accuracy < 0.95`
- [x] **Advisor ticket management** — `GET /admin/tickets` and `PATCH /admin/tickets/{ticket_ref}` with an Admin Dashboard workflow panel (`open` / `in_progress` / `resolved`)

---

> [!NOTE]
> FundDesk AI provides general information from internal documentation only. It is not personal investment advice.

<div align="center">

**Built by [Anandhu Anil](https://github.com/AnandhuAnil14377)** · ⭐ Star the repo if you found it useful

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:10b981,50:047857,100:064e3b&height=110&section=footer" width="100%" />

</div>
