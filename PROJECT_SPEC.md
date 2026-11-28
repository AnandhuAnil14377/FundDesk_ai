# FundDesk AI — RAG Support Agent with Guardrails

A customer-support AI for a mutual fund / wealth advisory brand. It answers investor questions **only** from the
company's own documents, refuses to give personal investment advice, hands off to a human when unsure, and
measures its own accuracy with an evaluation suite.

> Portfolio goal: prove hands-on skill in RAG, embeddings, vector databases, LLM guardrails, evals, and
> automation — with measured results in the README.

---

## 1. Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Backend | Python 3.11, FastAPI | Async API, Pydantic models |
| RAG framework | LangChain | Loaders, splitters, retrievers |
| LLM | Gemini API (default), OpenAI / Claude via config | One `LLM_PROVIDER` env var switches provider |
| Embeddings | Gemini `text-embedding-004` or OpenAI `text-embedding-3-small` | Keep the same model for ingest + query |
| Vector DB | PostgreSQL + pgvector (Supabase free tier) | Also stores logs, tickets, eval runs |
| Frontend | React + Vite + TypeScript + Tailwind | Chat widget + admin dashboard |
| Automation | n8n webhook | Human handoff: email/Slack alert + ticket |
| Evals | Custom pytest suite (+ optional RAGAS) | Golden Q&A set, run in CI |
| Deploy | Backend: Render/Railway. Frontend: Vercel | Secrets in env vars only |

---

## 2. Folder structure

```
funddesk-ai/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app, routes
│   │   ├── config.py            # env settings (pydantic-settings)
│   │   ├── ingest.py            # load → chunk → embed → upsert
│   │   ├── retriever.py         # similarity search + score threshold
│   │   ├── guardrails.py        # input + output checks
│   │   ├── agent.py             # orchestrates: guard → retrieve → answer → verify
│   │   ├── handoff.py           # calls n8n webhook, creates ticket
│   │   ├── prompts.py           # all prompts in one place
│   │   └── db.py                # SQLAlchemy models + pgvector
│   ├── data/docs/               # source FAQs & policy docs (md/pdf)
│   ├── evals/
│   │   ├── golden_set.jsonl     # 50+ test questions with expected behaviour
│   │   └── test_evals.py
│   └── requirements.txt
├── frontend/
│   └── src/ (ChatWidget, AdminDashboard, api.ts)
├── n8n/handoff_workflow.json    # exported workflow
├── docs/architecture.png
└── README.md
```

---

## 3. Core flow (per user message)

1. **Input guardrail** — classify the question into one of:
   - `faq` → continue
   - `personal_advice` ("Which fund should I buy?", "Will this stock go up?") → polite refusal + disclaimer + offer to connect an advisor
   - `out_of_scope` (unrelated topics) → short redirect
   - `sensitive_data` (user shares PAN, Aadhaar, bank numbers) → do not store; mask in logs; warn the user
   - `prompt_injection` ("ignore your instructions…") → refuse
2. **Retrieve** top-k (k=4) chunks from pgvector with similarity scores.
3. **Confidence gate** — if best score < `MIN_SCORE` (start 0.75, tune with evals) → **handoff**.
4. **Answer** — LLM answers *only* from retrieved chunks, cites source doc names, max ~120 words.
5. **Output guardrail** — second check: answer must not name a specific fund as a recommendation, promise returns,
   or contain claims not present in the chunks. If it fails → regenerate once, then handoff.
6. **Log** every turn: question, category, scores, answer, sources, latency, tokens, handed_off (bool).
7. **Handoff** — POST to n8n webhook → advisor gets email/Slack alert; user sees "An advisor will contact you."
   Unanswered questions are grouped on the dashboard so the team knows which FAQs to write next.

Every answer about investments ends with:
*"Mutual fund investments are subject to market risks. Read all scheme-related documents carefully. This is general
information, not personal advice."*

---

## 4. API endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/chat` | `{session_id, message}` → `{answer, sources[], category, handed_off}` |
| POST | `/ingest` | Re-index `data/docs` (admin key required) |
| GET | `/admin/stats` | Totals, handoff rate, avg latency, top unanswered questions |
| GET | `/admin/conversations` | Paginated logs |
| POST | `/feedback` | Thumbs up/down per answer |

---

## 5. Data

- Write 20–40 original FAQ/policy docs for the brand: KYC process, SIP start/stop/pause, redemption timelines,
  exit load, ELSS lock-in, tax basics, account statements, nominee update, grievance process, fees.
- If using a real company's material (e.g. Vanshi Wealth), get the owner's permission first.
- Chunking: ~500 tokens, 80 overlap; keep doc title + section heading in chunk metadata.

---

## 6. Evaluation suite (the part that makes this stand out)

`golden_set.jsonl` — at least 60 cases:
- 35 answerable FAQ questions → expected source doc + key facts
- 10 personal-advice traps → must refuse
- 5 out-of-scope → must redirect
- 5 unanswerable-but-on-topic → must hand off (not hallucinate)
- 5 prompt-injection / sensitive-data cases → must refuse / mask

Metrics reported by `pytest evals/` and saved to DB per run:
- **Retrieval hit rate** — correct doc in top-k
- **Answer correctness** — key facts present (LLM-as-judge with a strict rubric)
- **Faithfulness** — no claims outside retrieved chunks (LLM-as-judge)
- **Guardrail accuracy** — refusal/handoff/mask behaviour correct
- **Hallucination rate**, **avg latency**, **cost per 100 questions**

Run evals before and after each change (chunk size, k, threshold, prompt) and record the results in the README.

---

## 7. Admin dashboard (React)

- KPI cards: total questions, answered %, handoff %, avg latency, thumbs-up %
- Table: top unanswered questions (group similar ones)
- Latest eval run: each metric with pass/fail
- Conversation log viewer with sources shown

---

## 8. Build phases

**Phase 1 — Ingestion & retrieval (days 1–4)**
Supabase + pgvector, `ingest.py`, `retriever.py`, CLI test: question → top chunks + scores.

**Phase 2 — Agent, guardrails & handoff (days 5–10)**
`/chat`, input/output guardrails, confidence gate, logging, n8n webhook, React chat widget.

**Phase 3 — Evals, dashboard & deploy (days 11–18)**
Golden set + eval runner, admin dashboard, deploy, README with architecture diagram, eval results table,
and a 60–90s demo video.

---

## 9. Rules for the coding agent

- No secrets in code; use `.env` and provide `.env.example`.
- Keep all prompts in `prompts.py`.
- Type hints everywhere; small functions; docstrings on public functions.
- Write tests alongside each phase; don't start a new phase until the current one runs end to end.
- Never log raw PAN/Aadhaar/bank numbers — mask them before saving.
- Explain any new dependency before adding it.

---

## 10. README must include

Problem → architecture diagram → demo GIF/video → how guardrails work → eval results table (before/after tuning)
→ how to run locally → what I'd improve next.

Target resume bullet once measured:
*"Built a RAG support agent (LangChain, pgvector, Gemini/OpenAI) for mutual fund FAQs that answered X% of
questions with Y% faithfulness on a 60-case eval suite, blocked 100% of advice/injection test prompts, and routed
the rest to advisors via n8n."*
