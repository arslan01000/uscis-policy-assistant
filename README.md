# USCIS Policy Assistant

An accuracy-first civic information assistant over official USCIS public documents.
Every answer is grounded in and cited to source documents; when the system isn't
confident, it refuses and defers to a licensed attorney. **Not legal advice.**

## Local setup

### 0. Prerequisites

- **Docker Desktop** (not currently installed on this machine) —
  download from <https://www.docker.com/products/docker-desktop/>, install, and
  launch it once so the `docker` CLI works. Alternative if you prefer homebrew +
  a lighter runtime: `brew install colima docker docker-compose && colima start`.
- **Python 3.11+** (for the app code, coming in the next step).

### 1. Start Postgres + pgvector

```bash
docker compose up -d
```

This starts Postgres 16 with the pgvector extension pre-created
(`db/init/01-extensions.sql` runs automatically on first start).
Data persists in a named volume (`pgdata`) across restarts.

Verify it's healthy:

```bash
docker compose ps                      # STATUS should say "healthy"
docker compose exec db psql -U postgres -d uscis_rag -c "SELECT extversion FROM pg_extension WHERE extname='vector';"
```

### 2. Configure environment

```bash
cp .env.example .env
```

Then open `.env` and fill in:

| Variable | Required | Where to get it |
|---|---|---|
| `ANTHROPIC_API_KEY` | ✅ | <https://console.anthropic.com/settings/keys> |
| `VOYAGE_API_KEY` | ✅ | <https://dashboard.voyageai.com/api-keys> (free tier is fine) |
| `DATABASE_URL` | ✅ | Already filled in — matches docker-compose defaults |
| `LANGSMITH_API_KEY` | optional | <https://smith.langchain.com> → Settings → API Keys; set `LANGSMITH_TRACING=true` to enable |

`.env` is git-ignored; never commit real keys.

### 3. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Run the smoke test

```bash
python -m uscis_assistant.smoke_test
```

This verifies env keys → database → Voyage embeddings → seeds a small labeled
fixture corpus → checks the Anthropic key → runs the agent on three questions
covering the three behaviors (cited answer, legal-advice refusal,
low-confidence refusal). If `ANTHROPIC_API_KEY` is missing or rejected, every
other check still runs and the test exits with a clear "blocked" message —
re-run it once the key is live.

### 5. Ingest the corpus

```bash
python -m uscis_assistant.ingest                  # Volume 12 + N-400/I-130/I-485 instructions
python -m uscis_assistant.ingest --limit-chapters 2 --forms N-400   # quick trial
```

Crawls uscis.gov only (volume page → part pages → chapter pages; all-forms →
form pages → instruction PDFs), chunks at section boundaries, embeds via
Voyage, and inserts with real `source_url` / `source_date` metadata. Re-running
is idempotent — already-stored chunks are skipped before embedding. Pages that
fail to fetch are skipped and listed in the final summary. The full run takes
~30–60 minutes on the Voyage free tier (3 requests/minute).

## Agent core (`uscis_assistant/`)

LangGraph flow: `triage → (search ↔ assess loop) → synthesize`.

- **triage** (Haiku) — refuses legal-advice-shaped and out-of-scope questions
  before any search; otherwise emits 1–3 search queries.
- **search** — Voyage embeddings + pgvector cosine search, deduped and ranked.
- **assess** (Haiku) — decides whether retrieval is sufficient; loops with
  refined queries (max 2 rounds) or refuses on low confidence.
- **synthesize** (Opus) — cited answer from retrieved chunks only. Cite-or-refuse
  is enforced *in code*: an answer without a `[n]` citation marker is converted
  to a refusal, and refusal/disclaimer text is fixed strings, not model output.

Usage:

```python
from uscis_assistant.agent import PolicyAgent
result = PolicyAgent().answer("What are the continuous residence requirements?")
print(result.text)      # answer + sources + disclaimer, or refusal with attorney referral
print(result.outcome)   # "answer" | "refuse_legal_advice" | "refuse_low_confidence" | "refuse_out_of_scope"
```

Deferred (per spec §3): corpus ingestion, RAGAS evals, CI gate, FastAPI service,
frontend, deploy.
