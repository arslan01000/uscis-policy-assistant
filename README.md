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
- **Python 3.11+**.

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

## Querying the DB from Claude Code (Postgres MCP)

[.mcp.json](.mcp.json) configures a read-only Postgres MCP server
(`@modelcontextprotocol/server-postgres`) so Claude Code can query `uscis_rag`
directly. It resolves the connection string from `DATABASE_URL`, falling back to
the local default. To use the exact value from `.env`, export it before
launching Claude Code:

```bash
set -a; source .env; set +a
```

MCP servers load when the Claude Code session (re)connects — after that, a
`query` tool backed by this server is available. Verified working:
`SELECT count(*) FROM chunks` → 705.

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

## Eval harness (RAGAS)

A fixed test set of 25 Q&A pairs ([eval_dataset.py](uscis_assistant/eval_dataset.py)) —
18 answerable questions with ground-truth answers written from the real source
text, plus 7 questions the guardrails must refuse (4 legal-advice, 3
out-of-corpus). Two tracks:

- **Answerable → RAGAS**: faithfulness, answer relevancy, context precision,
  context recall, judged by Claude with Voyage embeddings.
- **Refusals → guardrail accuracy**: legal-advice questions must be refused at
  triage, out-of-corpus questions refused for low confidence (deterministic
  check, since RAGAS answer metrics don't apply to a refusal).

RAGAS 0.2 pins an old langchain stack that conflicts with the app's langgraph,
so scoring runs in an isolated venv while the agent phase runs in the app venv;
the phases hand off via a JSON file. One-time setup of the eval venv:

```bash
python3 -m venv .venv-eval
.venv-eval/bin/pip install -r requirements-eval.txt
```

Run it:

```bash
python -m uscis_assistant.eval                 # full set (slow: Voyage free tier is 3 req/min)
python -m uscis_assistant.eval --limit 2       # quick smoke over a small subset
python -m uscis_assistant.eval --skip-ragas    # agent + guardrail track only, no scoring
```

Every printed number comes from the actual run. Outputs land in `eval_out/`
(`samples.json`, `scores.json`).

### CI eval gate

[.github/workflows/eval.yml](.github/workflows/eval.yml) runs on every push and
pull request. It spins up a Postgres + pgvector service container, seeds a
**fixed committed corpus fixture** ([ci_fixture.json](uscis_assistant/ci_fixture.json),
38 real chunks with embeddings baked in — no uscis.gov crawl, deterministic),
and runs the eval gate:

```bash
python -m uscis_assistant.seed_ci          # load the fixture (no Voyage, no network)
python -m uscis_assistant.eval --ci --gate # small subset, gated
```

The build **fails** if any of these regress:
- faithfulness `< EVAL_MIN_FAITHFULNESS` (default **0.85**, set in the workflow env),
- any answerable question is refused,
- any refusal-case question is answered,
- expected-source-URL retrieval is below 100%,
- a refusal lands in the wrong category.

`--ci` uses a 6-answerable + 4-refusal subset and skips answer relevancy (the
only embeddings-dependent metric — the gate doesn't need it), so CI makes only a
handful of Voyage calls. The real metrics print in the CI log, so a passing run
shows the numbers.

**Required GitHub secrets** — add these under **Settings → Secrets and variables
→ Actions → New repository secret** (never commit them):

| Secret | Value |
|---|---|
| `ANTHROPIC_API_KEY` | your Anthropic API key (`sk-ant-…`) |
| `VOYAGE_API_KEY` | your Voyage API key (`pa-…`) |

To regenerate the fixture after re-ingesting the corpus:
`python -m uscis_assistant.eval` (full run) then
`PYTHONPATH=. python tools/build_ci_fixture.py`.

## Web app (FastAPI + minimal UI)

```bash
pip install -r requirements.txt
uvicorn uscis_assistant.api:app --reload      # http://localhost:8000
```

| Endpoint | Purpose |
|---|---|
| `GET /` | Chat UI ([web/index.html](web/index.html)) — answers, expandable verbatim sources, refusal states |
| `POST /api/ask` | `{"question": "..."}` → outcome, answer, cited sources (each with URL, date, verbatim text) |
| `GET /api/export/{id}` | **Attorney-export PDF**: question, answer, verbatim cited passages + URLs, disclaimer |
| `GET /health` | Liveness (no keys/DB needed) |
| `GET /api/docs` | OpenAPI docs |

Exports are built only from server-cached answers, so a PDF can't be forged by
the client. Cost guards for a public demo on a paid key: per-IP limit
(`RATE_LIMIT_PER_MIN`, default 5), global daily cap (`DAILY_QUESTION_CAP`,
default 200), 500-char question limit, one agent call at a time.

Tests (stubbed agent — no keys, DB, or network):

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests
```

## Deploy (Render + Neon, $0)

1. **Database** — create a free Postgres on [Neon](https://neon.tech) (or
   Supabase), then copy your local 705-chunk corpus into it:
   ```bash
   psql "$NEON_URL" -c "CREATE EXTENSION IF NOT EXISTS vector;"
   python -c "import psycopg,os;from uscis_assistant import retrieval;retrieval.ensure_schema(psycopg.connect(os.environ['NEON_URL'],autocommit=True))"
   docker compose exec -T db pg_dump -U postgres -d uscis_rag --data-only -t chunks | psql "$NEON_URL"
   psql "$NEON_URL" -c "SELECT count(*) FROM chunks;"      # expect 705
   ```
2. **Web service** — on [Render](https://render.com): New → Blueprint → this
   repo ([render.yaml](render.yaml) builds the [Dockerfile](Dockerfile)). Set
   `ANTHROPIC_API_KEY`, `VOYAGE_API_KEY`, and `DATABASE_URL` (the Neon URL,
   with `?sslmode=require`) in the dashboard.
3. Open the URL, ask a sample question, export a PDF.

Free-tier Render sleeps when idle (first request after a nap is slow); Voyage's
free tier (3 RPM) is the real throughput ceiling — add a payment method on
Voyage before sharing the link widely.
