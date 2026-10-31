"""HTTP service: FastAPI over PolicyAgent + static frontend.

Run locally:  uvicorn uscis_assistant.api:app --reload
Endpoints:
  GET  /                 minimal chat UI (web/index.html)
  GET  /health           liveness (no keys or DB needed)
  POST /api/ask          {"question": str} -> outcome, answer, cited sources
  GET  /api/export/{id}  attorney-export PDF for a previous answer

Abuse/cost guards (public demo on a paid API key): per-IP rate limit, a global
daily cap, and a question length limit. Answers are cached in memory for export,
so the PDF only ever contains server-generated text — a client can't forge one.
"""

import os
import re
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from . import export_pdf

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

MAX_QUESTION_CHARS = 500
RATE_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "5"))
DAILY_CAP = int(os.getenv("DAILY_QUESTION_CAP", "200"))
EXPORT_CACHE_SIZE = 500


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)


class Source(BaseModel):
    n: int
    document_title: str
    section: str | None
    source_url: str
    source_date: str | None
    content: str


class AskResponse(BaseModel):
    id: str
    outcome: str
    answer: str          # answer prose, or the fixed refusal text
    sources: list[Source]
    disclaimer: str
    exportable: bool


# ── guards ───────────────────────────────────────────────────────────────

class RateLimiter:
    def __init__(self, per_min: int, daily_cap: int):
        self.per_min, self.daily_cap = per_min, daily_cap
        self.hits: dict[str, deque] = defaultdict(deque)
        self.day, self.day_count = time.strftime("%Y-%m-%d"), 0
        self.lock = threading.Lock()

    def check(self, key: str) -> str | None:
        """Returns an error message if the request should be rejected."""
        now = time.monotonic()
        with self.lock:
            today = time.strftime("%Y-%m-%d")
            if today != self.day:
                self.day, self.day_count = today, 0
            if self.day_count >= self.daily_cap:
                return "Daily demo limit reached. Please try again tomorrow."
            q = self.hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_min:
                return "Too many questions — please wait a minute."
            q.append(now)
            self.day_count += 1
            return None


class ExportCache:
    def __init__(self, size: int):
        self.size, self.items = size, OrderedDict()
        self.lock = threading.Lock()

    def put(self, key: str, value: dict) -> None:
        with self.lock:
            self.items[key] = value
            while len(self.items) > self.size:
                self.items.popitem(last=False)

    def get(self, key: str) -> dict | None:
        with self.lock:
            return self.items.get(key)


# ── agent (lazy: /health and the UI work without keys or DB) ────────────

_agent = None
_agent_lock = threading.Lock()


def get_agent():
    global _agent
    with _agent_lock:
        if _agent is None:
            from .agent import PolicyAgent
            _agent = PolicyAgent()
        return _agent


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def create_app(agent_factory=get_agent) -> FastAPI:
    app = FastAPI(title="USCIS Policy Assistant", docs_url="/api/docs", redoc_url=None)
    limiter = RateLimiter(RATE_PER_MIN, DAILY_CAP)
    cache = ExportCache(EXPORT_CACHE_SIZE)
    # One agent call at a time: the agent shares one DB connection, and Voyage's
    # free tier is 3 RPM, so concurrency buys nothing but rate-limit errors.
    agent_lock = threading.Lock()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html")

    @app.post("/api/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request):
        from . import prompts  # local import keeps module import light for tests

        error = limiter.check(_client_ip(request))
        if error:
            raise HTTPException(status_code=429, detail=error)
        try:
            with agent_lock:
                result = agent_factory().answer(body.question.strip())
        except Exception as exc:  # surface a clean message, keep details in logs
            print(f"agent error: {exc!r}", flush=True)
            raise HTTPException(status_code=503,
                                detail="The assistant is temporarily unavailable.") from exc

        # Map [n] markers to the retrieved list the model saw (same numbering).
        cited = []
        if result.outcome == "answer":
            nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", result.answer_body)})
            cited = [(n, result.retrieved[n - 1]) for n in nums
                     if 1 <= n <= len(result.retrieved)]
        sources = [
            Source(n=n, document_title=c.document_title, section=c.section,
                   source_url=c.source_url,
                   source_date=str(c.source_date) if c.source_date else None,
                   content=c.content)
            for n, c in cited
        ]
        answer = result.answer_body if result.outcome == "answer" else result.text
        rid = uuid.uuid4().hex
        exportable = result.outcome == "answer"
        if exportable:
            cache.put(rid, {"question": body.question.strip(), "answer": answer,
                            "sources": [s.model_dump() for s in sources]})
        return AskResponse(id=rid, outcome=result.outcome, answer=answer, sources=sources,
                           disclaimer=prompts.DISCLAIMER.replace("---", "").strip(),
                           exportable=exportable)

    @app.get("/api/export/{rid}")
    def export(rid: str):
        item = cache.get(rid)
        if item is None:
            raise HTTPException(status_code=404,
                                detail="Export expired — ask the question again.")
        pdf = export_pdf.build_pdf(item["question"], item["answer"], item["sources"])
        return Response(pdf, media_type="application/pdf", headers={
            "Content-Disposition": f'attachment; filename="uscis-summary-{rid[:8]}.pdf"'})

    return app


app = create_app()
