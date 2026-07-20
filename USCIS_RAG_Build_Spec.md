# Eval-Driven USCIS Policy Assistant — Build Spec

**Positioning (say it this way, everywhere):**
An accuracy-first civic information assistant that helps people find and correctly understand
official USCIS policy. Every answer is grounded in and cited to source documents. When the
system isn't confident, it refuses and defers to a licensed attorney. It is a *bridge to legal
counsel, not a replacement.* Not legal advice.

**Why this stands out (the resume story):**
Most portfolios are toy chatbots. This is an *eval-driven, agentic* RAG system in a high-stakes
domain where refusing to hallucinate is the core feature — with faithfulness measured, not
claimed, and evals wired into CI as a regression gate.

---

## 1. Scope (v1 — what ships in 1–2 focused days)

**In scope:**
- Ingest a bounded, high-quality corpus: USCIS Policy Manual (selected volumes) + a handful of
  form instruction PDFs. Start SMALL — 1 volume + 3–5 forms. Quality over volume.
- Agentic retrieval loop: the agent decides whether to search, what to search, whether it has
  enough, and synthesizes a cited answer from multiple chunks.
- Cite-or-refuse: every claim maps to a retrieved source; if retrieval confidence is low or the
  question is legal-advice-shaped, refuse and defer to an attorney.
- "Export summary for your attorney": package the question + cited sources + retrieved passages
  into a clean PDF.
- RAGAS eval harness: faithfulness + context recall on a fixed test set (~20–30 Q&A pairs).
- CI regression gate: on every commit, evals run; the build fails if faithfulness drops below a
  set threshold.
- **Click-wrap disclaimer:** a forced checkbox before first use — "I understand this tool
  searches public policy, does not provide legal advice, and is not a substitute for an
  attorney." Not a footer. A gate. (UPL firewall + shows compliance-UX thinking.)
- **Direct source hyperlinks:** every citation links the exact uscis.gov page, not just a volume
  name. Store the source URL as chunk metadata at ingest, surface it at answer time. Makes your
  grounding verifiable by anyone — this is what turns a citation into real evidence.
- One deployed, clickable URL.

**Explicitly OUT of scope for v1 (do not build):**
- The whole Policy Manual. No. One volume.
- User accounts / auth. No.
- Multi-language. No.
- Fine-tuning. No — RAG only.
- A fancy frontend. A minimal clean chat UI is enough.

> Anti-scope-creep rule: if a feature isn't in the "in scope" list above, it waits for v2.

---

## 2. Tech stack (and why — keep it minimal)

- **Orchestration:** LangGraph — you already know it; agentic control flow + human-in-the-loop.
- **Retrieval:** pgvector (Postgres) — you already run Supabase/Postgres; no new vector DB to learn.
- **Embeddings + generation:** Anthropic API (Claude) for generation; an embeddings model for
  vectors. Model-tier routing: cheap model for routine steps, stronger for synthesis.
- **Eval:** RAGAS — faithfulness, answer relevancy, context precision/recall.
- **Tracing:** LangSmith — observability on the agent's steps.
- **Service:** FastAPI, containerized with Docker.
- **CI:** GitHub Actions — runs RAGAS on every push, fails build under threshold.
- **Deploy:** whatever's fastest for you to get a live URL (Vercel frontend + a hosted FastAPI).

Rationale: every choice is something you already use or that the market names directly. No trendy
detours. Minimum effective stack.

---

## 3. Build order (what runs on which model)

**FABLE 5 — reserve for the hard one-shot core only (protects your shared weekly pool):**
1. The LangGraph agent: retrieval loop + human-in-the-loop + cite-or-refuse control flow, in one
   well-specified pass. This is Fable's strength (first-shot correctness on well-specified problems).
2. A final full-codebase audit before you ship (bugs, security, vuln check) — Fable is strong here.

**OPUS / SONNET — everything else, on your normal timeline (no Fable dependency):**
- Corpus ingestion + chunking + embedding pipeline
- pgvector schema + queries
- FastAPI endpoints + Docker
- RAGAS harness + test-set authoring
- GitHub Actions CI config
- The "export to attorney" PDF feature
- Frontend, glue, deploy scripts, bug fixes

> If free Fable lapses before you finish, nothing breaks — the core was the only Fable-dependent
> piece, and it's done first.

---

## 4. Non-negotiable guardrails (these ARE the product)

1. **Cite or refuse.** No answer without a source citation. Low retrieval confidence → refuse.
2. **Not legal advice.** Persistent, clear. Legal-advice-shaped questions ("should I file X?")
   → defer to a licensed attorney.
3. **No hallucinated policy.** If it's not in the retrieved corpus, the system says so. It never
   invents a rule, form number, deadline, or fee.
4. **Freshness caveat.** Policy changes; answers note the source date and tell users to verify
   against current uscis.gov.

Frame these to recruiters as *engineering maturity*, not limitations: measured faithfulness +
principled refusal in a high-stakes domain.

---

## 5. Honest claims discipline (for resume + interviews)

- Never say "100% accurate." Say "faithfulness measured at X via RAGAS."
- Report real numbers from your own eval runs. If it's 0.82, it's 0.82.
- The whole point is *measured, not claimed.* That's the maturity that gets callbacks.

---

# FABLE 5 SYSTEM PROMPT (paste this at the top of your Claude Code build session)

```
Before you start, here's how I want you to work:

1. When you have enough information to act, act. Don't re-derive established facts or survey
   options you won't pursue. If you're weighing a choice, give me a recommendation, not a menu.

2. Do the simplest thing that works. No features, refactors, or abstractions beyond what the
   task requires. Don't design for hypothetical future needs. Don't add error handling for
   scenarios that can't happen; validate only at system boundaries.

3. Before reporting progress, audit every claim against an actual tool result from this session.
   Only report work you can point to evidence for. If a test failed or something is unverified,
   say so explicitly. Never report a passing eval or a working feature you haven't run.

4. Pause for me only when the work genuinely requires it: a destructive/irreversible action, a
   real scope change, or input only I can provide. Otherwise proceed end to end. Before ending a
   turn, if your last paragraph is a plan or a promise ("I'll now..."), do that work now instead.

5. Lead with the outcome. Your first sentence answers "what happened." Details after. Write the
   final summary for someone who didn't watch you work: plain sentences, no shorthand.

Context (why this matters): I'm building a portfolio-grade, deployed, eval-driven RAG assistant
over official USCIS public documents. It must never give legal advice or hallucinate policy —
every answer is cited to a source or the system refuses. Recruiters and an EB-2 reviewer will
see this, so measured correctness and principled refusal are the whole point.

The task: [paste the specific build task here — e.g. "Build the LangGraph agent described in
section 3.1: a retrieval loop over pgvector that decides whether to search, synthesizes a
cited answer from retrieved chunks, and refuses with an attorney-referral when retrieval
confidence is below threshold or the question asks for legal advice."]
```

**Also:** strip any "show/explain your reasoning" language from your skills and prompts — on
Fable 5 that can trigger a refusal and silently route you to Opus 4.8. If you need reasoning
visibility, read the thinking blocks; don't ask for them in the response text.

---

## Next after this ships
- Rewrite the resume project section in past tense with the REAL RAGAS numbers.
- **Capture a metric block for the resume** — from data the system already produces, not a new
  build: Faithfulness (from RAGAS), Latency / Time-to-First-Token (from LangSmith traces), and
  Cost/Query (estimated from token counts). Report real numbers. Do NOT build a metrics dashboard
  or instrumentation system in v1 — that's scope creep. Pull these when you write it up.
- LinkedIn post: the deployed tool + one honest metric + the "refusing to hallucinate is the
  feature" angle.
- Publish the NLP project (separate, parallel — writing, not engineering).
- v2 candidate / project #2: the autonomous GitHub bug-fix agent.

> Reviewer-feedback discipline: every reviewer will find "one more thing." The click-wrap
> disclaimer and source hyperlinks were real v1 additions. The metric block is a write-up task.
> Anything beyond that (dashboards, more corpora, extra features) goes to v2. The out-of-scope
> list is your shield against this — use it.
