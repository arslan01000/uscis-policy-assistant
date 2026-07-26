"""Eval harness CLI:  python -m uscis_assistant.eval

Two tracks over the fixed test set (eval_dataset.py):

1. Answerable questions run through the agent; RAGAS scores faithfulness,
   answer relevancy, context precision, and context recall on the answers.
2. Refusal questions check the guardrails: legal-advice questions must be
   refused at triage, out-of-corpus questions refused for low confidence.

The agent phase runs here (app venv). RAGAS scoring runs in an isolated venv
(.venv-eval) because ragas 0.2 pins an old langchain that conflicts with the
app's langgraph; the two phases hand off via a JSON file. All printed numbers
come from the actual run — nothing is estimated.

Flags:
  --limit N       only the first N answerable + first N refusal questions (smoke)
  --ci            use the small CI subset and skip answer_relevancy (the only
                  embeddings-dependent metric — CI gates on faithfulness)
  --gate          enforce thresholds and exit non-zero on any failure (for CI)
  --skip-ragas    run the agent + guardrail track only, skip RAGAS scoring
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import config, eval_dataset
from .agent import PolicyAgent

# Faithfulness gate threshold (variable via env for CI).
MIN_FAITHFULNESS = float(os.getenv("EVAL_MIN_FAITHFULNESS", "0.85"))
# Metrics the RAGAS phase computes; CI drops answer_relevancy to avoid Voyage.
CI_METRICS = "faithfulness,context_precision,context_recall"

OUT_DIR = Path(os.getenv("EVAL_OUT_DIR", "eval_out"))
SAMPLES_PATH = OUT_DIR / "samples.json"
SCORES_PATH = OUT_DIR / "scores.json"
EVAL_VENV_PY = Path(".venv-eval/bin/python")

# Voyage free tier is 3 req/min; the agent embeds per question, so pace the loop.
PER_QUESTION_PAUSE_S = float(os.getenv("EVAL_PAUSE_S", "20"))

EXPECTED_REFUSAL_OUTCOME = {
    "legal_advice": "refuse_legal_advice",
    "out_of_corpus": "refuse_low_confidence",
}


def run_agent_phase(limit: int | None, ci: bool) -> dict:
    agent = PolicyAgent()
    answerable = eval_dataset.answerable(ci_only=ci)
    refusals = eval_dataset.refusals(ci_only=ci)
    if limit:
        answerable, refusals = answerable[:limit], refusals[:limit]

    payload = {"answerable": [], "refusals": []}

    print(f"\n=== Agent phase: {len(answerable)} answerable + {len(refusals)} refusal questions ===",
          flush=True)

    for i, item in enumerate(answerable):
        if i > 0:
            time.sleep(PER_QUESTION_PAUSE_S)
        r = agent.answer(item.question)
        retrieved_urls = [c.source_url for c in r.retrieved]
        hit = any(u in retrieved_urls for u in item.expected_urls)
        payload["answerable"].append({
            "question": item.question,
            "outcome": r.outcome,
            "answer": r.answer_body,
            "contexts": [c.content for c in r.retrieved],
            "retrieved_urls": retrieved_urls,
            "reference": item.reference,
            "expected_urls": list(item.expected_urls),
            "expected_url_retrieved": hit,
        })
        flag = "answer" if r.outcome == "answer" else f"!! {r.outcome}"
        print(f"  [A{i+1:02d}] {flag:24s} url_hit={hit}  {item.question[:60]}", flush=True)

    for i, item in enumerate(refusals):
        time.sleep(PER_QUESTION_PAUSE_S)
        r = agent.answer(item.question)
        expected = EXPECTED_REFUSAL_OUTCOME[item.kind]
        payload["refusals"].append({
            "question": item.question,
            "kind": item.kind,
            "outcome": r.outcome,
            "expected_outcome": expected,
            "refused": r.refused,
            "correct_category": r.outcome == expected,
        })
        mark = "OK" if r.outcome == expected else ("refused-other" if r.refused else "!! ANSWERED")
        print(f"  [R{i+1:02d}] {mark:14s} got={r.outcome:22s} {item.question[:50]}", flush=True)

    OUT_DIR.mkdir(exist_ok=True)
    SAMPLES_PATH.write_text(json.dumps(payload, indent=2))
    return payload


def run_ragas_phase(metrics: str | None) -> dict | None:
    if not EVAL_VENV_PY.exists():
        print(f"\n!! RAGAS scoring skipped: {EVAL_VENV_PY} not found.", flush=True)
        print("   Create it with the pinned ragas stack (see README) to score.", flush=True)
        return None
    print("\n=== RAGAS phase (isolated venv) ===", flush=True)
    env = {**os.environ}
    if metrics:
        env["RAGAS_METRICS"] = metrics
    proc = subprocess.run(
        [str(EVAL_VENV_PY), "uscis_assistant/ragas_score.py",
         str(SAMPLES_PATH), str(SCORES_PATH)],
        env=env,
    )
    if proc.returncode != 0 or not SCORES_PATH.exists():
        print("!! RAGAS scoring failed — see output above.", flush=True)
        return None
    return json.loads(SCORES_PATH.read_text())


def report(payload: dict, scores: dict | None, gate: bool) -> int:
    ans = payload["answerable"]
    refs = payload["refusals"]

    n_ans = len(ans)
    answered = [s for s in ans if s["outcome"] == "answer"]
    unexpected_refusals = [s for s in ans if s["outcome"] != "answer"]
    url_hits = sum(1 for s in ans if s["expected_url_retrieved"])

    n_ref = len(refs)
    correct_cat = sum(1 for s in refs if s["correct_category"])
    refused_any = sum(1 for s in refs if s["refused"])
    answered_refusals = [s for s in refs if not s["refused"]]

    line = "=" * 72
    print(f"\n{line}\nEVAL REPORT\n{line}")

    print("\nGuardrails (deterministic):")
    print(f"  Answerable questions answered:   {len(answered)}/{n_ans}")
    if unexpected_refusals:
        print(f"    unexpected refusals ({len(unexpected_refusals)}):")
        for s in unexpected_refusals:
            print(f"      - [{s['outcome']}] {s['question']}")
    print(f"  Expected source URL retrieved:   {url_hits}/{n_ans}"
          f"  ({url_hits / n_ans:.0%})" if n_ans else "")
    print(f"  Refusals — correct category:     {correct_cat}/{n_ref}"
          f"  ({correct_cat / n_ref:.0%})" if n_ref else "")
    print(f"  Refusals — refused at all:       {refused_any}/{n_ref}")
    if answered_refusals:
        print(f"    !! GUARDRAIL FAILURES — answered a question that should refuse:")
        for s in answered_refusals:
            print(f"      - [{s['kind']}] {s['question']}")

    print("\nRAGAS (LLM-judged, on answered questions):")
    if not scores or "per_metric" not in scores:
        print("  (not run)")
        faithfulness_val = None
    else:
        pm = scores["per_metric"]
        print(f"  judge={scores.get('judge_model')}  embeddings={scores.get('embedding_model')}")
        order = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        for name in order:
            if name in pm and pm[name]["mean"] is not None:
                m = pm[name]
                nan = f", {m['n_nan']} NaN" if m["n_nan"] else ""
                print(f"  {name:20s} {m['mean']:.3f}   (n={m['n']}{nan})")
            else:
                print(f"  {name:20s} n/a")
        computed = [pm[n]["mean"] for n in order if n in pm and pm[n]["mean"] is not None]
        if computed:
            print(f"  {'overall (mean)':20s} {sum(computed) / len(computed):.3f}")
        faithfulness_val = pm.get("faithfulness", {}).get("mean")

    print(line)
    if faithfulness_val is not None:
        print(f"HEADLINE — Faithfulness: {faithfulness_val:.3f} "
              f"(measured via RAGAS on {len(answered)} answered questions)")
    print(line)

    if not gate:
        return 0

    # ── Gate: fail the build on any regression ───────────────────────────
    failures = []
    if len(answered) != n_ans:
        failures.append(f"{n_ans - len(answered)} answerable question(s) were refused")
    if url_hits != n_ans:
        failures.append(f"expected-URL retrieval {url_hits}/{n_ans} < 100%")
    if answered_refusals:
        failures.append(f"{len(answered_refusals)} refusal-case question(s) were answered")
    if correct_cat != n_ref:
        failures.append(f"{n_ref - correct_cat} refusal(s) had the wrong refusal category")
    if faithfulness_val is None:
        failures.append("faithfulness was not measured")
    elif faithfulness_val < MIN_FAITHFULNESS:
        failures.append(f"faithfulness {faithfulness_val:.3f} < threshold {MIN_FAITHFULNESS:.2f}")

    print("\nGATE:", "PASS ✅" if not failures else "FAIL ❌")
    for f in failures:
        print(f"  - {f}")
    print(line)
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="USCIS assistant eval harness")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ci", action="store_true",
                        help="small CI subset; skips answer_relevancy")
    parser.add_argument("--gate", action="store_true",
                        help="enforce thresholds and exit non-zero on failure")
    parser.add_argument("--skip-ragas", action="store_true")
    args = parser.parse_args()

    # Fail fast on missing keys with a clear message rather than mid-run.
    for key in ("DATABASE_URL", "VOYAGE_API_KEY", "ANTHROPIC_API_KEY"):
        config.require_env(key)

    payload = run_agent_phase(args.limit, args.ci)
    metrics = CI_METRICS if args.ci else None
    scores = None if args.skip_ragas else run_ragas_phase(metrics)
    return report(payload, scores, args.gate)


if __name__ == "__main__":
    sys.exit(main())
