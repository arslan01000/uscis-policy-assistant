"""RAGAS scoring phase — runs in the ISOLATED eval venv (.venv-eval).

ragas 0.2 pins an old langchain stack that conflicts with the app's langgraph,
so scoring is a separate process with no app imports. It reads a samples JSON
produced by the agent phase and writes per-metric scores back as JSON.

Usage (invoked by uscis_assistant.eval, not by hand):
    .venv-eval/bin/python uscis_assistant/ragas_score.py <in.json> <out.json>

Judged by Claude (faithfulness / answer_relevancy / context_precision /
context_recall) with Voyage embeddings for answer_relevancy — same model family
the app uses, so the eval reflects the deployed stack.
"""

import json
import math
import os
import sys
import time

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.embeddings import Embeddings

import voyageai
import voyageai.error

from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig

load_dotenv()

EVAL_MODEL = os.getenv("EVAL_MODEL", "claude-sonnet-5")
VOYAGE_MODEL = os.getenv("VOYAGE_MODEL", "voyage-3.5")


class NoTempChatAnthropic(ChatAnthropic):
    """RAGAS sets `llm.temperature` on the model before each call, but newer
    Claude models reject the deprecated parameter. `_get_request_payload` is the
    single point where temperature enters the request — drop it there, covering
    both the sync and async paths."""

    def _get_request_payload(self, *args, **kwargs):
        payload = super()._get_request_payload(*args, **kwargs)
        payload.pop("temperature", None)
        return payload


class VoyageEmbeddings(Embeddings):
    """Minimal langchain Embeddings backed by the raw Voyage SDK, with retry on
    the free-tier rate limit. Batches document embeds into one request."""

    def __init__(self):
        self.client = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        delay = 21.0
        for attempt in range(5):
            try:
                return self.client.embed(texts, model=VOYAGE_MODEL,
                                         input_type=input_type).embeddings
            except voyageai.error.RateLimitError:
                if attempt == 4:
                    raise
                print(f"  (Voyage rate limit — waiting {delay:.0f}s)", file=sys.stderr, flush=True)
                time.sleep(delay)
                delay *= 1.5

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


def main() -> int:
    in_path, out_path = sys.argv[1], sys.argv[2]
    with open(in_path) as f:
        payload = json.load(f)

    scored = [s for s in payload["answerable"] if s["outcome"] == "answer"]
    if not scored:
        print("No answered samples to score with RAGAS.", file=sys.stderr)
        json.dump({"error": "no_answered_samples"}, open(out_path, "w"))
        return 1

    samples = [
        SingleTurnSample(
            user_input=s["question"],
            response=s["answer"],
            retrieved_contexts=s["contexts"],
            reference=s["reference"],
        )
        for s in scored
    ]
    dataset = EvaluationDataset(samples=samples)

    llm = LangchainLLMWrapper(
        NoTempChatAnthropic(model=EVAL_MODEL, max_tokens=4096,
                            api_key=os.environ["ANTHROPIC_API_KEY"], timeout=120, max_retries=4)
    )

    # Metric selection (env RAGAS_METRICS, comma-separated). CI drops
    # answer_relevancy — the only embeddings-dependent metric — so no Voyage
    # calls are needed to score.
    available = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    requested = os.getenv("RAGAS_METRICS", "").strip()
    names = [n.strip() for n in requested.split(",") if n.strip()] or list(available)
    metrics = [available[n] for n in names if n in available]

    # Only spin up Voyage embeddings if a metric actually needs them.
    embeddings = (LangchainEmbeddingsWrapper(VoyageEmbeddings())
                  if answer_relevancy in metrics else None)

    # Low concurrency keeps Voyage/Anthropic bursts small; the embed adapter and
    # ChatAnthropic both retry, so slow-but-complete beats fast-but-throttled.
    run_config = RunConfig(max_workers=3, timeout=300, max_retries=10, max_wait=90)

    print(f"Scoring {len(samples)} answered samples with RAGAS "
          f"(judge={EVAL_MODEL}, metrics={[m.name for m in metrics]})…",
          file=sys.stderr, flush=True)
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
        show_progress=True,
    )
    print("evaluate() returned; aggregating…", file=sys.stderr, flush=True)

    # Aggregate from result.scores (list of per-sample dicts) rather than
    # to_pandas(), which can hang on this ragas/pandas combination.
    per_sample = list(result.scores)
    metric_names = [m.name for m in metrics]

    def clean(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return float(v)

    per_metric = {}
    for name in metric_names:
        vals = [clean(s.get(name)) for s in per_sample]
        good = [v for v in vals if v is not None]
        per_metric[name] = {
            "mean": (sum(good) / len(good)) if good else None,
            "n": len(good),
            "n_nan": len(per_sample) - len(good),
        }

    rows = []
    for i, s in enumerate(scored):
        rows.append({
            "question": s["question"],
            **{name: clean(per_sample[i].get(name)) for name in metric_names},
        })

    out = {"per_metric": per_metric, "rows": rows, "judge_model": EVAL_MODEL,
           "embedding_model": VOYAGE_MODEL if embeddings is not None else None}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("RAGAS scoring complete.", file=sys.stderr, flush=True)
    # ragas can leave non-daemon executor threads alive, hanging interpreter
    # shutdown after the results are safely written. Exit hard.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
