"""LangGraph agent: triage → (search ↔ assess loop) → synthesize, with
cite-or-refuse enforced in code.

Flow:
  triage      (routing model)  — refuse legal-advice/out-of-scope, or emit queries
  search      (Voyage+pgvector)— retrieve chunks for each query, dedupe, rank
  assess      (routing model)  — enough to answer? loop with refined queries, or refuse
  synthesize  (synthesis model)— cited answer from chunks only, or INSUFFICIENT_SOURCES
"""

import json
import re
from dataclasses import dataclass, field
from typing import Literal, TypedDict

import anthropic
from langgraph.graph import END, START, StateGraph

from . import config, prompts, retrieval

Outcome = Literal[
    "answer", "refuse_legal_advice", "refuse_low_confidence", "refuse_out_of_scope"
]

_REFUSAL_TEXT = {
    "refuse_legal_advice": prompts.REFUSAL_LEGAL_ADVICE,
    "refuse_low_confidence": prompts.REFUSAL_LOW_CONFIDENCE,
    "refuse_out_of_scope": prompts.REFUSAL_OUT_OF_SCOPE,
}

_TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["search", "refuse_legal_advice", "refuse_out_of_scope"],
        },
        "queries": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["action", "queries"],
    "additionalProperties": False,
}

_ASSESS_SCHEMA = {
    "type": "object",
    "properties": {
        "sufficient": {"type": "boolean"},
        "refined_queries": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["sufficient", "refined_queries"],
    "additionalProperties": False,
}


class AgentState(TypedDict, total=False):
    question: str
    queries: list[str]
    tried_queries: list[str]
    chunks: list[retrieval.Chunk]
    iterations: int
    outcome: Outcome
    answer_body: str


@dataclass
class AgentResult:
    outcome: Outcome
    text: str  # full user-facing message (answer + sources + disclaimer, or refusal)
    sources: list[retrieval.Chunk]  # chunks actually cited in the answer
    answer_body: str = ""  # the model's answer prose, without sources/disclaimer wrapper
    retrieved: list[retrieval.Chunk] = field(default_factory=list)  # everything retrieval returned

    @property
    def refused(self) -> bool:
        return self.outcome != "answer"


def _first_text(response: anthropic.types.Message) -> str:
    return next(b.text for b in response.content if b.type == "text")


def _sources_block(chunks: list[retrieval.Chunk]) -> str:
    lines = []
    for i, c in enumerate(chunks, 1):
        section = f", {c.section}" if c.section else ""
        dated = f" (dated {c.source_date})" if c.source_date else ""
        lines.append(
            f"[{i}] {c.document_title}{section}{dated}\nURL: {c.source_url}\n{c.content}"
        )
    return "\n\n".join(lines)


class PolicyAgent:
    def __init__(self):
        self.client = anthropic.Anthropic(api_key=config.require_env("ANTHROPIC_API_KEY"))
        self.vo = retrieval.voyage_client()
        self.conn = retrieval.connect()
        self.graph = self._build_graph()

    # ── nodes ────────────────────────────────────────────────────────────

    def _triage(self, state: AgentState) -> AgentState:
        response = self.client.messages.create(
            model=config.ROUTING_MODEL,
            max_tokens=1024,
            system=prompts.TRIAGE_SYSTEM,
            output_config={"format": {"type": "json_schema", "schema": _TRIAGE_SCHEMA}},
            messages=[{"role": "user", "content": state["question"]}],
        )
        decision = json.loads(_first_text(response))
        if decision["action"] != "search":
            return {"outcome": decision["action"]}
        queries = decision["queries"][:3] or [state["question"]]
        return {"queries": queries, "tried_queries": [], "iterations": 0, "chunks": []}

    def _search(self, state: AgentState) -> AgentState:
        merged = {c.id: c for c in state.get("chunks", [])}
        for query in state["queries"]:
            for chunk in retrieval.search(self.conn, self.vo, query):
                if chunk.id not in merged or chunk.similarity > merged[chunk.id].similarity:
                    merged[chunk.id] = chunk
        ranked = sorted(merged.values(), key=lambda c: c.similarity, reverse=True)
        return {
            "chunks": ranked[: config.MAX_CHUNKS],
            "tried_queries": state["tried_queries"] + state["queries"],
            "iterations": state["iterations"] + 1,
        }

    def _assess(self, state: AgentState) -> AgentState:
        chunks = state["chunks"]
        if not chunks or chunks[0].similarity < config.MIN_SIMILARITY:
            if state["iterations"] >= config.MAX_SEARCH_ITERATIONS:
                return {"outcome": "refuse_low_confidence"}
            # Nothing relevant at all and no LLM signal to refine with → refuse.
            if not chunks:
                return {"outcome": "refuse_low_confidence"}

        user = (
            f"Question: {state['question']}\n\n"
            f"Queries already tried: {state['tried_queries']}\n\n"
            f"Retrieved excerpts:\n\n{_sources_block(chunks)}"
        )
        response = self.client.messages.create(
            model=config.ROUTING_MODEL,
            max_tokens=1024,
            system=prompts.ASSESS_SYSTEM,
            output_config={"format": {"type": "json_schema", "schema": _ASSESS_SCHEMA}},
            messages=[{"role": "user", "content": user}],
        )
        verdict = json.loads(_first_text(response))
        if verdict["sufficient"] and chunks[0].similarity >= config.MIN_SIMILARITY:
            # Empty queries signals the conditional edge to proceed to synthesis.
            return {"queries": []}
        if state["iterations"] >= config.MAX_SEARCH_ITERATIONS or not verdict["refined_queries"]:
            return {"outcome": "refuse_low_confidence"}
        return {"queries": verdict["refined_queries"][:3]}

    def _synthesize(self, state: AgentState) -> AgentState:
        user = (
            f"Sources:\n\n{_sources_block(state['chunks'])}\n\n"
            f"Question: {state['question']}"
        )
        response = self.client.messages.create(
            model=config.SYNTHESIS_MODEL,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            system=prompts.SYNTHESIS_SYSTEM,
            messages=[{"role": "user", "content": user}],
        )
        if response.stop_reason == "refusal":
            return {"outcome": "refuse_low_confidence"}
        body = _first_text(response).strip()
        # Cite-or-refuse, enforced in code: no citation marker → no answer.
        if "INSUFFICIENT_SOURCES" in body or not re.search(r"\[\d+\]", body):
            return {"outcome": "refuse_low_confidence"}
        return {"outcome": "answer", "answer_body": body}

    # ── graph wiring ─────────────────────────────────────────────────────

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("triage", self._triage)
        g.add_node("search", self._search)
        g.add_node("assess", self._assess)
        g.add_node("synthesize", self._synthesize)

        g.add_edge(START, "triage")
        g.add_conditional_edges(
            "triage",
            lambda s: "refuse" if "outcome" in s else "search",
            {"refuse": END, "search": "search"},
        )
        g.add_edge("search", "assess")
        g.add_conditional_edges(
            "assess",
            lambda s: "refuse" if "outcome" in s else ("search" if s.get("queries") else "synthesize"),
            {"refuse": END, "search": "search", "synthesize": "synthesize"},
        )
        g.add_edge("synthesize", END)
        return g.compile()

    # ── public API ───────────────────────────────────────────────────────

    def answer(self, question: str) -> AgentResult:
        state: AgentState = self.graph.invoke(
            {"question": question}, config={"recursion_limit": 25}
        )
        outcome: Outcome = state["outcome"]
        retrieved = state.get("chunks", [])
        if outcome != "answer":
            return AgentResult(outcome=outcome, text=_REFUSAL_TEXT[outcome],
                               sources=[], retrieved=retrieved)

        chunks = state["chunks"]
        cited_nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", state["answer_body"])})
        cited = [chunks[n - 1] for n in cited_nums if 1 <= n <= len(chunks)]
        source_lines = "\n".join(
            f"[{n}] {c.document_title}" + (f", {c.section}" if c.section else "") + f" — {c.source_url}"
            for n, c in zip(cited_nums, cited)
        )
        text = f"{state['answer_body']}\n\nSources:\n{source_lines}\n\n{prompts.DISCLAIMER}"
        return AgentResult(outcome="answer", text=text, sources=cited,
                           answer_body=state["answer_body"], retrieved=retrieved)
