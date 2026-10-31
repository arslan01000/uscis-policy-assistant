"""API tests with a stubbed agent — no keys, DB, or network needed."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from uscis_assistant import api
from uscis_assistant.agent import AgentResult
from uscis_assistant.retrieval import Chunk


def _chunk(i: int) -> Chunk:
    return Chunk(id=i, document_title="Policy Manual Vol. 12", section=f"Part D, Ch. {i}",
                 source_url=f"https://www.uscis.gov/policy-manual/volume-12-part-d-chapter-{i}",
                 source_date=date(2026, 7, 1), content=f"Verbatim policy text {i} — “quoted”.",
                 similarity=0.8)


class StubAgent:
    def __init__(self, result: AgentResult):
        self.result, self.calls = result, 0

    def answer(self, question: str) -> AgentResult:
        self.calls += 1
        return self.result


def _client(result: AgentResult, monkeypatch=None, rate: int = 50):
    if monkeypatch:
        monkeypatch.setattr(api, "RATE_PER_MIN", rate)
    stub = StubAgent(result)
    return TestClient(api.create_app(agent_factory=lambda: stub)), stub


ANSWER = AgentResult(
    outcome="answer", text="full", sources=[], retrieved=[_chunk(1), _chunk(2), _chunk(3)],
    answer_body="You need **5 years** of continuous residence [1]. Spouses: 3 years [3]. Bogus [9].",
)
REFUSAL = AgentResult(outcome="refuse_legal_advice", text="Please consult an attorney.", sources=[])


def test_health_and_index():
    client, _ = _client(ANSWER)
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/")
    assert r.status_code == 200 and "USCIS Policy Assistant" in r.text


def test_answer_maps_citations_to_retrieved_chunks():
    client, _ = _client(ANSWER)
    data = client.post("/api/ask", json={"question": "Continuous residence?"}).json()
    assert data["outcome"] == "answer" and data["exportable"]
    # [1] and [3] map to the 1st and 3rd retrieved chunk; out-of-range [9] is dropped.
    assert [s["n"] for s in data["sources"]] == [1, 3]
    assert data["sources"][1]["source_url"].endswith("chapter-3")
    assert data["sources"][0]["source_date"] == "2026-07-01"


def test_refusal_is_not_exportable():
    client, _ = _client(REFUSAL)
    data = client.post("/api/ask", json={"question": "Should I apply now?"}).json()
    assert data["outcome"] == "refuse_legal_advice"
    assert data["answer"] == "Please consult an attorney."
    assert data["sources"] == [] and not data["exportable"]
    assert client.get(f"/api/export/{data['id']}").status_code == 404


def test_export_pdf_from_server_cache():
    client, _ = _client(ANSWER)
    rid = client.post("/api/ask", json={"question": "Continuous residence?"}).json()["id"]
    r = client.get(f"/api/export/{rid}")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF")
    assert client.get("/api/export/does-not-exist").status_code == 404


@pytest.mark.parametrize("question", ["", "hi", "x" * 501])
def test_question_validation(question):
    client, stub = _client(ANSWER)
    assert client.post("/api/ask", json={"question": question}).status_code == 422
    assert stub.calls == 0


def test_rate_limit(monkeypatch):
    client, stub = _client(ANSWER, monkeypatch, rate=2)
    codes = [client.post("/api/ask", json={"question": "Continuous residence?"}).status_code
             for _ in range(3)]
    assert codes == [200, 200, 429] and stub.calls == 2


def test_agent_failure_returns_503():
    class Broken:
        def answer(self, q):
            raise RuntimeError("voyage down")
    client = TestClient(api.create_app(agent_factory=lambda: Broken()))
    r = client.post("/api/ask", json={"question": "Continuous residence?"})
    assert r.status_code == 503 and "unavailable" in r.json()["detail"]
