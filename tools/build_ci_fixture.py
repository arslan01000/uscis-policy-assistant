"""Regenerate the committed CI fixture (uscis_assistant/ci_fixture.json).

The CI eval gate must be fast and deterministic, so it does NOT crawl uscis.gov.
Instead it seeds a fixed set of REAL chunks — the exact chunks the CI-tagged
answerable questions retrieved in a passing full run — with their embeddings
baked in, so CI needs zero Voyage calls to build the corpus.

Run (against a populated local DB, after a full `python -m uscis_assistant.eval`):
    .venv/bin/python tools/build_ci_fixture.py

Embeddings are stored as exact pgvector text literals ('[...]') for a lossless
round-trip; seed_ci re-inserts them with `%s::vector`.
"""

import json
from pathlib import Path

from uscis_assistant import retrieval
from uscis_assistant.eval_dataset import answerable

SAMPLES = Path("eval_out/samples.json")
OUT = Path("uscis_assistant/ci_fixture.json")


def main() -> int:
    samples = json.loads(SAMPLES.read_text())
    ci_questions = {a.question for a in answerable(ci_only=True)}

    # Collect the exact chunk texts retrieved for the CI-tagged questions.
    wanted: list[str] = []
    seen = set()
    for s in samples["answerable"]:
        if s["question"] not in ci_questions:
            continue
        for content in s["contexts"]:
            if content not in seen:
                seen.add(content)
                wanted.append(content)

    if not wanted:
        raise SystemExit("No CI contexts found — run a full eval first to populate samples.json.")

    conn = retrieval.connect()
    fixture = []
    for content in wanted:
        row = conn.execute(
            """
            SELECT document_title, section, source_url, source_date::text, content,
                   embedding::text
            FROM chunks WHERE content = %s LIMIT 1
            """,
            (content,),
        ).fetchone()
        if row is None:
            raise SystemExit(f"Chunk not found in DB (stale samples.json?): {content[:80]!r}")
        fixture.append({
            "document_title": row[0], "section": row[1], "source_url": row[2],
            "source_date": row[3], "content": row[4], "embedding": row[5],
        })

    OUT.write_text(json.dumps(fixture, indent=2))
    urls = sorted({f["source_url"] for f in fixture})
    print(f"Wrote {len(fixture)} chunks from {len(urls)} source URLs to {OUT}")
    for u in urls:
        n = sum(1 for f in fixture if f["source_url"] == u)
        print(f"  {n:>2}  {u}")
    size_kb = OUT.stat().st_size / 1024
    print(f"Fixture size: {size_kb:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
