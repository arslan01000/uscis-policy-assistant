"""Seed the DB from the committed CI fixture — deterministic, no crawl, no Voyage.

Run:  python -m uscis_assistant.seed_ci

Loads uscis_assistant/ci_fixture.json (real chunks with pre-computed embeddings)
straight into the chunks table. Used by the CI eval gate so the corpus is fixed
and building it needs zero network calls to uscis.gov or Voyage.
"""

import json
import sys
from pathlib import Path

from . import retrieval

FIXTURE = Path(__file__).parent / "ci_fixture.json"


def main() -> int:
    fixture = json.loads(FIXTURE.read_text())
    conn = retrieval.connect()
    retrieval.ensure_schema(conn)

    inserted = 0
    with conn.cursor() as cur:
        for row in fixture:
            cur.execute(
                """
                INSERT INTO chunks (document_title, section, source_url, source_date, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s::vector)
                ON CONFLICT (source_url, md5(content)) DO NOTHING
                """,
                (row["document_title"], row["section"], row["source_url"],
                 row["source_date"], row["content"], row["embedding"]),
            )
            inserted += cur.rowcount

    total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(f"Seeded CI fixture: {inserted} inserted ({len(fixture)} in fixture), "
          f"{total} chunks now in DB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
