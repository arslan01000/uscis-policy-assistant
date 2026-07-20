"""pgvector store + Voyage embeddings.

Embeddings are passed to Postgres as vector text literals ('[0.1,0.2,...]'),
which the vector type parses natively — no client-side adapter needed.
"""

import sys
import time
from dataclasses import dataclass
from datetime import date

import psycopg
import voyageai
import voyageai.error

from . import config

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    document_title TEXT NOT NULL,
    section TEXT,
    source_url TEXT NOT NULL,
    source_date DATE,
    content TEXT NOT NULL,
    embedding vector(%(dim)s) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE UNIQUE INDEX IF NOT EXISTS chunks_url_content_uniq
    ON chunks (source_url, md5(content));
""" % {"dim": config.EMBEDDING_DIM}


@dataclass
class Chunk:
    id: int
    document_title: str
    section: str | None
    source_url: str
    source_date: date | None
    content: str
    similarity: float


def connect() -> psycopg.Connection:
    return psycopg.connect(config.require_env("DATABASE_URL"), autocommit=True)


def ensure_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA_SQL)


def voyage_client() -> voyageai.Client:
    return voyageai.Client(api_key=config.require_env("VOYAGE_API_KEY"))


def _vec_literal(embedding: list[float]) -> str:
    return "[" + ",".join(repr(x) for x in embedding) + "]"


def embed(vo: voyageai.Client, texts: list[str], *, input_type: str) -> list[list[float]]:
    """input_type: 'query' for search queries, 'document' for corpus text.

    Retries on Voyage rate limits (free tier is 3 RPM) with exponential backoff.
    """
    delay = 21.0  # just over the 3-RPM window
    for attempt in range(4):
        try:
            return vo.embed(texts, model=config.VOYAGE_MODEL, input_type=input_type).embeddings
        except voyageai.error.RateLimitError:
            if attempt == 3:
                raise
            print(f"  (Voyage rate limit — waiting {delay:.0f}s before retry)", file=sys.stderr)
            time.sleep(delay)
            delay *= 2


def search(conn: psycopg.Connection, vo: voyageai.Client, query: str,
           top_k: int = config.TOP_K_PER_QUERY) -> list[Chunk]:
    qvec = _vec_literal(embed(vo, [query], input_type="query")[0])
    rows = conn.execute(
        """
        SELECT id, document_title, section, source_url, source_date, content,
               1 - (embedding <=> %s::vector) AS similarity
        FROM chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """,
        (qvec, qvec, top_k),
    ).fetchall()
    return [Chunk(*row) for row in rows]


def insert_chunks(conn: psycopg.Connection, vo: voyageai.Client,
                  rows: list[dict]) -> int:
    """Each row: document_title, section, source_url, source_date, content.
    Embeds and inserts. Idempotent: duplicates on (source_url, content) are
    skipped via ON CONFLICT. Returns the number of rows actually inserted."""
    embeddings = embed(vo, [r["content"] for r in rows], input_type="document")
    inserted = 0
    with conn.cursor() as cur:
        for row, emb in zip(rows, embeddings):
            cur.execute(
                """
                INSERT INTO chunks (document_title, section, source_url, source_date, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s::vector)
                ON CONFLICT (source_url, md5(content)) DO NOTHING
                """,
                (row["document_title"], row.get("section"), row["source_url"],
                 row.get("source_date"), row["content"], _vec_literal(emb)),
            )
            inserted += cur.rowcount
    return inserted


def existing_content_hashes(conn: psycopg.Connection, source_urls: list[str]) -> set[tuple[str, str]]:
    """(source_url, md5(content)) pairs already in the DB — lets ingestion skip
    re-embedding chunks that are already stored."""
    rows = conn.execute(
        "SELECT source_url, md5(content) FROM chunks WHERE source_url = ANY(%s)",
        (source_urls,),
    ).fetchall()
    return set(rows)
