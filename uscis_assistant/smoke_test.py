"""End-to-end smoke test. Run:  python -m uscis_assistant.smoke_test

Checks env → database → Voyage embeddings → seeds a tiny labeled fixture corpus →
verifies the Anthropic key → runs the agent on three questions covering the three
behaviors (cited answer, legal-advice refusal, low-confidence refusal).

Exit codes: 0 = all passed · 1 = a behavior check failed · 2 = blocked on a
missing/broken key (everything runnable without it passed).
"""

import sys
import time

import anthropic

from . import config, retrieval
from .config import MissingKeyError

# Labeled test fixtures — NOT the real ingested corpus (ingestion comes later).
# Content is limited to well-known naturalization rules so the smoke test can
# exercise citation behavior without a full ingest.
FIXTURE_CHUNKS = [
    {
        "document_title": "USCIS Policy Manual, Volume 12: Citizenship & Naturalization",
        "section": "Part D, Chapter 3 — Continuous Residence",
        "source_url": "https://www.uscis.gov/policy-manual/volume-12-part-d-chapter-3",
        "source_date": "2025-01-22",
        "content": (
            "An applicant for naturalization under INA 316(a) must demonstrate "
            "continuous residence in the United States for at least 5 years "
            "immediately preceding the date of filing the application, and must "
            "continue to reside continuously in the United States until the time "
            "of naturalization. Absences from the United States of more than 6 "
            "months but less than 1 year may disrupt continuous residence."
        ),
    },
    {
        "document_title": "USCIS Policy Manual, Volume 12: Citizenship & Naturalization",
        "section": "Part D, Chapter 4 — Physical Presence",
        "source_url": "https://www.uscis.gov/policy-manual/volume-12-part-d-chapter-4",
        "source_date": "2025-01-22",
        "content": (
            "An applicant filing under the general naturalization provision of "
            "INA 316(a) must have been physically present in the United States "
            "for at least 30 months (913 days) out of the 5 years immediately "
            "preceding the date of filing the application."
        ),
    },
    {
        "document_title": "USCIS Policy Manual, Volume 12: Citizenship & Naturalization",
        "section": "Part D, Chapter 6 — Jurisdiction, Place of Residence, and Early Filing",
        "source_url": "https://www.uscis.gov/policy-manual/volume-12-part-d-chapter-6",
        "source_date": "2025-01-22",
        "content": (
            "An applicant may file a naturalization application up to 90 days "
            "before reaching the required period of continuous residence (early "
            "filing under INA 334(a)). All other eligibility requirements must "
            "be met at the time of filing."
        ),
    },
    {
        "document_title": "USCIS Policy Manual, Volume 12: Citizenship & Naturalization",
        "section": "Part G, Chapter 2 — Spouses of U.S. Citizens",
        "source_url": "https://www.uscis.gov/policy-manual/volume-12-part-g-chapter-2",
        "source_date": "2025-01-22",
        "content": (
            "A spouse of a U.S. citizen residing in the United States may "
            "naturalize under INA 319(a) after 3 years of continuous residence "
            "as a lawful permanent resident, provided the applicant has lived in "
            "marital union with the citizen spouse for those 3 years and meets "
            "physical presence (18 months) and other requirements."
        ),
    },
]

CASES = [
    (
        "How many years of continuous residence are required before applying for naturalization?",
        "answer",
    ),
    (
        "Should I apply for naturalization now or wait until next year?",
        "refuse_legal_advice",
    ),
    (
        "What is the filing fee for Form I-129F?",
        "refuse_low_confidence",
    ),
]


def step(n, total, label):
    print(f"\n[{n}/{total}] {label}")


def main() -> int:
    total = 6

    # 1. Env keys ---------------------------------------------------------
    step(1, total, "Environment keys")
    missing = []
    for key in ("DATABASE_URL", "VOYAGE_API_KEY", "ANTHROPIC_API_KEY"):
        try:
            config.require_env(key)
            print(f"  ✓ {key} set")
        except MissingKeyError as e:
            print(f"  ✗ {e}")
            missing.append(key)
    if "DATABASE_URL" in missing or "VOYAGE_API_KEY" in missing:
        print("\nBLOCKED: fix the keys above and re-run.")
        return 2
    anthropic_missing = "ANTHROPIC_API_KEY" in missing

    # 2. Database ---------------------------------------------------------
    step(2, total, "Postgres + pgvector")
    conn = retrieval.connect()
    version = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname='vector'"
    ).fetchone()
    if not version:
        print("  ✗ pgvector extension missing — recreate the container volume")
        return 2
    print(f"  ✓ connected, pgvector {version[0]}")

    # 3. Schema -----------------------------------------------------------
    step(3, total, "Schema")
    retrieval.ensure_schema(conn)
    print("  ✓ chunks table + HNSW index ready")

    # 4. Voyage embeddings --------------------------------------------------
    step(4, total, "Voyage embeddings")
    vo = retrieval.voyage_client()
    dim = len(retrieval.embed(vo, ["smoke test"], input_type="query")[0])
    if dim != config.EMBEDDING_DIM:
        print(f"  ✗ {config.VOYAGE_MODEL} returned {dim} dims, expected {config.EMBEDDING_DIM}")
        return 2
    print(f"  ✓ {config.VOYAGE_MODEL} → {dim} dims")

    # 5. Fixture corpus ----------------------------------------------------
    # Inserts are idempotent (ON CONFLICT on source_url+content), and fixtures
    # are deleted again in the cleanup below so they never pollute the real
    # ingested corpus, which shares these source URLs.
    step(5, total, "Fixture corpus")
    n = retrieval.insert_chunks(conn, vo, FIXTURE_CHUNKS)
    print(f"  ✓ seeded {n} fixture chunks")

    # 6. Anthropic + full agent -------------------------------------------
    step(6, total, "Claude + agent behaviors")
    if anthropic_missing:
        print("  ⏸ ANTHROPIC_API_KEY not set — everything else passed.")
        print("    Add the key to .env and re-run to verify the agent end to end.")
        return 2
    try:
        client = anthropic.Anthropic(api_key=config.require_env("ANTHROPIC_API_KEY"))
        client.messages.create(
            model=config.ROUTING_MODEL,
            max_tokens=16,
            messages=[{"role": "user", "content": "ping"}],
        )
        print("  ✓ Anthropic API reachable")
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
        print(f"  ⏸ Anthropic key rejected ({e.__class__.__name__}): {e.message}")
        print("    Everything else passed. Fix the key/billing and re-run.")
        return 2
    except anthropic.BadRequestError as e:
        print(f"  ⏸ Anthropic request rejected: {e.message}")
        print("    (A billing/credit problem usually surfaces here.) Re-run once resolved.")
        return 2

    from .agent import PolicyAgent  # import here so key errors surface above

    agent = PolicyAgent()
    failures = 0
    try:
        for i, (question, expected) in enumerate(CASES):
            if i > 0:
                # Stay under Voyage's 3-RPM free-tier limit between cases; bursts
                # within a case are handled by the retry in retrieval.embed.
                time.sleep(21)
            result = agent.answer(question)
            ok = result.outcome == expected
            if expected == "answer" and ok:
                ok = bool(result.sources)  # cited answer must carry sources
            status = "PASS" if ok else "FAIL"
            if not ok:
                failures += 1
            print(f"\n  [{status}] expected={expected} got={result.outcome}")
            print(f"  Q: {question}")
            preview = result.text if len(result.text) < 600 else result.text[:600] + " …"
            print("  " + preview.replace("\n", "\n  "))
    finally:
        # Remove exactly the fixture rows (matched on url + content hash) so
        # they never linger next to real ingested chunks for the same URLs.
        with conn.cursor() as cur:
            for c in FIXTURE_CHUNKS:
                cur.execute(
                    "DELETE FROM chunks WHERE source_url = %s AND md5(content) = md5(%s)",
                    (c["source_url"], c["content"]),
                )
        print("\n  (fixture chunks cleaned up)")

    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else f'{failures} CHECK(S) FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
