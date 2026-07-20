"""Corpus ingestion: USCIS Policy Manual Volume 12 + form instruction PDFs.

Run:  python -m uscis_assistant.ingest [--forms N-400 I-130 I-485] [--limit-chapters N]

Crawl is restricted to uscis.gov. Chapter URLs are discovered by following
links from the volume page (never constructed). Every chunk stores the real
page/PDF URL it came from and the real date shown by the source (latest
policy-update date for Policy Manual chapters, edition date for form
instructions); if no date is shown, source_date is NULL.

Re-running is idempotent: chunks already in the DB (same source_url + content)
are skipped before embedding, and inserts use ON CONFLICT DO NOTHING.
"""

import argparse
import hashlib
import io
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from . import retrieval

BASE = "https://www.uscis.gov"
VOLUME_URL = "https://www.uscis.gov/policy-manual/volume-12"
ALL_FORMS_URL = "https://www.uscis.gov/forms/all-forms"
DEFAULT_FORMS = ["N-400", "I-130", "I-485"]

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

MAX_CHUNK_CHARS = 2400
MIN_CHUNK_CHARS = 200
EMBED_BATCH_SIZE = 12   # ~7K tokens/batch, under Voyage free-tier TPM
BATCH_PAUSE_S = 21      # Voyage free tier is 3 requests/minute
FETCH_PAUSE_S = 0.5     # politeness delay between page fetches

PART_HREF = re.compile(r"^/policy-manual/volume-12-part-[a-z]$")
CHAPTER_HREF = re.compile(r"^/policy-manual/volume-12-part-[a-z]-chapter-\d+$")


@dataclass
class Report:
    per_document: dict[str, int] = field(default_factory=dict)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (url, reason)
    already_present: int = 0
    inserted: int = 0


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def fetch(client: httpx.Client, url: str, report: Report, *, binary: bool = False):
    """GET with retries; on persistent failure records a skip and returns None."""
    if not url.startswith(BASE):
        report.skipped.append((url, "outside uscis.gov — not followed"))
        return None
    for attempt in range(3):
        try:
            resp = client.get(url)
            if resp.status_code == 200:
                time.sleep(FETCH_PAUSE_S)
                return resp.content if binary else resp.text
            reason = f"HTTP {resp.status_code}"
        except httpx.HTTPError as e:
            reason = f"{e.__class__.__name__}: {e}"
        if attempt < 2:
            time.sleep(3 * (attempt + 1))
    report.skipped.append((url, reason))
    return None


def split_long(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split on paragraph boundaries into pieces of at most `limit` chars."""
    if len(text) <= limit:
        return [text]
    pieces, current = [], ""
    for para in text.split("\n\n"):
        if current and len(current) + len(para) + 2 > limit:
            pieces.append(current.strip())
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
        while len(current) > limit:  # single paragraph longer than the limit
            pieces.append(current[:limit].strip())
            current = current[limit:]
    if current.strip():
        pieces.append(current.strip())
    return pieces


# ── Policy Manual ────────────────────────────────────────────────────────────

def chapter_sections(container) -> list[tuple[str, str]]:
    """[(heading, text)] split at h2/h3 boundaries; Footnotes dropped."""
    sections: list[tuple[str, list[str]]] = []
    current_h2, current_h3, buf = "", "", []

    def flush():
        if buf:
            heading = " › ".join(h for h in (current_h2, current_h3) if h)
            sections.append((heading, list(buf)))
            buf.clear()

    elements = [el for el in container.children if getattr(el, "name", None)]
    if len(elements) < 3:  # content nested one level deeper than expected
        inner = container.find(["p", "h2"])
        if inner is not None:
            elements = [el for el in inner.parent.children if getattr(el, "name", None)]

    for el in elements:
        if el.name in ("h2", "h3"):
            flush()
            heading_text = _clean(el.get_text(" ", strip=True))
            if el.name == "h2":
                current_h2, current_h3 = heading_text, ""
            else:
                current_h3 = heading_text
        else:
            text = _clean(el.get_text(" ", strip=True))
            if text:
                buf.append(text)
    flush()

    return [
        (heading, "\n\n".join(paras))
        for heading, paras in sections
        if not heading.lower().startswith("footnote")
    ]


def latest_update_date(soup) -> date | None:
    dates = []
    for t in soup.find_all("time"):
        dt = t.get("datetime")
        if dt:
            try:
                dates.append(datetime.fromisoformat(dt.replace("Z", "+00:00")).date())
            except ValueError:
                pass
    return max(dates) if dates else None


def ingest_policy_manual(client, report: Report, limit_chapters: int | None) -> list[dict]:
    vol_html = fetch(client, VOLUME_URL, report)
    if vol_html is None:
        return []
    vol_soup = BeautifulSoup(vol_html, "html.parser")
    vol_h1 = vol_soup.find("h1")
    vol_title = _clean(vol_h1.get_text(" ", strip=True)) if vol_h1 else "Volume 12"
    document_title = f"USCIS Policy Manual, {vol_title}"

    part_paths = sorted({a["href"] for a in vol_soup.find_all("a", href=True)
                         if PART_HREF.match(a["href"])})
    print(f"Volume page: found {len(part_paths)} parts")

    rows: list[dict] = []
    chapters_done = 0
    for part_path in part_paths:
        part_html = fetch(client, BASE + part_path, report)
        if part_html is None:
            continue
        part_soup = BeautifulSoup(part_html, "html.parser")
        part_h1 = part_soup.find("h1")
        part_title = _clean(part_h1.get_text(" ", strip=True)) if part_h1 else part_path
        chapter_paths = sorted(
            {a["href"] for a in part_soup.find_all("a", href=True)
             if CHAPTER_HREF.match(a["href"]) and a["href"].startswith(part_path)},
            key=lambda p: int(p.rsplit("-", 1)[1]),
        )
        print(f"  {part_title}: {len(chapter_paths)} chapters")

        for ch_path in chapter_paths:
            if limit_chapters is not None and chapters_done >= limit_chapters:
                return rows
            ch_url = BASE + ch_path
            ch_html = fetch(client, ch_url, report)
            if ch_html is None:
                continue
            ch_soup = BeautifulSoup(ch_html, "html.parser")
            h1 = ch_soup.find("h1")
            ch_title = _clean(h1.get_text(" ", strip=True)) if h1 else ch_path
            container = ch_soup.select_one(".tabcontent--guidance .field--name-body")
            if container is None:
                report.skipped.append((ch_url, "no guidance content container found"))
                continue
            ch_date = latest_update_date(ch_soup)

            n_before = len(rows)
            for heading, text in chapter_sections(container):
                for piece in split_long(text):
                    if len(piece) < MIN_CHUNK_CHARS:
                        continue
                    context = " › ".join(x for x in (part_title, ch_title, heading) if x)
                    rows.append({
                        "document_title": document_title,
                        "section": context,
                        "source_url": ch_url,
                        "source_date": ch_date.isoformat() if ch_date else None,
                        "content": f"{context}\n\n{piece}",
                    })
            print(f"    {ch_title}: {len(rows) - n_before} chunks"
                  + (f" (updated {ch_date})" if ch_date else ""))
            chapters_done += 1
    return rows


# ── Form instructions ────────────────────────────────────────────────────────

def ingest_form_instructions(client, report: Report, forms: list[str]) -> list[dict]:
    html = fetch(client, ALL_FORMS_URL, report)
    if html is None:
        return []
    soup = BeautifulSoup(html, "html.parser")

    form_pages: dict[str, str] = {}
    for a in soup.find_all("a", href=True):
        text = _clean(a.get_text(" ", strip=True))
        for form in forms:
            if form not in form_pages and re.match(rf"^{re.escape(form)}\s*[,|]", text):
                form_pages[form] = BASE + a["href"] if a["href"].startswith("/") else a["href"]
    for form in forms:
        if form not in form_pages:
            report.skipped.append((ALL_FORMS_URL, f"no link found for form {form}"))
    print(f"All-forms page: resolved {sorted(form_pages)} of {forms}")

    rows: list[dict] = []
    for form, page_url in form_pages.items():
        page_html = fetch(client, page_url, report)
        if page_html is None:
            continue
        page_soup = BeautifulSoup(page_html, "html.parser")
        h1 = page_soup.find("h1")
        form_title = _clean(h1.get_text(" ", strip=True)) if h1 else form

        # Edition date as shown on the form page (MM/DD/YY)
        edition = None
        m = re.search(r"Edition Date\s*([0-9]{2}/[0-9]{2}/[0-9]{2,4})",
                      page_soup.get_text(" ", strip=True))
        if m:
            try:
                fmt = "%m/%d/%y" if len(m.group(1)) == 8 else "%m/%d/%Y"
                edition = datetime.strptime(m.group(1), fmt).date()
            except ValueError:
                pass

        pdf_url = None
        for a in page_soup.find_all("a", href=True):
            if a["href"].lower().endswith(".pdf") and "instructions for form" in a.get_text(" ", strip=True).lower():
                pdf_url = BASE + a["href"] if a["href"].startswith("/") else a["href"]
                break
        if pdf_url is None:
            report.skipped.append((page_url, "no 'Instructions for Form …' PDF link found"))
            continue

        pdf_bytes = fetch(client, pdf_url, report, binary=True)
        if pdf_bytes is None:
            continue
        reader = PdfReader(io.BytesIO(pdf_bytes))
        document_title = f"Instructions for {form_title}"
        n_before = len(rows)
        for page_num, page in enumerate(reader.pages, 1):
            text = _clean(page.extract_text() or "")
            for piece in split_long(text):
                if len(piece) < MIN_CHUNK_CHARS:
                    continue
                rows.append({
                    "document_title": document_title,
                    "section": f"Page {page_num}",
                    "source_url": pdf_url,
                    "source_date": edition.isoformat() if edition else None,
                    "content": f"{document_title} (page {page_num})\n\n{piece}",
                })
        print(f"  {document_title}: {len(reader.pages)} pages → {len(rows) - n_before} chunks"
              + (f" (edition {edition})" if edition else ""))
    return rows


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forms", nargs="+", default=DEFAULT_FORMS)
    parser.add_argument("--limit-chapters", type=int, default=None,
                        help="ingest only the first N chapters (for testing)")
    args = parser.parse_args()

    report = Report()
    conn = retrieval.connect()
    retrieval.ensure_schema(conn)
    vo = retrieval.voyage_client()

    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30,
                      follow_redirects=True) as client:
        rows = ingest_policy_manual(client, report, args.limit_chapters)
        rows += ingest_form_instructions(client, report, args.forms)

    # Skip chunks already in the DB so re-runs don't re-embed anything.
    urls = sorted({r["source_url"] for r in rows})
    existing = retrieval.existing_content_hashes(conn, urls)
    fresh = [r for r in rows
             if (r["source_url"], hashlib.md5(r["content"].encode()).hexdigest()) not in existing]
    report.already_present = len(rows) - len(fresh)

    n_batches = (len(fresh) + EMBED_BATCH_SIZE - 1) // EMBED_BATCH_SIZE
    if fresh:
        eta_min = n_batches * BATCH_PAUSE_S / 60
        print(f"\nEmbedding {len(fresh)} new chunks in {n_batches} batches "
              f"(~{eta_min:.0f} min at Voyage free-tier rate)…")
    for b in range(n_batches):
        if b > 0:
            time.sleep(BATCH_PAUSE_S)
        batch = fresh[b * EMBED_BATCH_SIZE:(b + 1) * EMBED_BATCH_SIZE]
        n = retrieval.insert_chunks(conn, vo, batch)
        report.inserted += n
        for row in batch:
            report.per_document[row["document_title"]] = (
                report.per_document.get(row["document_title"], 0) + 1)
        print(f"  batch {b + 1}/{n_batches}: +{n} inserted", flush=True)

    # ── summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("INGESTION SUMMARY")
    print(f"  chunks discovered:      {len(rows)}")
    print(f"  already in DB (skipped):{report.already_present:>5}")
    print(f"  newly inserted:         {report.inserted:>5}")
    print("\n  per document (newly inserted):")
    for doc, n in sorted(report.per_document.items()):
        print(f"    {n:>5}  {doc}")
    if report.skipped:
        print(f"\n  skipped URLs ({len(report.skipped)}):")
        for url, reason in report.skipped:
            print(f"    - {url}  [{reason}]")
    else:
        print("\n  skipped URLs: none")
    total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(f"\n  total chunks now in DB: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
