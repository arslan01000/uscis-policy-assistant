"""Attorney-export PDF: question + cited answer + verbatim source passages.

The point of the export is a hand-off to a licensed attorney or accredited
representative, so it carries the exact retrieved text and URLs (verifiable),
not just the model's prose.
"""

from datetime import datetime, timezone

from fpdf import FPDF

from . import prompts

# Core PDF fonts are Latin-1 only; normalise the few non-Latin-1 characters the
# model and our fixed strings commonly emit instead of shipping a TTF.
_REPLACEMENTS = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "…": "...", "•": "-",
    " ": " ", "⚠️": "", "⚠": "", "→": "->",
}


def _latin1(text: str) -> str:
    for src, dst in _REPLACEMENTS.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def _strip_markdown(text: str) -> str:
    return text.replace("**", "").replace("__", "").replace("`", "")


class _Doc(FPDF):
    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120)
        self.cell(0, 10, f"USCIS Policy Assistant - not legal advice - page {self.page_no()}",
                  align="C")


def build_pdf(question: str, answer_body: str, sources: list[dict]) -> bytes:
    """sources: dicts with n, document_title, section, source_url, source_date, content."""
    pdf = _Doc(format="Letter")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(20, 18, 20)
    pdf.add_page()

    def heading(text: str, size: int = 12):
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", size)
        pdf.set_text_color(20)
        pdf.multi_cell(0, 7, _latin1(text), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    def body(text: str, size: int = 10, color: int = 40, style: str = ""):
        pdf.set_font("Helvetica", style, size)
        pdf.set_text_color(color)
        pdf.multi_cell(0, 5.2, _latin1(text).strip(), new_x="LMARGIN", new_y="NEXT")

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    heading("Summary for attorney review", 16)
    body(f"Generated {generated} by USCIS Policy Assistant", 9, 110)

    heading("Question")
    body(question)

    heading("Answer (from published USCIS policy)")
    body(_strip_markdown(answer_body))

    heading("Cited sources (verbatim retrieved text)")
    for s in sources:
        title = s["document_title"] + (f", {s['section']}" if s.get("section") else "")
        dated = f" - dated {s['source_date']}" if s.get("source_date") else ""
        body(f"[{s['n']}] {title}{dated}", 10, 20, "B")
        body(s["source_url"], 9, 60)
        pdf.ln(1)
        body(s["content"], 9, 70)
        pdf.ln(3)

    heading("Disclaimer", 10)
    body(prompts.DISCLAIMER.replace("---", "").strip(), 9, 90)

    return bytes(pdf.output())
