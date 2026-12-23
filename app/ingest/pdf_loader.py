"""Read PDFs page by page so every piece of text keeps its file name and page number."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pdfplumber


@dataclass(frozen=True)
class Page:
    file: str  # file name only, e.g. "imf.pdf"
    page: int  # 1-based, matches the number printed in a PDF viewer
    text: str


def load_pdf(path: str | Path) -> list[Page]:
    """Return one Page per page that has extractable text.

    Pages without text (e.g. scanned images) are skipped; numbering is NOT shifted,
    so a kept page always has its true page number.
    """
    path = Path(path)
    pages: list[Page] = []
    with pdfplumber.open(path) as pdf:
        for number, pdf_page in enumerate(pdf.pages, start=1):
            text = (pdf_page.extract_text() or "").strip()
            if text:
                pages.append(Page(file=path.name, page=number, text=text))
    return pages
