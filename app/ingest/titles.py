"""Readable document names, put at the start of every indexed chunk and next to each source the model reads.

A chunk often does not say which document it is from: Eastspring's fee sits in a chunk that never names the fund, and
the file is called factsheetMYESGDF.pdf. Without a name the model once gave that fee for the KAF fund.

New PDF: add a line here, then rebuild the index (python -m app.ingest.index). Without a line the file name is used.
"""
from __future__ import annotations

from pathlib import Path

TITLES = {
    "20240612 FINMA Aufsichtsmitteilung 04 2024.pdf": "FINMA Guidance 04/2024 on operational risks",
    "Diskussionspapier 20101022 Rechts Reputationsrisiken grenzueberschr Geschaeft.pdf":
        "FINMA position paper on risks in cross-border financial services",
    "ESMA35-43-3172_Guidelines_on_certain_aspects_of_the_MiFID_II_suitability_requirements.pdf":
        "ESMA guidelines on MiFID II suitability",
    "ESMA35-43-3448_Guidelines_on_product_governance.pdf": "ESMA guidelines on product governance",
    "en_Principal_Global_Multi_Asset_Income_Fund_-_Class_MYR_MYR_FFS.pdf":
        "Principal Global Multi Asset Income Fund factsheet",
    "factsheetMYESGDF.pdf": "Eastspring Investments Global Equity Fund factsheet",
    "factsheetMYKAFBF.pdf": "KAF Bond Fund factsheet",
    "factsheetMYNAMSDEM - Amova Singapore Dividend.pdf": "Amova Singapore Dividend Equity Fund factsheet",
    "finma rs 2023 01 20221207.pdf": "FINMA Circular 2023/1 Operational risks and resilience",
    "imf.pdf": "IMF World Economic Outlook",
}


def document_title(file: str) -> str:
    return TITLES.get(file) or Path(file).stem.replace("_", " ")


def source_label(file: str, page: int) -> str:
    return f"{document_title(file)} ({file}, page {page})"


def with_title(file: str, text: str) -> str:
    return f"{document_title(file)}\n{text}"


def without_title(file: str, text: str) -> str:
    """The page's own words, for showing to the user."""
    return text.removeprefix(document_title(file) + "\n")
