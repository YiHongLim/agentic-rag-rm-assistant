from pdfutil import FEES, make_pdf

from app.ingest.index import get_collection, index_pdfs
from app.ingest.titles import TITLES, document_title, source_label, with_title
from app.rag import grader
from app.rag.baseline import Hit, build_prompt, extract_citations
from eval.golden import load_golden

EASTSPRING = Hit(text="Annual Management Fee: Up to 1.80%", file="factsheetMYESGDF.pdf", page=1, distance=0.1)


def test_a_known_file_gets_its_readable_name_and_an_unknown_one_its_file_name():
    assert "Eastspring" in document_title("factsheetMYESGDF.pdf")
    assert document_title("new_fund_factsheet.pdf") == "new fund factsheet"


def test_every_document_the_golden_questions_use_has_a_name():
    files = {e["file"] for item in load_golden() for e in item["expected"]}
    assert files and files <= set(TITLES)


def test_the_label_keeps_the_file_and_page():
    assert source_label("factsheetMYESGDF.pdf", 1) == (
        "Eastspring Investments Global Equity Fund factsheet (factsheetMYESGDF.pdf, page 1)")


def test_the_model_and_the_grader_see_whose_text_they_are_reading():
    _, user = build_prompt("What does the KAF Bond Fund charge?", [EASTSPRING])
    assert "[1] Eastspring Investments Global Equity Fund factsheet" in user
    assert "[1] Eastspring Investments Global Equity Fund factsheet" in grader._format_sources([EASTSPRING])


def test_every_indexed_chunk_starts_with_its_documents_name(tmp_path):
    (tmp_path / "pdfs").mkdir()
    make_pdf(tmp_path / "pdfs" / "factsheetMYKAFBF.pdf", [FEES * 20])
    index_pdfs(tmp_path / "pdfs", tmp_path / "db")
    docs = get_collection(tmp_path / "db").get()["documents"]
    assert len(docs) > 1 and all(d.startswith("KAF Bond Fund factsheet\n") for d in docs)


def test_the_source_quote_shown_to_the_user_is_the_pages_own_words():
    hit = Hit(text=with_title("factsheetMYKAFBF.pdf", "Annual fee 0.40%"), file="factsheetMYKAFBF.pdf", page=1, distance=0)
    assert extract_citations("It is 0.40% [1].", [hit])[0].snippet == "Annual fee 0.40%"
