import pytest
from pdfutil import FEES, KYC, RISK, make_pdf

from app.ingest.index import build_chunks, chunk_text, get_collection, index_pdfs
from app.ingest.pdf_loader import Page, load_pdf


# ---------- loader ----------

def test_load_pdf_numbers_pages_from_one_and_skips_empty(tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", [RISK, "", FEES])
    pages = load_pdf(pdf)
    assert [p.page for p in pages] == [1, 3]  # page 2 has no text, numbering is not shifted
    assert all(p.file == "doc.pdf" for p in pages)
    assert "risk profile" in pages[0].text
    assert "management fee" in pages[1].text


# ---------- chunking ----------

def test_chunk_text_empty_returns_nothing():
    assert chunk_text("   \n ") == []


def test_chunk_text_size_overlap_and_coverage():
    words = [f"w{i}" for i in range(500)]
    chunks = chunk_text(" ".join(words), size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    covered = set(" ".join(chunks).split())
    assert covered == set(words)  # nothing dropped, no word cut in half
    assert set(chunks[0].split()[-2:]) & set(chunks[1].split())  # consecutive chunks overlap


def test_chunk_text_short_text_is_one_chunk():
    assert chunk_text("Short text.", size=100, overlap=20) == ["Short text."]


def test_chunks_never_cross_pages_and_keep_metadata():
    pages = [Page("a.pdf", 1, RISK * 5), Page("a.pdf", 2, FEES * 5)]
    chunks = build_chunks(pages, size=120, overlap=20)
    assert {c.page for c in chunks} == {1, 2}
    for c in chunks:
        assert c.file == "a.pdf"
        source_words = set(pages[c.page - 1].text.split())
        assert set(c.text.split()) <= source_words  # every word comes from its own page
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))


# ---------- index ----------

def test_index_pdfs_and_query_returns_right_file_and_page(tmp_path):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    make_pdf(pdf_dir / "policy.pdf", [FEES, RISK])
    make_pdf(pdf_dir / "kyc.pdf", [KYC])
    make_pdf(pdf_dir / "scan.pdf", ["", ""])  # image-only: no text

    stats = index_pdfs(pdf_dir, tmp_path / "db")
    assert stats["files"] == 2
    assert stats["pages"] == 3
    assert stats["skipped_files"] == ["scan.pdf"]
    assert stats["chunks"] >= 3

    col = get_collection(tmp_path / "db")
    res = col.query(query_texts=["maximum equity exposure for a cautious investor"], n_results=1)
    meta = res["metadatas"][0][0]
    assert (meta["file"], meta["page"]) == ("policy.pdf", 2)


def test_reindex_replaces_instead_of_duplicating(tmp_path):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    make_pdf(pdf_dir / "policy.pdf", [RISK])
    first = index_pdfs(pdf_dir, tmp_path / "db")
    second = index_pdfs(pdf_dir, tmp_path / "db")
    assert first["chunks"] == second["chunks"]
    assert get_collection(tmp_path / "db").count() == second["chunks"]


def test_index_pdfs_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        index_pdfs(tmp_path / "nope", tmp_path / "db")
