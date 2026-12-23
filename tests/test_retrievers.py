from pdfutil import FEES, KYC, RISK, make_pdf

from app.ingest.index import index_pdfs
from app.rag.retrievers import hybrid_retrieve, rrf_fuse, tokenize


def test_tokenize_lowercases_and_splits_on_non_alphanumerics():
    assert tokenize("Min. Initial Investment RM1,000.00!") == ["min", "initial", "investment", "rm1", "000", "00"]


def test_rrf_rewards_items_ranked_high_in_both_lists():
    fused = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]])
    assert [key for key, _ in fused][:2] == ["a", "b"] or [key for key, _ in fused][:2] == ["b", "a"]
    assert {key for key, _ in fused} == {"a", "b", "c", "d"}
    scores = dict(fused)
    assert scores["a"] > scores["c"] and scores["b"] > scores["d"]


def test_rrf_item_in_one_list_only_still_appears():
    fused = rrf_fuse([["a"], ["b"]])
    assert {key for key, _ in fused} == {"a", "b"}


def test_hybrid_retrieve_finds_exact_keyword_and_returns_k_hits(tmp_path):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    make_pdf(pdf_dir / "policy.pdf", [FEES, RISK, KYC])
    index_pdfs(pdf_dir, tmp_path / "db")

    hits = hybrid_retrieve("KYC reviews documented", k=2, persist_dir=tmp_path / "db")
    assert len(hits) == 2
    assert hits[0].file == "policy.pdf" and hits[0].page == 3
    assert all(h.text for h in hits)


def test_hybrid_retrieve_empty_index_returns_nothing(tmp_path):
    from app.ingest.index import get_collection

    get_collection(tmp_path / "db")
    assert hybrid_retrieve("anything", k=3, persist_dir=tmp_path / "db") == []
