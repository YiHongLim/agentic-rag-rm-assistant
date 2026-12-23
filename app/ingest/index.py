"""Chunk PDF pages and store them in a persistent Chroma collection.

Chunks never cross a page boundary, so every chunk carries an exact (file, page)
for citations. Each stored chunk starts with its document's name (titles.py). Embeddings use Chroma's built-in ONNX all-MiniLM-L6-v2 (no torch).

Run:  python -m app.ingest.index
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from app.ingest.pdf_loader import Page, load_pdf
from app.ingest.titles import with_title

COLLECTION = "docs"
CHUNK_SIZE = 800  # characters
CHUNK_OVERLAP = 100
BATCH = 256

DEFAULT_PDF_DIR = Path("data/pdfs")
DEFAULT_DB_DIR = Path("chroma_db")


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    file: str
    page: int
    chunk: int  # index of the chunk within its page


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into chunks of at most `size` characters, cut at spaces, with `overlap` characters shared."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = " ".join(text.split())
    if not text:
        return []

    chunks: list[str] = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = text.rfind(" ", start + size // 2, end + 1)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        nxt = end - overlap
        if nxt <= start:
            nxt = end
        else:
            space = text.find(" ", nxt, end)
            nxt = space + 1 if space != -1 else end
        start = nxt
    return chunks


def build_chunks(pages: list[Page], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for i, piece in enumerate(chunk_text(page.text, size, overlap)):
            chunks.append(
                Chunk(id=f"{page.file}::p{page.page}::c{i}", text=piece, file=page.file, page=page.page, chunk=i)
            )
    return chunks


def _client(persist_dir: str | Path):
    return chromadb.PersistentClient(path=str(persist_dir))


def get_collection(persist_dir: str | Path = DEFAULT_DB_DIR, name: str = COLLECTION):
    return _client(persist_dir).get_or_create_collection(
        name=name,
        embedding_function=DefaultEmbeddingFunction(),
        configuration={"hnsw": {"space": "cosine"}},
    )


def index_pdfs(
    pdf_dir: str | Path = DEFAULT_PDF_DIR,
    persist_dir: str | Path = DEFAULT_DB_DIR,
    name: str = COLLECTION,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> dict:
    """Rebuild the collection from every PDF in `pdf_dir`. Returns summary stats."""
    pdf_dir = Path(pdf_dir)
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"PDF folder not found: {pdf_dir}")

    pdf_paths = sorted(p for p in pdf_dir.iterdir() if p.suffix.lower() == ".pdf")
    pages: list[Page] = []
    skipped: list[str] = []
    for path in pdf_paths:
        loaded = load_pdf(path)
        if loaded:
            pages.extend(loaded)
        else:
            skipped.append(path.name)

    chunks = build_chunks(pages, size, overlap)

    client = _client(persist_dir)
    try:
        client.delete_collection(name)  # rebuild from scratch: re-running never duplicates
    except Exception:
        pass  # collection did not exist yet
    col = client.create_collection(
        name=name,
        embedding_function=DefaultEmbeddingFunction(),
        configuration={"hnsw": {"space": "cosine"}},
    )
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i : i + BATCH]
        col.add(
            ids=[c.id for c in batch],
            documents=[with_title(c.file, c.text) for c in batch],
            metadatas=[{"file": c.file, "page": c.page, "chunk": c.chunk} for c in batch],
        )

    return {
        "files": len(pdf_paths) - len(skipped),
        "pages": len(pages),
        "chunks": len(chunks),
        "skipped_files": skipped,
    }


if __name__ == "__main__":
    stats = index_pdfs()
    print(f"Indexed {stats['files']} files, {stats['pages']} pages, {stats['chunks']} chunks")
    if stats["skipped_files"]:
        print("No extractable text (skipped):", ", ".join(stats["skipped_files"]), file=sys.stderr)
