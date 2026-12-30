"""Ingest a .docx book into Qdrant for book RAG (AVA-35).

Ported from the ~/rag-docs prototype (no imports or paths outside the
repo). Pipeline:

- Extract paragraphs + tables in document order (python-docx)
- Heading-aware chunking: Heading 1-4 styles flush the buffer, TOC styles
  are skipped, chunks stay under ~900 chars, and the heading path is
  recorded (and prepended for embedding context)
- Dense embeddings via Ollama ``/api/embed`` (RAG_EMBED_MODEL, default
  nomic-embed-text, 768 dims, cosine)
- BM25 sparse index fitted over the chunk texts (vocab persisted per book)
- Upsert dense + BM25 named vectors into Qdrant collection ``book_<slug>``
  (recreated on each run — re-ingesting a slug replaces its collection)

Run inside the backend container (or anywhere with the RAG_* env set):

    python -m app.rag.ingest /data/books/my-book.docx --title "My Book"

Ingest artifacts (the BM25 vocab) land under
``RAG_DATA_DIR/books/<slug>/vocab.json``; each successful ingest adds or
replaces the book's entry in the ``RAG_DATA_DIR/books/manifest.json``
catalog (``list_books()`` / ``GET /books`` read it — AVA-36). Qdrant
itself is the compose ``qdrant`` service (RAG_QDRANT_URL). Keep source
.docx files under ./data (gitignored) so the backend container can reach
them.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import docx
import httpx
from docx.table import Table
from docx.text.paragraph import Paragraph
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, PointStruct, SparseVector, SparseVectorParams, VectorParams,
)

from app.config import settings
from app.rag.bm25 import BM25Index
from app.rag.books import upsert_book

MAX_CHUNK = 900     # max chars per chunk (flush once a paragraph crosses it)
SKIP_STYLES = {"TOC Heading", "toc 1", "toc 2", "toc 3", "toc 4"}
EMBED_BATCH = 32    # texts per /api/embed request
UPSERT_BATCH = 64   # points per Qdrant upsert


def iter_block_items(parent):
    """Yield Paragraph/Table objects in document order."""
    body = parent.element.body
    for child in body.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, parent)
        elif child.tag.endswith("}tbl"):
            yield Table(child, parent)


def table_to_text(table):
    rows = []
    for row in table.rows:
        cells = [c.text.strip().replace("\n", " ") for c in row.cells]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def build_chunks(path):
    """Return list of dicts: {text, heading_path, order}."""
    doc = docx.Document(path)
    heading_path = []  # [(level, text), ...]
    buffer = []        # accumulated text pieces
    buf_len = 0
    chunks = []

    def flush():
        nonlocal buffer, buf_len
        if buffer:
            text = "\n".join(buffer).strip()
            if text:
                chunks.append({
                    "text": text,
                    "heading_path": " > ".join(t for _, t in heading_path),
                    "order": len(chunks),
                })
            buffer = []
            buf_len = 0

    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            style = block.style.name
            text = block.text.strip()
            if not text or style in SKIP_STYLES:
                continue
            m = re.match(r"Heading (\d)", style)
            if m:
                flush()
                level = int(m.group(1))
                heading_path = [(l, t) for l, t in heading_path if l < level]
                heading_path.append((level, text))
                continue
            buffer.append(text)
            buf_len += len(text) + 1
            if buf_len >= MAX_CHUNK:
                flush()
        else:  # Table
            text = table_to_text(block)
            if text:
                buffer.append(text)
                buf_len += len(text) + 1
                if buf_len >= MAX_CHUNK:
                    flush()
    flush()
    return chunks


def slugify(text):
    """Book title / file name -> collection-safe ASCII slug."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "book"


def embed(texts, url, model):
    """Embed a batch of texts via Ollama; returns list of vectors."""
    resp = httpx.post(
        f"{url}/api/embed",
        json={"model": model, "input": texts},
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Ingest a .docx book into the book RAG Qdrant index.")
    ap.add_argument("docx", help="path to the .docx to ingest")
    ap.add_argument("--title", default=None,
                    help="book title (default: the file name stem)")
    ap.add_argument("--slug", default=None,
                    help="book slug (default: slugified title; the Qdrant "
                         "collection is book_<slug>)")
    args = ap.parse_args(argv)

    docx_path = Path(args.docx)
    if not docx_path.is_file():
        ap.error(f"no such file: {docx_path}")
    title = args.title or docx_path.stem
    slug = args.slug or slugify(title)
    collection = f"book_{slug}"
    vocab_path = (Path(settings.rag_data_dir) / "books" / slug / "vocab.json")

    print(f"Ingesting {docx_path} as '{title}' (slug: {slug})")
    chunks = build_chunks(str(docx_path))
    if not chunks:
        ap.error("no text extracted — nothing to ingest")
    print(f"{len(chunks)} chunks built")

    # Embed in batches; prepend the heading path for embedding context
    vectors = []
    t0 = time.time()
    for i in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[i:i + EMBED_BATCH]
        texts = [
            f"{c['heading_path']}\n\n{c['text']}" if c["heading_path"] else c["text"]
            for c in batch
        ]
        vectors.extend(embed(texts, settings.rag_embed_url,
                             settings.rag_embed_model))
        print(f"  embedded {min(i + EMBED_BATCH, len(chunks))}/{len(chunks)} "
              f"({time.time() - t0:.0f}s)")

    dim = len(vectors[0])
    print(f"Vector dim: {dim} ({settings.rag_embed_model})")

    # BM25 sparse index over the chunk texts (per-book vocab)
    print("Building BM25 index...")
    bm25 = BM25Index()
    bm25.fit([c["text"] for c in chunks])
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    bm25.save(str(vocab_path))
    print(f"  vocab: {len(bm25.vocab)} terms, avg doc length: "
          f"{bm25.avg_dl:.0f} tokens (saved to {vocab_path})")

    client = QdrantClient(url=settings.rag_qdrant_url)
    # Recreate the collection: re-ingesting a slug replaces its index
    if client.collection_exists(collection):
        client.delete_collection(collection)
        print(f"Dropped old collection '{collection}'")
    client.create_collection(
        collection,
        vectors_config={"dense": VectorParams(size=dim, distance=Distance.COSINE)},
        sparse_vectors_config={"bm25": SparseVectorParams()},
    )

    points = []
    for i, (c, vec) in enumerate(zip(chunks, vectors)):
        s_idx, s_vals = bm25.sparse_vector(c["text"])
        points.append(PointStruct(
            id=i,
            vector={
                "dense": vec,
                "bm25": SparseVector(indices=s_idx, values=s_vals),
            },
            payload={
                "text": c["text"],
                "heading_path": c["heading_path"],
                "chunk_index": c["order"],
                "source": docx_path.name,
            },
        ))
    for i in range(0, len(points), UPSERT_BATCH):
        client.upsert(collection, points=points[i:i + UPSERT_BATCH])
    info = client.count(collection)
    print(f"Done. {info.count} points in '{collection}' "
          f"({time.time() - t0:.0f}s total)")

    # Catalog: add/replace this book's manifest entry (keyed by slug, so
    # re-ingest updates in place — AVA-36).
    entry = upsert_book(slug, title, info.count, settings.rag_embed_model)
    print(f"Manifest updated: {entry}")
    print(f"Book '{title}' -> collection '{collection}', vocab '{vocab_path}'")


if __name__ == "__main__":
    main()