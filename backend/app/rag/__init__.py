"""Book RAG pipeline (AVA-35): docx ingest + hybrid retrieval.

Ported from the ~/rag-docs prototype into the backend so the ``book_search``
agent tool (AVA-37) can serve ingested books from the compose ``qdrant``
service. Modules:

- bm25:   BM25 scoring utilities (doc/query sparse vectors, vocab I/O)
- books:  manifest catalog of ingested books (list_books / upsert_book)
- ingest: CLI — ``python -m app.rag.ingest <book.docx>`` builds a
          ``book_<slug>`` collection (dense + BM25 vectors) plus the
          book's BM25 vocab under RAG_DATA_DIR
- search: BookSearcher — hybrid dense+BM25 retrieval fused with RRF in
          Qdrant. The chunks it returns ARE the tool result the main LLM
          synthesizes (no separate synthesis model — design decision,
          Dec 2026, P-AVA-9). Import it explicitly
          (``from app.rag.search import BookSearcher``) — re-exporting it
          here would make ``python -m app.rag.search`` warn.
"""

from app.rag.bm25 import BM25Index

__all__ = ["BM25Index"]