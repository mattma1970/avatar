"""Hybrid retrieval over an ingested book (AVA-35).

Ported from the ~/rag-docs prototype's query path: dense (Ollama
embeddings) + BM25 sparse legs, fused server-side in Qdrant with
reciprocal rank fusion; dense-only fallback when the book's BM25 vocab is
missing or the query shares no terms with it.

The prototype's separate small-model synthesis step is gone by design:
the chunks BookSearcher returns ARE the tool result the ``book_search``
agent tool (AVA-37) hands to the main LLM, which synthesizes the
utterance (P-AVA-9 design decision, Dec 2026).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

import httpx
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Fusion, FusionQuery, Prefetch, SparseVector

from app.rag.bm25 import BM25Index

logger = logging.getLogger(__name__)

FETCH_PER_RETRIEVER = 20   # prefetch depth before RRF fusion


class BookSearcher:
    """Retrieval over one ingested book's Qdrant collection.

    The collection (and thus the book) is fixed at construction — the
    book_search tool is restricted to its book by construction, not by
    LLM-supplied arguments. ``search`` is async for the agent loop;
    close() releases the Qdrant client.
    """

    def __init__(self, collection, vocab_path, *, qdrant_url, embed_url,
                 embed_model, top_k=5):
        self.collection = collection
        self.vocab_path = Path(vocab_path)
        self.embed_url = embed_url
        self.embed_model = embed_model
        self.top_k = top_k
        self._client = AsyncQdrantClient(url=qdrant_url)
        self._bm25 = None  # lazily loaded + cached per instance

    def _load_bm25(self):
        """Load (and cache) the book's BM25 vocab; None when absent."""
        if self._bm25 is None and self.vocab_path.is_file():
            self._bm25 = BM25Index.load(str(self.vocab_path))
        return self._bm25

    async def _embed(self, text):
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{self.embed_url}/api/embed",
                json={"model": self.embed_model, "input": [text]},
            )
            resp.raise_for_status()
            return resp.json()["embeddings"][0]

    async def search(self, query, dense_only=False):
        """Return up to top_k chunks as dicts:

        ``{heading_path, chunk_index, text, score}`` — exactly the shape
        the book_search tool result carries to the main LLM.
        """
        dense = await self._embed(query)
        prefetch = [Prefetch(query=dense, using="dense",
                             limit=FETCH_PER_RETRIEVER)]

        if not dense_only:
            bm25 = self._load_bm25()
            if bm25 is None:
                logger.info("no BM25 vocab at %s — dense-only retrieval",
                            self.vocab_path)
            else:
                s_idx, s_vals = bm25.query_vector(query)
                if s_idx:
                    prefetch.append(Prefetch(
                        query=SparseVector(indices=s_idx, values=s_vals),
                        using="bm25",
                        limit=FETCH_PER_RETRIEVER,
                    ))
                else:
                    logger.info("no query terms in BM25 vocab — "
                                "dense-only retrieval")

        if len(prefetch) == 1:
            hits = (await self._client.query_points(
                self.collection, query=dense, using="dense",
                limit=self.top_k,
            )).points
        else:
            # Server-side Reciprocal Rank Fusion over both retrievers
            hits = (await self._client.query_points(
                self.collection,
                query=FusionQuery(fusion=Fusion.RRF),
                prefetch=prefetch,
                limit=self.top_k,
                with_prefetch_scores=True,
            )).points

        return [{
            "heading_path": p.payload.get("heading_path", ""),
            "chunk_index": p.payload.get("chunk_index", 0),
            "text": p.payload.get("text", ""),
            "score": p.score,
        } for p in hits]

    async def close(self):
        await self._client.close()


def main(argv=None):
    """Debug CLI: print retrieved chunks (no synthesis — by design)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("query", help="Question to ask the index")
    ap.add_argument("--collection", required=True,
                    help="Qdrant collection, e.g. book_<slug>")
    ap.add_argument("--vocab", required=True,
                    help="path to the book's vocab.json (BM25 index)")
    ap.add_argument("-k", "--top-k", type=int, default=None,
                    help="chunks to retrieve (default: RAG_TOP_K)")
    ap.add_argument("--dense-only", action="store_true",
                    help="Skip BM25 sparse retrieval (dense vectors only)")
    args = ap.parse_args(argv)

    from app.config import settings
    searcher = BookSearcher(
        args.collection, args.vocab,
        qdrant_url=settings.rag_qdrant_url,
        embed_url=settings.rag_embed_url,
        embed_model=settings.rag_embed_model,
        top_k=args.top_k or settings.rag_top_k,
    )

    async def run():
        try:
            hits = await searcher.search(args.query, dense_only=args.dense_only)
            if not hits:
                print("No results.")
                return
            for i, h in enumerate(hits, 1):
                print(f"--- Result {i} (score {h['score']:.3f}) | "
                      f"{h['heading_path'] or '(none)'} ---")
                print(h["text"][:600])
                print()
        finally:
            await searcher.close()

    asyncio.run(run())


if __name__ == "__main__":
    main()