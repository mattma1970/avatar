"""Small, explicit registry of tools available to the chat agent."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

log = logging.getLogger(__name__)


# AVA-44: metadata questions about the selected book ("Who wrote",
# "what is the title of this book?") name the book only implicitly. Their
# generic wording matches chapters ("wrote" appears in stories) instead of
# the title page/About the Author chunk; appending the bound book title
# makes hybrid retrieval surface those chunks first.
_METADATA_QUERY_RE = re.compile(
    r"\b(?:author|authors?|wrote|written|writer|title|titled|"
    r"published|publisher|publication|copyright|isbn|edition|"
    r"book\s+called|this\s+book\s+called)\b",
    re.IGNORECASE,
)


def _augment_book_query(query: str, book_title: str) -> str:
    """Return the retrieval query, naming the book for metadata questions.

    Content questions are left untouched (appending the title would make
    the title page outrank the relevant chapters). Queries that already
    name the book are left untouched too.
    """
    title = (book_title or "").strip()
    if not title or title.lower() in query.lower():
        return query
    if not _METADATA_QUERY_RE.search(query):
        return query
    return f"{query} {title}"


class Tool(Protocol):
    name: str
    description: str
    parameters: dict[str, Any]

    async def execute(self, arguments: dict[str, Any]) -> dict[str, Any]: ...


class ToolFailure(RuntimeError):
    """Expected, user-safe failure while executing a registered tool."""

    def __init__(self, message: str, *, timed: bool = False):
        super().__init__(message)
        self.timed = timed


@dataclass(frozen=True)
class ToolExecution:
    result: dict[str, Any]
    duration_ms: float | None
    error: bool = False


class FirecrawlSearch:
    name = "web_search"
    description = (
        "Verify a factual question about the world - people, places, "
        "events, science, technology, products, history, definitions, "
        "news - against live web sources, or fulfil an explicit request "
        "to search or look something up ('search for X', 'search online "
        "for X', 'look up X', 'can you find...'). Used for every factual "
        "question - including well-known facts, why and how questions, "
        "what-is-new questions, comparisons, and version or "
        "recommendation questions - and questions wrapped in politeness "
        "('hi, what is ...?', 'thanks - what is ...?'). The assistant "
        "never states facts from memory.")
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A concise web search query.",
                "minLength": 1,
                "maxLength": 500,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, api_key: str = "", timeout_s: float = 12.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.transport = transport

    async def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ToolFailure("web_search requires a non-empty query")
        query = query.strip()
        if len(query) > 500:
            raise ToolFailure("web_search query exceeds 500 characters")
        if not self.api_key:
            raise ToolFailure("web search is not configured")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "query": query,
            "limit": 5,
            "highlights": {"maxCharacters": 700},
            "safe": True,
        }
        try:
            async with httpx.AsyncClient(
                    timeout=self.timeout_s, transport=self.transport) as client:
                response = await client.post(
                    "https://api.firecrawl.dev/v2/search",
                    json=payload, headers=headers)
            if response.status_code != 200:
                raise ToolFailure(
                    f"web search returned HTTP {response.status_code}",
                    timed=True)
            body = response.json()
        except ToolFailure:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise ToolFailure(
                f"web search request failed: {exc}", timed=True) from exc

        if not isinstance(body, dict) or not body.get("success"):
            raise ToolFailure(
                "web search provider returned an unsuccessful response",
                timed=True)
        data = body.get("data") or {}
        if not isinstance(data, dict):
            raise ToolFailure(
                "web search provider returned invalid result data", timed=True)
        raw_results = data.get("web") or []
        if not isinstance(raw_results, list):
            raise ToolFailure(
                "web search provider returned an invalid result list",
                timed=True)
        results = []
        for item in raw_results[:5]:
            if not isinstance(item, dict):
                continue
            highlights = item.get("highlights") or []
            if isinstance(highlights, str):
                highlights = [highlights]
            description = item.get("description") or ""
            excerpt = " ".join(
                str(part).strip() for part in highlights[:3] if str(part).strip())
            if not excerpt:
                excerpt = str(description)
            results.append({
                "title": str(item.get("title") or "")[:240],
                "url": str(item.get("url") or "")[:2048],
                "snippet": excerpt[:1200],
            })
        return {"query": query, "results": results}


class BookSearch:
    """Retrieval tool over ONE ingested book (AVA-37).

    The book is bound at construction (collection + BM25 vocab): the tool
    is book-restricted BY CONSTRUCTION — the LLM only supplies ``query``,
    never the book identity. The tool result IS the retrieved chunks
    (``{book, query, chunks}``); there is no synthesis step — the main
    LLM writes the utterance from them (P-AVA-9 design decision).

    ``searcher`` is injectable for tests (anything with an async
    ``search(query) -> list[dict]``); when absent a ``BookSearcher`` is
    built per call from the RAG_* settings and closed afterwards.
    """

    name = "book_search"
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A concise question about the book.",
                "minLength": 1,
                "maxLength": 500,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, book_title, collection, vocab_path, *,
                 qdrant_url=None, embed_url=None, embed_model=None,
                 top_k=None, searcher=None):
        self.book_title = book_title
        self.collection = collection
        self.vocab_path = vocab_path
        self._qdrant_url = qdrant_url
        self._embed_url = embed_url
        self._embed_model = embed_model
        self._top_k = top_k
        self._searcher = searcher
        # Instance attribute (not class): the description names the bound
        # book, so the decision model's routing catalog can pick it.
        self.description = (
            f"Answer questions about the book '{book_title}' — including "
            f"its author, title, contents, teachings, stories, or concepts "
            f"— from excerpts retrieved from the ingested book. Use for "
            f"any question about this book, including its author and "
            f"metadata. The answer must come only from the retrieved "
            f"excerpts; never invent book content."
        )

    def _build_searcher(self):
        # Lazy import: keeps tools.py free of heavy rag imports for the
        # non-RAG code path.
        from ..config import settings
        from ..rag.search import BookSearcher
        return BookSearcher(
            self.collection, self.vocab_path,
            qdrant_url=self._qdrant_url or settings.rag_qdrant_url,
            embed_url=self._embed_url or settings.rag_embed_url,
            embed_model=self._embed_model or settings.rag_embed_model,
            top_k=self._top_k or settings.rag_top_k,
        )

    async def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = str(arguments.get("query", "")).strip()
        if not query:
            raise ToolFailure("Please ask a question about the book.")
        query = _augment_book_query(query, self.book_title)
        searcher = self._searcher
        own_searcher = searcher is None
        if own_searcher:
            searcher = self._build_searcher()
        try:
            chunks = await searcher.search(query)
        except Exception as exc:
            # Collection missing/empty, Qdrant or embedder unreachable —
            # all become user-safe ToolFailures (the loop degrades to a
            # spoken "couldn't look that up"), never a crashed turn.
            log.warning("book_search failed (%s): %s", self.collection, exc)
            raise ToolFailure(
                f"I couldn't search '{self.book_title}' just now.") from exc
        finally:
            if own_searcher:
                await searcher.close()
        if not chunks:
            raise ToolFailure(
                f"I couldn't find anything about that in "
                f"'{self.book_title}'.")
        return {
            "book": self.book_title,
            "query": query,
            "chunks": chunks,
        }


class ToolRegistry:
    """Bounded set of explicitly registered tools; no dynamic dispatch."""

    def __init__(self, tools: list[Tool]):
        self._tools = {tool.name: tool for tool in tools}

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]

    @property
    def descriptions(self) -> dict[str, str]:
        """name -> description for every registered tool: the routing
        catalog consumed by intent classifiers (AVA-32). Derived live so
        a newly registered tool is offered to the decision model without
        classifier code changes."""
        return {tool.name: tool.description for tool in self._tools.values()}

    async def execute(self, name: str, raw_arguments: str) -> ToolExecution:
        tool = self._tools.get(name)
        if tool is None:
            return ToolExecution({"error": f"Unknown tool: {name}"}, None, True)
        try:
            arguments = json.loads(raw_arguments)
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be a JSON object")
        except (ValueError, TypeError) as exc:
            return ToolExecution(
                {"error": f"Invalid tool arguments: {exc}"}, None, True)

        start = time.perf_counter()
        try:
            result = await tool.execute(arguments)
            duration_ms = (time.perf_counter() - start) * 1000
            if name == "web_search" and not result.get("results"):
                return ToolExecution(
                    {"query": result.get("query", ""),
                     "results": [],
                     "error": "web search returned no results"},
                    duration_ms, True)
            return ToolExecution(result, duration_ms)
        except ToolFailure as exc:
            return ToolExecution(
                {"error": str(exc)},
                (time.perf_counter() - start) * 1000 if exc.timed else None,
                True)
        except Exception:
            return ToolExecution(
                {"error": "tool execution failed"},
                (time.perf_counter() - start) * 1000, True)
