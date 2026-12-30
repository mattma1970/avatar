"""Knowledge-source selection for chat turns (AVA-47).

A chat turn's knowledge source is selected per message:
``chat.knowledge_source`` = ``"web"`` or a book slug from ``GET /books``
(the legacy ``book`` field is a deprecated alias with the same
semantics). The selection conditions the whole turn — the tool
registry, the decision model's routing context and gate, the system
prompt stack, and the trace — and it all hangs off one
``KnowledgeSource`` descriptor instead of scattered book checks in the
orchestrator.

Kinds today: the web (``web_search`` via Firecrawl) and one ingested
book (``book_search`` bound to that book's Qdrant collection + BM25
vocab). The descriptor is the seam future source kinds plug into.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .agent.tools import BookSearch, FirecrawlSearch, ToolRegistry
from .config import settings
from .rag.books import list_books

log = logging.getLogger(__name__)

#: Protocol value for the default (no book) source.
WEB = "web"


@dataclass(frozen=True)
class KnowledgeSource:
    """One selectable knowledge source for a chat turn.

    ``web()`` is the default; ``for_book(entry)`` binds a book from the
    manifest. ``resolve_knowledge_source()`` maps the raw protocol
    value to an instance (unknown slugs warn and fall back to web).
    """

    kind: str                # "web" | "book"
    label: str               # "Web Knowledge" | the book title
    slug: str | None         # book slug; None on web
    book_entry: dict | None  # manifest entry; None on web

    # ---- constructors ---------------------------------------------------

    @classmethod
    def web(cls) -> "KnowledgeSource":
        return cls(kind=WEB, label="Web Knowledge", slug=None,
                   book_entry=None)

    @classmethod
    def for_book(cls, entry: dict) -> "KnowledgeSource":
        slug = str(entry.get("slug") or "")
        title = str(entry.get("title") or slug or "the selected book")
        return cls(kind="book", label=title, slug=slug, book_entry=entry)

    # ---- what the turn conditions on ------------------------------------

    @property
    def is_book(self) -> bool:
        return self.kind == "book"

    @property
    def book_title(self) -> str | None:
        """Title for the book-aware prompt stack; None on web turns."""
        return self.label if self.is_book else None

    @property
    def state_context(self) -> str:
        """Routing context line for the decision model (AVA-44).

        Tells the model which book is selected so the source-material
        question ("does this message ask for content from the selected
        book?") and the tool catalog resolve short metadata questions
        ("Who wrote", "who is the author of this book") to book_search.
        The line deliberately omits the author: the answer must come
        from retrieval, not the state. Empty on web turns.
        """
        if not self.is_book:
            return ""
        return (
            f"The user has selected the book '{self.label}' to discuss. "
            f"Questions about the book — including its author, title, "
            f"contents, teachings, stories, or concepts — are about the "
            f"selected book and require a search inside the book."
        )

    @property
    def source_bound(self) -> bool:
        """True when the turn is bound to one knowledge source whose
        retrieval tool is the turn's only tool — the decision model
        gates on the source-material question instead of the
        follow-up/new-info pair (AVA-44)."""
        return self.is_book

    def tools(self) -> ToolRegistry:
        """Tool registry for one chat turn (AVA-38/47).

        A book selection REPLACES web_search: the registry holds only
        ``book_search`` bound to that book's collection + BM25 vocab —
        the agent cannot reach the web (and the decision model's
        choice list follows the registry). Web: the unchanged
        FirecrawlSearch registry.
        """
        if self.is_book and self.book_entry is not None:
            slug = str(self.book_entry.get("slug", ""))
            return ToolRegistry([BookSearch(
                book_title=str(self.book_entry.get("title") or slug),
                collection=f"book_{slug}",
                vocab_path=str(
                    Path(settings.rag_data_dir) / "books" / slug
                    / "vocab.json"),
            )])
        return ToolRegistry([FirecrawlSearch(
            api_key=settings.firecrawl_api_key,
            timeout_s=settings.firecrawl_timeout_s,
        )])


def resolve_knowledge_source(raw: object) -> KnowledgeSource:
    """Raw protocol value (``knowledge_source`` / legacy ``book``) ->
    source.

    ``None``, non-strings, empty/blank values, and ``"web"`` resolve to
    the web source. A known book slug resolves to that book; an unknown
    slug warns and falls back to web (the turn keeps web_search —
    AVA-38 behavior).
    """
    if not isinstance(raw, str) or not raw.strip():
        return KnowledgeSource.web()
    value = raw.strip()
    if value == WEB:
        return KnowledgeSource.web()
    entry = next((b for b in list_books()
                  if isinstance(b, dict) and b.get("slug") == value),
                 None)
    if entry is None:
        log.warning("ignoring unknown knowledge source %r (not a book "
                    "slug in the manifest); the turn uses web search",
                    value)
        return KnowledgeSource.web()
    return KnowledgeSource.for_book(entry)
