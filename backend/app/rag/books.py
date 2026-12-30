"""Book catalog: the manifest of ingested books (AVA-36).

``data/books/manifest.json`` is written by the ingest CLI on every
successful ingest and read by ``list_books()`` — the catalog the backend
``GET /books`` endpoint (and later the UI book selector, AVA-38)
enumerates. Each entry: ``slug``, ``title``, ``chunk_count``,
``ingested_at`` (UTC ISO), ``embedding_model``.

The manifest is a convenience catalog, not the source of truth for
retrieval — a missing or corrupt manifest degrades to an empty list,
never a backend crash.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"


def manifest_path(data_dir=None) -> Path:
    """Location of the catalog: <RAG_DATA_DIR>/books/manifest.json."""
    return Path(data_dir or settings.rag_data_dir) / "books" / MANIFEST_NAME


def list_books(data_dir=None) -> list:
    """Return the manifest entries, sorted by title.

    Empty list when nothing is ingested, and also when the manifest is
    missing or corrupt — the endpoint must survive that without crashing
    (AVA-36 AC). Entries that aren't well-formed dicts are skipped.
    """
    path = manifest_path(data_dir)
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        return []
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("ignoring unreadable book manifest %s: %s", path, exc)
        return []
    if not isinstance(data, list):
        logger.warning("ignoring book manifest %s: expected a list", path)
        return []
    books = [b for b in data
             if isinstance(b, dict) and b.get("slug") and b.get("title")]
    return sorted(books, key=lambda b: str(b["title"]).lower())


def upsert_book(slug, title, chunk_count, embedding_model,
                data_dir=None) -> dict:
    """Add or replace one book's manifest entry; returns the entry.

    Keyed by slug, so re-ingesting a book updates its entry in place —
    never duplicates it (AVA-36 AC). Written atomically (temp file +
    rename) so a crash mid-write can't corrupt the catalog.
    """
    entry = {
        "slug": slug,
        "title": title,
        "chunk_count": chunk_count,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": embedding_model,
    }
    # Keep existing entries (tolerate a corrupt file: start fresh rather
    # than fail the ingest over the catalog).
    try:
        with open(manifest_path(data_dir)) as f:
            books = json.load(f)
        if not isinstance(books, list):
            books = []
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        books = []
    books = [b for b in books
             if isinstance(b, dict) and b.get("slug") != slug]
    books.append(entry)

    path = manifest_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(books, f, indent=2)
            f.write("\n")
        # mkstemp is 0600 — the host user must be able to read the catalog
        os.chmod(tmp, 0o644)
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return entry