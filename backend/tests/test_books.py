"""Unit tests for the book catalog manifest (AVA-36).

Pure-logic coverage of app.rag.books: manifest read/write behavior and
the robustness ACs (missing/corrupt manifest -> empty list, re-ingest
updates the entry in place, never duplicates). No Qdrant needed — the
endpoint itself is verified live via curl (AVA-36 verification plan).
"""

import json
import tempfile
import unittest

from app.rag.books import list_books, manifest_path, upsert_book


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data_dir = self.tmp.name

    def _books(self):
        return list_books(self.data_dir)

    def _upsert(self, slug, title, chunks=1):
        return upsert_book(slug, title, chunk_count=chunks,
                           embedding_model="nomic-embed-text",
                           data_dir=self.data_dir)

    def _write_raw(self, text):
        path = manifest_path(self.data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def test_missing_manifest_returns_empty_list(self):
        self.assertEqual(self._books(), [])

    def test_corrupt_manifest_returns_empty_list(self):
        self._write_raw("{not json")
        self.assertEqual(self._books(), [])

    def test_non_list_manifest_returns_empty_list(self):
        self._write_raw('{"books": []}')
        self.assertEqual(self._books(), [])

    def test_malformed_entries_are_skipped(self):
        self._write_raw(json.dumps([
            {"slug": "good", "title": "Good Book", "chunk_count": 3},
            "garbage",
            {"title": "no slug"},
            {"slug": "ok2", "title": "Second"},
        ]))
        books = self._books()
        # sorted by title: "Good Book" < "Second"
        self.assertEqual([b["slug"] for b in books], ["good", "ok2"])

    def test_list_is_sorted_by_title(self):
        self._upsert("b", "Zed Book")
        self._upsert("a", "Alpha Book")
        self.assertEqual([b["title"] for b in self._books()],
                         ["Alpha Book", "Zed Book"])

    def test_upsert_entry_fields(self):
        entry = self._upsert("my-book", "My Book", chunks=42)
        self.assertEqual(entry["slug"], "my-book")
        self.assertEqual(entry["title"], "My Book")
        self.assertEqual(entry["chunk_count"], 42)
        self.assertEqual(entry["embedding_model"], "nomic-embed-text")
        # ingested_at is a UTC ISO timestamp
        self.assertIn("T", entry["ingested_at"])
        self.assertTrue(entry["ingested_at"].endswith("+00:00"))
        # persisted and readable
        on_disk = json.loads(manifest_path(self.data_dir).read_text())
        self.assertEqual(len(on_disk), 1)
        self.assertEqual(self._books()[0]["slug"], "my-book")

    def test_reingest_same_slug_updates_in_place(self):
        self._upsert("my-book", "My Book", chunks=10)
        first = self._books()[0]
        self._upsert("my-book", "My Book (2nd ed.)", chunks=20)
        books = self._books()
        # exactly one entry, updated — not duplicated
        self.assertEqual(len(books), 1)
        self.assertEqual(books[0]["title"], "My Book (2nd ed.)")
        self.assertEqual(books[0]["chunk_count"], 20)
        self.assertGreaterEqual(books[0]["ingested_at"], first["ingested_at"])

    def test_second_book_appends_entry(self):
        self._upsert("a", "Book A")
        self._upsert("b", "Book B", chunks=2)
        self.assertEqual([b["slug"] for b in self._books()], ["a", "b"])

    def test_upsert_survives_corrupt_manifest(self):
        self._write_raw("corrupt!")
        self._upsert("fresh", "Fresh Book", chunks=5)
        self.assertEqual([b["slug"] for b in self._books()], ["fresh"])


if __name__ == "__main__":
    unittest.main()