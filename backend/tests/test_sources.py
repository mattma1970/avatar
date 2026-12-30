"""AVA-47: the KnowledgeSource descriptor + protocol resolution.

The descriptor conditions a chat turn on its selected knowledge source
(tool registry, decision-model state context, source-bound gate, prompt
stack inputs); ``resolve_knowledge_source`` maps the raw protocol value
(``chat.knowledge_source`` / legacy ``book``) to an instance.
"""

import unittest
from unittest import mock

try:
    from app.sources import (KnowledgeSource, WEB,
                             resolve_knowledge_source)
except ImportError:  # host env lacks a transitive dep; the image runs these
    raise unittest.SkipTest("app.sources needs the backend deps")

ENTRY = {"slug": "the-buddha-for-modern-minds",
         "title": "The Buddha for Modern Minds"}


class WebSourceTests(unittest.TestCase):
    def test_web_source_defaults(self):
        source = KnowledgeSource.web()
        self.assertEqual(source.kind, WEB)
        self.assertEqual(source.label, "Web Knowledge")
        self.assertIsNone(source.slug)
        self.assertIsNone(source.book_entry)
        self.assertFalse(source.is_book)
        self.assertIsNone(source.book_title)
        self.assertEqual(source.state_context, "")
        self.assertFalse(source.source_bound)

    def test_web_registry_keeps_web_search(self):
        with mock.patch("app.sources.settings") as settings:
            settings.firecrawl_api_key = "fc-test"
            settings.firecrawl_timeout_s = 12.0
            tools = KnowledgeSource.web().tools()
        self.assertEqual(list(tools.descriptions), ["web_search"])


class BookSourceTests(unittest.TestCase):
    def test_book_source_derives_from_the_manifest_entry(self):
        source = KnowledgeSource.for_book(ENTRY)
        self.assertEqual(source.kind, "book")
        self.assertEqual(source.label, "The Buddha for Modern Minds")
        self.assertEqual(source.slug, "the-buddha-for-modern-minds")
        self.assertIs(source.book_entry, ENTRY)
        self.assertTrue(source.is_book)
        self.assertEqual(source.book_title, "The Buddha for Modern Minds")
        self.assertTrue(source.source_bound)

    def test_state_context_names_the_book_not_the_author(self):
        context = KnowledgeSource.for_book(ENTRY).state_context
        self.assertIn("The Buddha for Modern Minds", context)
        self.assertIn("author", context)
        self.assertNotIn("Lambert", context)

    def test_book_registry_replaces_web_search(self):
        with mock.patch("app.sources.settings") as settings:
            settings.rag_data_dir = "/data"
            tools = KnowledgeSource.for_book(ENTRY).tools()
        # web_search is NOT registered for the turn — the agent cannot
        # reach the web, and the decision model's choice list follows.
        self.assertEqual(list(tools.descriptions), ["book_search"])
        book_search = tools._tools["book_search"]
        self.assertEqual(book_search.book_title, "The Buddha for Modern Minds")
        self.assertEqual(book_search.collection,
                         "book_the-buddha-for-modern-minds")
        self.assertEqual(
            book_search.vocab_path,
            "/data/books/the-buddha-for-modern-minds/vocab.json")

    def test_book_title_falls_back_to_slug(self):
        source = KnowledgeSource.for_book({"slug": "untitled-book"})
        self.assertEqual(source.book_title, "untitled-book")


class ResolveKnowledgeSourceTests(unittest.TestCase):
    """The protocol mapping: `knowledge_source` = "web" or a book slug
    (legacy `book` field carries the same values)."""

    def test_absent_blank_and_non_string_values_resolve_to_web(self):
        for raw in (None, "", "   ", 42, {"kind": "book"}, True):
            self.assertEqual(resolve_knowledge_source(raw),
                             KnowledgeSource.web(), repr(raw))

    def test_web_value_resolves_to_web(self):
        self.assertEqual(resolve_knowledge_source("web"),
                         KnowledgeSource.web())
        self.assertEqual(resolve_knowledge_source("  web  "),
                         KnowledgeSource.web())

    def test_known_slug_resolves_to_the_book(self):
        with mock.patch("app.sources.list_books", return_value=[ENTRY]):
            source = resolve_knowledge_source("the-buddha-for-modern-minds")
        self.assertEqual(source, KnowledgeSource.for_book(ENTRY))
        self.assertTrue(source.source_bound)

    def test_unknown_slug_warns_and_falls_back_to_web(self):
        with mock.patch("app.sources.list_books", return_value=[]):
            source = resolve_knowledge_source("no-such-book")
        self.assertEqual(source, KnowledgeSource.web())
