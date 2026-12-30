"""AVA-38: per-turn tool routing — a selected book REPLACES web_search."""

import unittest
from unittest import mock

WsSession = None


def setUpModule():
    global WsSession
    try:
        from app.orchestrator import WsSession as _WsSession
    except ImportError:  # host env lacks fastapi; the image suite runs these
        raise unittest.SkipTest("app.orchestrator needs fastapi")
    WsSession = _WsSession


class ResolveBookTests(unittest.TestCase):
    def test_none_and_empty_slug_resolve_to_none(self):
        self.assertIsNone(WsSession._resolve_book(None))
        self.assertIsNone(WsSession._resolve_book(""))

    def test_known_slug_resolves_to_manifest_entry(self):
        entry = {"slug": "the-buddha-for-modern-minds",
                 "title": "The Buddha for Modern Minds"}
        with mock.patch("app.orchestrator.list_books",
                        return_value=[entry]):
            self.assertEqual(
                WsSession._resolve_book("the-buddha-for-modern-minds"),
                entry)

    def test_unknown_slug_resolves_to_none(self):
        with mock.patch("app.orchestrator.list_books", return_value=[]):
            self.assertIsNone(WsSession._resolve_book("no-such-book"))


class TurnToolsTests(unittest.TestCase):
    """_turn_tools builds the registry for one chat turn. It touches no
    session state, so it is exercised unbound (self=None)."""

    def test_no_selection_keeps_web_search_registry(self):
        with mock.patch("app.orchestrator.settings") as settings:
            settings.firecrawl_api_key = "fc-test"
            settings.firecrawl_timeout_s = 12.0
            tools = WsSession._turn_tools(None, None)
        self.assertEqual(list(tools.descriptions), ["web_search"])

    def test_book_selection_replaces_web_search(self):
        entry = {"slug": "the-buddha-for-modern-minds",
                 "title": "The Buddha for Modern Minds"}
        with mock.patch("app.orchestrator.settings") as settings:
            settings.rag_data_dir = "/data"
            tools = WsSession._turn_tools(None, entry)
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
        entry = {"slug": "untitled-book"}
        with mock.patch("app.orchestrator.settings") as settings:
            settings.rag_data_dir = "/data"
            tools = WsSession._turn_tools(None, entry)
        self.assertEqual(tools._tools["book_search"].book_title,
                         "untitled-book")


if __name__ == "__main__":
    unittest.main()