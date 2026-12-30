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


class BookTurnWiringTests(unittest.IsolatedAsyncioTestCase):
    """AVA-44: a selected book FORCES book_search (decision model bypassed)
    and uses the book-aware prompt stack; web turns keep the unchanged
    classifier + web_search prompt path."""

    async def _run_chat(self, book_entry):
        session = WsSession.__new__(WsSession)
        session.llm = object()  # non-None; the utterance loop is mocked
        session._history = []
        session._last_search = None
        session.ws = mock.MagicMock()
        captured = {"build_classifier_called": False}

        def fake_build_classifier(choice, tools, **kwargs):
            captured["build_classifier_called"] = True
            captured["classifier_kwargs"] = kwargs
            captured["tools"] = tools
            return mock.MagicMock()

        def fake_build_system_messages(persona, **kwargs):
            captured["prompt_kwargs"] = kwargs
            return []

        with mock.patch.object(
                WsSession, "_resolve_book", return_value=book_entry), \
             mock.patch("app.orchestrator.build_intent_classifier",
                        side_effect=fake_build_classifier), \
             mock.patch("app.orchestrator.build_system_messages",
                        side_effect=fake_build_system_messages), \
             mock.patch.object(WsSession, "_run_utterance",
                               new=mock.AsyncMock()), \
             mock.patch("app.orchestrator.settings") as settings:
            settings.llm_system_prompt = "Character persona."
            settings.llm_history_messages = 10
            settings.intent_classifier = "decision_model"
            settings.decision_model_url = "http://decision-model:8000"
            settings.decision_model_timeout_s = 2.0
            settings.firecrawl_api_key = "fc-test"
            settings.firecrawl_timeout_s = 12.0
            settings.rag_data_dir = "/data"
            await session._chat(
                "utt-1", "Who wrote", None,
                book=book_entry and book_entry.get("slug"))
        return captured, session

    async def test_book_turn_forces_book_search_and_uses_book_prompts(self):
        from app.agent.classifier import ForcedToolClassifier

        captured, session = await self._run_chat({
            "slug": "the-buddha-for-modern-minds",
            "title": "The Buddha for Modern Minds",
        })
        # Decision model is NOT consulted: the classifier is the forced one.
        self.assertFalse(captured["build_classifier_called"])
        classifier = session.agent.classifier
        self.assertIsInstance(classifier, ForcedToolClassifier)
        self.assertEqual(classifier.tool_name, "book_search")
        self.assertEqual(classifier.source, "book_selected")
        result = await classifier.classify(
            "Who wrote", [{"role": "user", "content": "Who wrote"}])
        self.assertTrue(result.needs_search)
        self.assertEqual(result.suggested_tool, "book_search")
        self.assertEqual(
            result.prompt_hint,
            "Use the 'book_search' to answer the following question.")
        self.assertEqual(
            list(session.agent.tools.descriptions), ["book_search"])

        prompt_kwargs = captured["prompt_kwargs"]
        self.assertEqual(prompt_kwargs["book_title"],
                         "The Buddha for Modern Minds")
        self.assertIs(prompt_kwargs["search_available"], False)

    async def test_web_turn_keeps_classifier_and_web_prompts(self):
        captured, session = await self._run_chat(None)
        self.assertTrue(captured["build_classifier_called"])
        self.assertEqual(
            list(captured["tools"].descriptions), ["web_search"])
        prompt_kwargs = captured["prompt_kwargs"]
        self.assertIsNone(prompt_kwargs["book_title"])
        self.assertIs(prompt_kwargs["search_available"], True)
        self.assertIsNotNone(session.agent)
        self.assertEqual(
            captured["classifier_kwargs"]["decision_model_url"],
            "http://decision-model:8000")


if __name__ == "__main__":
    unittest.main()