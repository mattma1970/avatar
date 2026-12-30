"""AVA-38/44/47: per-turn tool routing through the KnowledgeSource seam.

A selected book REPLACES web_search; book turns are source-bound (the
decision model gates on the source-material question with selected-book
state context); web turns keep the unchanged classifier state and
web_search prompt path. The protocol mapping itself (knowledge_source /
legacy book alias) is covered by the `_handle` dispatch tests below and
by `test_sources.py`.
"""

import json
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


ENTRY = {"slug": "the-buddha-for-modern-minds",
         "title": "The Buddha for Modern Minds"}


class BookTurnWiringTests(unittest.IsolatedAsyncioTestCase):
    """AVA-44: book turns use the decision model with selected-book state
    context and the book-aware prompt stack; web turns keep the unchanged
    classifier state and web_search prompt path."""

    async def _run_chat(self, source):
        session = WsSession.__new__(WsSession)
        session.llm = object()  # non-None; the utterance loop is mocked
        session._history = []
        session._last_search = None
        session.ws = mock.MagicMock()
        captured = {"classifier": mock.MagicMock()}

        def fake_build_classifier(choice, tools, **kwargs):
            captured["build_classifier_called"] = True
            captured["classifier_kwargs"] = kwargs
            captured["tools"] = tools
            return captured["classifier"]

        def fake_build_system_messages(persona, **kwargs):
            captured["prompt_kwargs"] = kwargs
            return []

        with mock.patch("app.orchestrator.build_intent_classifier",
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
            await session._chat("utt-1", "Who wrote", None, source=source)
        return captured, session

    async def test_book_turn_passes_selected_book_context_and_prompts(self):
        from app.sources import KnowledgeSource

        captured, session = await self._run_chat(
            KnowledgeSource.for_book(ENTRY))
        self.assertTrue(captured["build_classifier_called"])
        state_context = captured["classifier_kwargs"]["state_context"]
        self.assertIn("The Buddha for Modern Minds", state_context)
        self.assertIn("author", state_context)
        self.assertNotIn("Lambert", state_context)
        self.assertEqual(
            captured["classifier_kwargs"]["decision_model_url"],
            "http://decision-model:8000")
        self.assertTrue(captured["classifier_kwargs"]["source_bound"])
        self.assertEqual(
            list(captured["tools"].descriptions), ["book_search"])
        self.assertIs(session.agent.classifier, captured["classifier"])

        prompt_kwargs = captured["prompt_kwargs"]
        self.assertEqual(prompt_kwargs["book_title"],
                         "The Buddha for Modern Minds")
        self.assertIs(prompt_kwargs["search_available"], False)

    async def test_web_turn_keeps_classifier_state_and_web_prompts(self):
        from app.sources import KnowledgeSource

        captured, session = await self._run_chat(KnowledgeSource.web())
        self.assertTrue(captured["build_classifier_called"])
        self.assertEqual(
            captured["classifier_kwargs"]["state_context"], "")
        self.assertFalse(captured["classifier_kwargs"]["source_bound"])
        self.assertEqual(
            list(captured["tools"].descriptions), ["web_search"])
        prompt_kwargs = captured["prompt_kwargs"]
        self.assertIsNone(prompt_kwargs["book_title"])
        self.assertIs(prompt_kwargs["search_available"], True)
        self.assertIs(session.agent.classifier, captured["classifier"])
        self.assertEqual(
            captured["classifier_kwargs"]["decision_model_url"],
            "http://decision-model:8000")

    async def test_default_source_is_web(self):
        # _chat without a source behaves as the web source (speak-style
        # callers and absent protocol fields).
        from app.sources import KnowledgeSource

        captured, _ = await self._run_chat(None)
        self.assertFalse(captured["classifier_kwargs"]["source_bound"])
        self.assertEqual(
            list(captured["tools"].descriptions), ["web_search"])


class ChatDispatchTests(unittest.IsolatedAsyncioTestCase):
    """AVA-47: the chat message dispatch resolves the turn's knowledge
    source from `knowledge_source` (preferred) or the legacy `book`
    alias, and passes it to _chat."""

    def _session(self):
        session = WsSession.__new__(WsSession)
        session.ws = mock.MagicMock()
        session._cancel = __import__("asyncio").Event()
        session._apply_overrides = mock.MagicMock(return_value=None)
        session._speak = mock.AsyncMock()
        session._chat = mock.AsyncMock()
        return session

    async def _dispatch(self, message: dict):
        session = self._session()
        with mock.patch("app.orchestrator.resolve_knowledge_source",
                        side_effect=lambda raw: ("RESOLVED", raw)):
            await session._dispatch(json.dumps(message))
        return session._chat.call_args

    async def test_knowledge_source_field_is_preferred(self):
        kwargs = await self._dispatch({
            "type": "chat", "text": "hi",
            "knowledge_source": "the-buddha-for-modern-minds",
            "book": "another-book"})
        self.assertEqual(kwargs.kwargs["source"], ("RESOLVED",
                                                   "the-buddha-for-modern-minds"))

    async def test_legacy_book_field_still_routes(self):
        kwargs = await self._dispatch({
            "type": "chat", "text": "hi", "book": "the-buddha-for-modern-minds"})
        self.assertEqual(kwargs.kwargs["source"], ("RESOLVED",
                                                   "the-buddha-for-modern-minds"))

    async def test_absent_selection_resolves_from_none(self):
        kwargs = await self._dispatch({"type": "chat", "text": "hi"})
        self.assertEqual(kwargs.kwargs["source"], ("RESOLVED", None))

    async def test_blank_and_non_string_selections_resolve_from_none(self):
        for bad in ("", "   ", 42):
            kwargs = await self._dispatch({
                "type": "chat", "text": "hi", "knowledge_source": bad})
            self.assertEqual(kwargs.kwargs["source"], ("RESOLVED", None),
                             repr(bad))

    async def test_speak_never_resolves_a_source(self):
        session = self._session()
        await session._dispatch(json.dumps({
            "type": "speak", "text": "hi", "knowledge_source": "x"}))
        session._chat.assert_not_awaited()
        session._speak.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
