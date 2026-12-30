"""Unit tests for the d1 DecisionModelClassifier (AVA-32).

Everything HTTP is mocked (httpx.MockTransport): request shape
(registry-driven catalog, state, two typed questions), result mapping
(tool choice -> prompt hint, follow-up gate -> meta conversation), and
every failure mode routing to no tool for that turn (AVA-39: the regex
classifier is no longer a silent safety net).
"""

import json
import unittest

import httpx

from app.agent.classifier import (
    DecisionModelClassifier,
    INTENT_EXEMPT,
    INTENT_META,
    INTENT_SMALL_TALK,
    NoToolClassifier,
    RegexClassifier,
    build_intent_classifier,
)
from app.agent.tools import ToolRegistry


class FakeTool:
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.parameters = {"type": "object", "properties": {}}

    async def execute(self, arguments: dict):  # never executed here
        return {}


def systemone_response(*, follow_up=0.05, new_info=0.3, choice="none",
                       confidence=0.9, probabilities=None, answers=None):
    tool_answer = {"type": "choice", "choice": choice}
    if probabilities is not None:
        tool_answer["probabilities"] = probabilities
    else:
        tool_answer["confidence"] = confidence
    body = {"model": "d1-test", "answers": answers or {
        "follow_up": {"type": "noul", "noul": follow_up},
        "new_info": {"type": "noul", "noul": new_info},
        "tool": tool_answer,
    }}
    return httpx.Response(200, json=body)


class DecisionClassifierTests(unittest.IsolatedAsyncioTestCase):
    def _classifier(self, tools, handler):
        return DecisionModelClassifier(
            "http://d1.test", ToolRegistry(tools),
            timeout_s=2.0, transport=httpx.MockTransport(handler))

    async def test_tool_choice_maps_to_result_with_prompt_hint(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return systemone_response(
                follow_up=0.02, choice="weather_tool", confidence=0.99,
                probabilities={"weather_tool": 0.99, "none": 0.01})

        classifier = self._classifier([
            FakeTool("web_search", "Search the live web."),
            FakeTool("weather_tool", "Look up the weather."),
        ], handler)

        result = await classifier.classify(
            "What's the weather in Paris right now?",
            [{"role": "user", "content": "What's the weather in Paris right now?"}])

        self.assertEqual(result.intent, "weather_tool")
        self.assertTrue(result.needs_search)
        self.assertEqual(result.suggested_tool, "weather_tool")
        self.assertEqual(
            result.prompt_hint,
            "Use the 'weather_tool' to answer the following question.")
        self.assertEqual(result.confidence, 0.99)
        self.assertEqual(result.source, "decision_model")
        self.assertIsNone(result.search_query)
        self.assertFalse(result.is_follow_up)

        # ---- request shape: one systemone call, two typed questions ----
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["state"], (
            "Conversation with a voice assistant (route the FINAL user "
            "message):\nUser: What's the weather in Paris right now?"))
        questions = requests[0]["questions"]
        self.assertEqual(questions["follow_up"]["type"], "noul")
        self.assertEqual(questions["new_info"]["type"], "noul")
        self.assertEqual(questions["tool"]["type"], "choice")
        criteria = questions["tool"]["criteria"]
        # Registry-driven catalog: both registered tools + the no-tool
        # option, descriptions taken from the registry.
        self.assertEqual(
            criteria,
            {
                "web_search": "Search the live web.",
                "weather_tool": "Look up the weather.",
                "none": DecisionModelClassifier._NO_TOOL_DESCRIPTION,
            })
        self.assertTrue(questions["tool"]["instructions"])

    async def test_catalog_follows_the_registry_without_code_changes(self):
        seen_criteria = []

        def handler(request):
            seen_criteria.append(
                json.loads(request.content)["questions"]["tool"]["criteria"])
            return systemone_response(choice="none")

        web_only = self._classifier(
            [FakeTool("web_search", "Search the live web.")], handler)
        await web_only.classify("Hi", [{"role": "user", "content": "Hi"}])

        both = self._classifier([
            FakeTool("web_search", "Search the live web."),
            FakeTool("stock_tool", "Look up stock prices."),
        ], handler)
        await both.classify("Hi", [{"role": "user", "content": "Hi"}])

        self.assertEqual(set(seen_criteria[0]), {"web_search", "none"})
        self.assertEqual(
            set(seen_criteria[1]), {"web_search", "stock_tool", "none"})

    async def test_no_tool_choice_maps_to_exempt_direct_answer(self):
        classifier = self._classifier(
            [FakeTool("web_search", "Search the live web.")],
            lambda request: systemone_response(
                choice="none", confidence=0.8,
                probabilities={"none": 0.8, "web_search": 0.2}))

        result = await classifier.classify(
            "Hi there", [{"role": "user", "content": "Hi there"}])

        self.assertEqual(result.intent, INTENT_EXEMPT)
        self.assertFalse(result.needs_search)
        self.assertIsNone(result.suggested_tool)
        self.assertIsNone(result.prompt_hint)
        self.assertIsNone(result.search_query)
        self.assertEqual(result.confidence, 0.8)
        self.assertEqual(result.source, "decision_model")

    async def test_follow_up_gate_routes_to_meta_conversation(self):
        # "Summarize what you find."-style message: the tool choice says
        # web_search but the follow-up gate (high probability) wins —
        # the turn is answered from the conversation.
        classifier = self._classifier(
            [FakeTool("web_search", "Search the live web.")],
            lambda request: systemone_response(
                follow_up=0.93, choice="web_search", confidence=0.9))

        result = await classifier.classify(
            "Summarize that",
            [{"role": "user", "content": "What is the capital of France?"},
             {"role": "assistant", "content": "Paris is the capital."},
             {"role": "user", "content": "Summarize that"}])

        self.assertEqual(result.intent, INTENT_META)
        self.assertFalse(result.needs_search)
        self.assertIsNone(result.suggested_tool)
        self.assertIsNone(result.prompt_hint)
        self.assertTrue(result.is_follow_up)
        self.assertEqual(result.confidence, 0.93)
        self.assertEqual(result.source, "decision_model")

    async def test_new_data_follow_up_overrides_the_gate(self):
        # The live AVA-32 bug: "how has that share price performed over
        # the last two months?" after a price answer reads as a follow-up
        # (fu 0.87) BUT asks for new data (ni 0.92) — the tool must run;
        # the follow-up gate alone let the chat model invent a trajectory.
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return systemone_response(
                follow_up=0.87, new_info=0.92, choice="web_search",
                confidence=0.95,
                probabilities={"web_search": 0.95, "none": 0.05})

        classifier = self._classifier(
            [FakeTool("web_search", "Search the live web.")], handler)

        result = await classifier.classify(
            "What has been the trajectory of that share price over the "
            "last two months",
            [{"role": "user", "content": "What's the latest Nvidia share price"},
             {"role": "assistant",
              "content": "The latest Nvidia (NVDA) share price is "
                          "approximately $123.12 per share."},
             {"role": "user",
              "content": "What has been the trajectory of that share "
                          "price over the last two months"}])

        self.assertEqual(result.suggested_tool, "web_search")
        self.assertTrue(result.needs_search)
        self.assertEqual(
            result.prompt_hint,
            "Use the 'web_search' to answer the following question.")
        self.assertTrue(result.is_follow_up)
        self.assertEqual(result.source, "decision_model")
        # The state carried the conversation so both gates could judge.
        self.assertIn("Nvidia", requests[0]["state"])

    async def test_missing_new_info_answer_degrades_to_gate_only(self):
        # A server that omits the new_info answer (older payload) must
        # not fail the call: "no new information asked" is the safe
        # default, keeping the follow-up gate meaningful on its own.
        classifier = self._classifier(
            [FakeTool("web_search", "Search the live web.")],
            lambda request: systemone_response(
                follow_up=0.93, choice="web_search",
                answers={
                    "follow_up": {"type": "noul", "noul": 0.93},
                    "tool": {"type": "choice", "choice": "web_search",
                             "confidence": 0.9},
                }))

        result = await classifier.classify(
            "Summarize that",
            [{"role": "user", "content": "What is the capital of France?"},
             {"role": "assistant", "content": "Paris is the capital."},
             {"role": "user", "content": "Summarize that"}])

        self.assertEqual(result.intent, INTENT_META)
        self.assertFalse(result.needs_search)

    async def test_state_carries_recent_conversation_turns_only(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return systemone_response(choice="none")

        classifier = self._classifier(
            [FakeTool("web_search", "Search the live web.")], handler)

        await classifier.classify(
            "Why is that?",
            [{"role": "system", "content": "persona"},
             {"role": "user", "content": "What is the capital of France?"},
             {"role": "assistant", "content": "Paris is the capital."},
             {"role": "user", "content": "Why is that?"}])

        state = requests[0]["state"]
        self.assertIn("User: What is the capital of France?", state)
        self.assertIn("Assistant: Paris is the capital.", state)
        self.assertIn("User: Why is that?", state)
        self.assertNotIn("persona", state)  # system prompts excluded
        self.assertNotIn("tool", state)

    async def test_state_context_is_prepended_to_conversation_state(self):
        # AVA-44: book-bound turns pass the selected-book context so short
        # metadata questions resolve to book_search instead of "none".
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return systemone_response(
                follow_up=0.05, new_info=0.5, choice="book_search",
                confidence=0.9)

        context = (
            "The user has selected the book 'The Buddha for Modern Minds' "
            "to discuss. Questions about the book — including its author, "
            "title, contents, teachings, stories, or concepts — are about "
            "the selected book and require a search inside the book.")
        classifier = DecisionModelClassifier(
            "http://d1.test",
            ToolRegistry([FakeTool("book_search", "Search the book.")]),
            timeout_s=2.0, transport=httpx.MockTransport(handler),
            state_context=f"  {context}  ")

        result = await classifier.classify(
            "Who wrote", [{"role": "user", "content": "Who wrote"}])

        self.assertEqual(result.suggested_tool, "book_search")
        self.assertTrue(result.needs_search)
        self.assertEqual(
            result.prompt_hint,
            "Use the 'book_search' to answer the following question.")
        self.assertEqual(
            requests[0]["state"],
            "Conversation with a voice assistant (route the FINAL user "
            f"message):\n{context}\nUser: Who wrote")

    async def test_empty_text_or_empty_catalog_never_calls_the_model(self):
        requests = []

        def handler(request):
            requests.append(request)
            return systemone_response(choice="none")

        empty_text = self._classifier(
            [FakeTool("web_search", "Search the live web.")], handler)
        result = await empty_text.classify("   ", [])
        self.assertFalse(result.needs_search)
        self.assertEqual(result.intent, INTENT_SMALL_TALK)

        empty_catalog = self._classifier([], handler)
        result = await empty_catalog.classify(
            "What is the capital of France?",
            [{"role": "user", "content": "What is the capital of France?"}])
        self.assertFalse(result.needs_search)
        self.assertEqual(result.intent, INTENT_EXEMPT)

        self.assertEqual(requests, [])

    async def test_confidence_falls_back_to_top_probability(self):
        classifier = self._classifier(
            [FakeTool("web_search", "Search the live web.")],
            lambda request: systemone_response(
                choice="web_search",
                probabilities={"web_search": 0.7, "none": 0.3}))

        result = await classifier.classify(
            "Who won the 2022 World Cup?",
            [{"role": "user", "content": "Who won the 2022 World Cup?"}])
        self.assertEqual(result.confidence, 0.7)

    async def test_failures_route_to_no_tool_for_that_turn(self):
        # AVA-39: every decision-model failure mode routes the turn to NO
        # tool — RegexClassifier is NOT invoked (no regex query
        # extraction); the main LLM answers directly from context.
        text = "Search the web for quantum computing"
        messages = [{"role": "user", "content": text}]

        failures = {
            "unreachable": lambda request: (_ for _ in ()).throw(
                httpx.ConnectError("connection refused")),
            "timeout": lambda request: (_ for _ in ()).throw(
                httpx.ReadTimeout("timed out")),
            "http 503": lambda request: httpx.Response(503, text="unavailable"),
            "malformed json": lambda request: httpx.Response(
                200, text="not json"),
            "no answers": lambda request: httpx.Response(200, json={}),
            "no tool choice": lambda request: httpx.Response(200, json={
                "answers": {"follow_up": {"type": "noul", "noul": 0.1},
                            "tool": {"type": "choice"}}}),
            "non numeric follow_up": lambda request: httpx.Response(200, json={
                "answers": {"follow_up": {"type": "noul"},
                            "tool": {"type": "choice", "choice": "none"}}}),
            "unknown tool": lambda request: systemone_response(
                choice="weather_tool"),
        }
        for name, handler in failures.items():
            with self.subTest(failure=name):
                classifier = self._classifier(
                    [FakeTool("web_search", "Search the live web.")], handler)
                with self.assertLogs(
                        "app.agent.classifier", level="WARNING"):
                    result = await classifier.classify(text, messages)
                self.assertEqual(
                    result.source, "decision_model_unavailable", name)
                self.assertFalse(result.needs_search, name)
                self.assertIsNone(result.suggested_tool, name)
                self.assertIsNone(result.search_query, name)
                self.assertIsNone(result.prompt_hint, name)

    async def test_unavailable_turn_recovers_on_the_next_turn(self):
        # AVA-39: the failed turn routes to no tool; the NEXT turn tries
        # the decision model again (and routes normally).
        responses = [
            httpx.Response(503, text="unavailable"),
            systemone_response(choice="web_search", confidence=0.95),
        ]

        def handler(request):
            return responses.pop(0)

        classifier = self._classifier(
            [FakeTool("web_search", "Search the live web.")], handler)
        messages = [{"role": "user", "content": "Search for Mars rover news"}]

        with self.assertLogs("app.agent.classifier", level="WARNING"):
            first = await classifier.classify(
                "Search for Mars rover news", messages)
        self.assertEqual(first.source, "decision_model_unavailable")
        self.assertFalse(first.needs_search)
        self.assertIsNone(first.suggested_tool)

        second = await classifier.classify(
            "Search for Mars rover news", messages)
        self.assertEqual(second.source, "decision_model")
        self.assertEqual(second.suggested_tool, "web_search")
        self.assertEqual(
            second.prompt_hint,
            "Use the 'web_search' to answer the following question.")


class SourceBoundClassifierTests(unittest.IsolatedAsyncioTestCase):
    """AVA-44: source-bound turns (a knowledge source, e.g. a book, is
    selected) route on ONE purpose-built d1 question — does this
    message ask for content from the selected source? — instead of the
    follow-up/new-info gate, which d1-3B cannot separate from new
    questions about the source's content mid-conversation."""

    BOOK = FakeTool("book_search", "Search the selected book.")

    CONTEXT = (
        "The user has selected the book 'The Buddha for Modern Minds' "
        "to discuss. Questions about the book — including its author, "
        "title, contents, teachings, stories, or concepts — are about "
        "the selected book and require a search inside the book."
    )

    def _classifier(self, handler, **kwargs):
        return DecisionModelClassifier(
            "http://d1.test", ToolRegistry([self.BOOK]),
            timeout_s=2.0, transport=httpx.MockTransport(handler),
            state_context=self.CONTEXT, source_bound=True, **kwargs)

    @staticmethod
    def _response(*, material):
        return httpx.Response(200, json={"model": "d1-test", "answers": {
            "material": {"type": "noul", "noul": material},
        }})

    async def test_payload_asks_only_the_material_question(self):
        # The material noul is asked ALONE: sharing the forward pass
        # with the tool choice measurably inflates the score (AVA-44
        # coupling finding), and a source-bound turn has exactly one
        # registered tool — no choice to make.
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return self._response(material=0.95)

        classifier = self._classifier(handler)
        await classifier.classify(
            "What does the book say about attachment?",
            [{"role": "user", "content": "Who wrote"},
             {"role": "assistant", "content": "Lenorë Lambert."},
             {"role": "user", "content":
              "What does the book say about attachment?"}])

        questions = requests[0]["questions"]
        self.assertEqual(list(questions), ["material"])
        self.assertEqual(questions["material"]["type"], "noul")
        self.assertIn("selected book", requests[0]["state"])

    async def test_book_content_question_runs_the_bound_tool(self):
        # The turn's single registered tool runs deterministically —
        # no tool choice is consulted.
        def handler(request):
            return self._response(material=0.95)

        result = await self._classifier(handler).classify(
            "What is the first noble truth?",
            [{"role": "user", "content": "What is the first noble truth?"}])

        self.assertTrue(result.needs_search)
        self.assertEqual(result.suggested_tool, "book_search")
        self.assertEqual(
            result.prompt_hint,
            "Use the 'book_search' to answer the following question.")
        self.assertAlmostEqual(result.confidence, 0.95)

    async def test_conversational_turn_below_threshold_is_no_tool(self):
        # The turn asks nothing from the book (clarification of the
        # previous answer, social chat) — no retrieval.
        def handler(request):
            return self._response(material=0.40)

        result = await self._classifier(handler).classify(
            "Why is that?",
            [{"role": "user", "content": "Who wrote"},
             {"role": "assistant", "content": "Lenorë Lambert."},
             {"role": "user", "content": "Why is that?"}])

        self.assertFalse(result.needs_search)
        self.assertIsNone(result.suggested_tool)
        self.assertEqual(result.intent, INTENT_EXEMPT)
        self.assertAlmostEqual(result.confidence, 0.40)

    async def test_threshold_boundary_runs_the_tool(self):
        def handler(request):
            return self._response(
                material=DecisionModelClassifier.SOURCE_MATERIAL_THRESHOLD)

        result = await self._classifier(handler).classify(
            "What about chapter 3?",
            [{"role": "user", "content": "What about chapter 3?"}])

        self.assertTrue(result.needs_search)
        self.assertEqual(result.suggested_tool, "book_search")

    async def test_failure_routes_to_no_tool_for_that_turn(self):
        # AVA-39 policy holds on source-bound turns too.
        def handler(request):
            return httpx.Response(500)

        result = await self._classifier(handler).classify(
            "Who wrote", [{"role": "user", "content": "Who wrote"}])

        self.assertFalse(result.needs_search)
        self.assertIsNone(result.suggested_tool)


class BuildIntentClassifierTests(unittest.IsolatedAsyncioTestCase):
    """INTENT_CLASSIFIER selection (AVA-32 config; AVA-39 policy:
    RegexClassifier ONLY for the explicit regex selection)."""

    def setUp(self):
        self.tools = ToolRegistry([FakeTool("web_search", "Search the web.")])

    def test_regex_selection(self):
        classifier = build_intent_classifier(
            "regex", self.tools, decision_model_url="http://d1.test")
        self.assertIsInstance(classifier, RegexClassifier)

    def test_decision_model_selection_uses_url_and_timeout(self):
        classifier = build_intent_classifier(
            "  Decision_Model ", self.tools,
            decision_model_url="http://d1.test/", timeout_s=1.5)
        self.assertIsInstance(classifier, DecisionModelClassifier)
        self.assertEqual(classifier.url, "http://d1.test")
        self.assertEqual(classifier.timeout_s, 1.5)
        self.assertIs(classifier.tools, self.tools)
        self.assertEqual(classifier.state_context, "")

    def test_state_context_is_passed_to_decision_model(self):
        classifier = build_intent_classifier(
            "decision_model", self.tools,
            decision_model_url="http://d1.test",
            state_context="The user has selected the book 'Test Book'.")
        self.assertEqual(
            classifier.state_context,
            "The user has selected the book 'Test Book'.")

    def test_source_bound_is_passed_to_decision_model(self):
        classifier = build_intent_classifier(
            "decision_model", self.tools,
            decision_model_url="http://d1.test",
            state_context="The user has selected the book 'Test Book'.",
            source_bound=True)
        self.assertTrue(classifier.source_bound)
        self.assertEqual(
            classifier.state_context,
            "The user has selected the book 'Test Book'.")

    def test_decision_model_without_url_builds_no_tool_classifier(self):
        # AVA-39: empty URL is a build-time classifier failure — the
        # no-tool classifier, NOT RegexClassifier.
        with self.assertLogs("app.agent.classifier", level="WARNING") as captured:
            classifier = build_intent_classifier(
                "decision_model", self.tools, decision_model_url="")
        self.assertIsInstance(classifier, NoToolClassifier)
        self.assertIn("DECISION_MODEL_URL is empty", captured.output[0])

    async def test_no_tool_classifier_never_routes_a_tool(self):
        classifier = build_intent_classifier(
            "decision_model", self.tools, decision_model_url="")
        result = await classifier.classify(
            "What is the capital of France?",
            [{"role": "user", "content": "What is the capital of France?"}])
        self.assertFalse(result.needs_search)
        self.assertIsNone(result.suggested_tool)
        self.assertEqual(result.source, "decision_model_unavailable")

    def test_unknown_selection_builds_no_tool_classifier(self):
        # AVA-39: an unknown INTENT_CLASSIFIER is NOT "regex by default"
        # — same no-tool behavior.
        with self.assertLogs("app.agent.classifier", level="WARNING") as captured:
            classifier = build_intent_classifier(
                "bogus", self.tools,
                decision_model_url="http://d1.test")
        self.assertIsInstance(classifier, NoToolClassifier)
        self.assertIn("unknown INTENT_CLASSIFIER", captured.output[0])


if __name__ == "__main__":
    unittest.main()
