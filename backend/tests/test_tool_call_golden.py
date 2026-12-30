"""Golden tool-call compliance suite (AVA-32).

Contract under test: WHEN a tool is decided for a turn — by the
decision-model router or an explicit user instruction — the tool MUST
execute before the answer, and the answer must come from the tool's
results, never from the chat model's memory. Prompt augmentation alone
proved insufficient live (LFM2-8B answered stock-price questions from
memory and even hallucinated a search it never ran), so the mechanisms
under test are: the "Use the '<tool>' …" prompt prefix, ``tool_choice``
forcing, the anti-refusal system line, loop-level enforcement with
derived arguments, and conversation-aware query rewriting for follow-up
turns (a follow-up like "How has it performed…" must search for the
resolved subject, not the unresolved pronoun).

Two layers:

* Deterministic (always runs, no network): the invariant with a
  REFUSING mock LLM — every expect-tool case must still execute the
  tool (via enforcement) and never speak the refusal; every no-tool
  control must execute nothing.
* Live (``TOOL_CALL_GOLDEN=1``): the real decision model + real chat
  LLM with a stub search tool; reports per prompt whether the LLM
  emitted the call itself, needed enforcement, or failed to run any
  tool. The invariant — every expect-tool case executes the tool — is
  asserted on the live stack.

Run the live layer against the composed stack (decision-model + llm):

  docker compose up -d decision-model llm
  docker compose run --rm -e TOOL_CALL_GOLDEN=1 \
      -v "$PWD/backend/app:/app/app:ro" -v "$PWD/backend/tests:/app/tests:ro" \
      backend python -m unittest tests.test_tool_call_golden -v

Complementary to ``tests.test_intent_golden`` (routing quality) and to
AVA-28's planned 40-prompt set (the chat model's own tool-selection
quality when nothing is forced).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import unittest
from pathlib import Path

from app.agent.classifier import (
    DecisionModelClassifier,
    IntentClassifier,
    IntentResult,
)
from app.agent.llm_client import LLMClient, LLMEvent, ToolCall
from app.agent.loop import AgentLoop
from app.agent.prompts import build_system_messages
from app.agent.tools import FirecrawlSearch, ToolRegistry
from app.config import settings

GOLDEN_PATH = Path(__file__).parent / "golden" / "tool_call_prompts.json"
LIVE = os.environ.get("TOOL_CALL_GOLDEN", "").strip() == "1"

PERSONA = "You are a concise voice assistant."


def load_cases() -> list[dict]:
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    return data["cases"]


class StubSearchTool:
    """The production web_search schema with canned results — the live
    layer measures whether the call happens, not search quality."""

    name = FirecrawlSearch.name
    description = FirecrawlSearch.description
    parameters = FirecrawlSearch.parameters

    def __init__(self):
        self.calls: list[dict] = []

    async def execute(self, arguments: dict) -> dict:
        self.calls.append(arguments)
        return {
            "query": arguments.get("query", ""),
            "results": [
                {"title": "Stubbed live result",
                 "url": "https://example.test/stub",
                 "snippet": "Stubbed live data: the verified answer from "
                            "the retrieved source is 42 units as of "
                            "today."},
            ],
        }


class RoutedClassifier(IntentClassifier):
    """Deterministic router stand-in: decides exactly what the golden
    case expects, isolating the loop's tool-execution invariant from
    routing quality (that is intent_prompts.json's job)."""

    def __init__(self, expect_tool: bool, follow_up: bool = False):
        self.expect_tool = expect_tool
        self.follow_up = follow_up

    async def classify(self, text: str, messages: list[dict]) -> IntentResult:
        if self.expect_tool:
            return IntentResult(
                intent="web_search", needs_search=True,
                suggested_tool="web_search",
                prompt_hint="Use the 'web_search' to answer the "
                            "following question.",
                is_follow_up=self.follow_up,
                source="decision_model")
        return IntentResult(intent="exempt", needs_search=False,
                            source="decision_model")


REWRITTEN_QUERY = "rewritten standalone search query"


class RefusingLLM:
    """Answers the forced tool-call request with text instead of a call —
    the live failure mode ('I can't access real-time data'). Serves the
    follow-up rewrite request with a deterministic standalone query."""

    def __init__(self):
        self.calls: list[dict] = []

    async def stream_events(self, messages, tools=None, trace=None,
                            call_id="", tool_choice=None, **options):
        self.calls.append({"messages": list(messages), "tools": tools,
                           "tool_choice": tool_choice, **options})
        if options.get("purpose") == "followup_rewrite":
            yield LLMEvent(kind="text", text=REWRITTEN_QUERY)
        elif len([c for c in self.calls
                  if c.get("purpose") != "followup_rewrite"]) == 1:
            yield LLMEvent(kind="text", text=(
                "I can't access real-time data for that question."))
        else:
            yield LLMEvent(kind="text", text=(
                "Based on the results, the verified answer is 42 units."))


class PlainLLM:
    """Cooperative model: answers in text, never calls tools."""

    def __init__(self):
        self.calls: list[dict] = []

    async def stream_events(self, messages, tools=None, trace=None,
                            call_id="", tool_choice=None, **options):
        self.calls.append({"messages": list(messages), "tools": tools,
                           "tool_choice": tool_choice, **options})
        yield LLMEvent(kind="text", text="Here is a plain answer.")


def case_messages(case: dict) -> list[dict]:
    messages = build_system_messages(PERSONA, search_available=True)
    messages += [dict(m) for m in case.get("history", [])]
    messages.append({"role": "user", "content": case["text"]})
    return messages


class ToolCallInvariantTests(unittest.IsolatedAsyncioTestCase):
    """Deterministic: the tool MUST execute when the router decided it,
    whatever the chat model does."""

    async def _run(self, case: dict, llm):
        tool = StubSearchTool()
        loop = AgentLoop(
            llm, ToolRegistry([tool]),
            classifier=RoutedClassifier(
                case["expect"]["tool_call"],
                follow_up=bool(case.get("history"))))
        outputs = await asyncio.wait_for(
            _collect(loop, case_messages(case)), timeout=30)
        return tool, outputs, llm

    async def test_routed_tool_calls_execute_even_when_the_llm_refuses(self):
        routed = [c for c in load_cases() if c["expect"]["tool_call"]]
        self.assertGreater(
            len(routed), 0, "golden set must contain expect-tool cases")
        for case in routed:
            with self.subTest(case=case["id"]):
                tool, outputs, llm = await self._run(case, RefusingLLM())
                self.assertEqual(
                    len(tool.calls), 1,
                    f"routed tool did not execute for {case['text']!r}")
                if case.get("history"):
                    # Follow-up tool turns rewrite the query first and the
                    # enforcement path uses the rewritten query.
                    self.assertEqual(
                        tool.calls[0]["query"], REWRITTEN_QUERY)
                    self.assertTrue(any(
                        c.get("purpose") == "followup_rewrite"
                        for c in llm.calls))
                spoken = [o.text for o in outputs
                          if o.kind == "speech" and o.segment == "answer"]
                self.assertFalse(
                    any("can't access" in t for t in spoken),
                    "the refusal was spoken instead of enforcing the tool")
                self.assertTrue(spoken, "no answer was produced")

    async def test_no_tool_controls_execute_nothing(self):
        controls = [c for c in load_cases() if not c["expect"]["tool_call"]]
        self.assertGreater(
            len(controls), 0, "golden set must contain no-tool controls")
        for case in controls:
            with self.subTest(case=case["id"]):
                tool, outputs, llm = await self._run(case, PlainLLM())
                self.assertEqual(tool.calls, [])
                self.assertFalse(any(
                    c.get("purpose") == "followup_rewrite"
                    for c in llm.calls))
                self.assertTrue(
                    any(o.kind == "speech" for o in outputs),
                    "no answer was produced")

    def test_dataset_is_well_formed(self):
        cases = load_cases()
        ids: set[str] = set()
        for case in cases:
            with self.subTest(case=case.get("id", "<missing id>")):
                self.assertIsInstance(case["id"], str)
                self.assertNotIn(case["id"], ids)
                ids.add(case["id"])
                self.assertIn("category", case)
                self.assertIsInstance(case["text"], str)
                expect = case["expect"]
                self.assertIsInstance(expect["tool_call"], bool)
                if expect["tool_call"]:
                    self.assertEqual(expect.get("tool"), "web_search")
                for key in ("query_contains", "query_not_contains"):
                    if key in expect:
                        self.assertIsInstance(expect[key], list)
                        self.assertTrue(all(
                            isinstance(s, str) and s
                            for s in expect[key]))
                if "history" in case:
                    self.assertIsInstance(case["history"], list)
                    self.assertTrue(case["history"])
        self.assertTrue(any(c["expect"]["tool_call"] for c in cases))
        self.assertTrue(any(not c["expect"]["tool_call"] for c in cases))


async def _collect(loop: AgentLoop, messages: list[dict]):
    outputs = []
    async for output in loop.stream(messages):
        outputs.append(output)
    return outputs


class TraceCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.events: list[dict] = []

    def emit(self, record):
        try:
            self.events.append(json.loads(record.getMessage()))
        except ValueError:
            pass


@unittest.skipUnless(
    LIVE and settings.llm_base_url and settings.decision_model_url,
    "TOOL_CALL_GOLDEN=1 with the live decision-model + llm services "
    "required")
class ToolCallComplianceLiveTests(unittest.IsolatedAsyncioTestCase):
    """The same golden prompts through the REAL router and chat model
    (stub search tool). Reports direct-call vs enforced compliance; the
    invariant — every expect-tool case executes the tool — is asserted
    (except router-unavailable turns, which route to no tool by the
    AVA-39 policy and are bucketed ``no_tool_unavailable``)."""

    results: list[tuple[str, str, str]] = []   # (category, id, outcome)

    @classmethod
    def setUpClass(cls):
        cls.results = []

    @classmethod
    def tearDownClass(cls):
        if not cls.results:
            return
        by_category: dict[str, dict] = {}
        for category, case_id, outcome in cls.results:
            bucket = by_category.setdefault(
                category, {"total": 0, "direct": 0, "enforced": 0,
                           "no_tool_unavailable": 0, "violations": []})
            bucket["total"] += 1
            if outcome == "direct":
                bucket["direct"] += 1
            elif outcome == "enforced":
                bucket["enforced"] += 1
            elif outcome == "no_tool_unavailable":
                bucket["no_tool_unavailable"] += 1
            else:
                bucket["violations"].append(f"{case_id}: {outcome}")
        total = len(cls.results)
        direct = sum(b["direct"] for b in by_category.values())
        enforced = sum(b["enforced"] for b in by_category.values())
        unavailable = sum(
            b["no_tool_unavailable"] for b in by_category.values())
        print(f"\n=== Tool-call compliance (live stack) ===")
        for category in sorted(by_category):
            b = by_category[category]
            print(f"  {category:<20} {b['total']:>3}  "
                  f"direct={b['direct']} enforced={b['enforced']} "
                  f"no_tool_unavailable={b['no_tool_unavailable']}")
            for v in b["violations"]:
                print(f"    VIOLATION {v}")
        print(f"  OVERALL {total} cases: direct={direct} "
              f"enforced={enforced} no_tool_unavailable={unavailable} "
              f"violations={total - direct - enforced - unavailable}")

    async def test_instructed_tool_calls_execute_on_the_live_stack(self):
        logger = logging.getLogger("app.agent.trace")
        capture = TraceCapture()
        logger.addHandler(capture)
        try:
            for case in load_cases():
                with self.subTest(case=case["id"]):
                    tool = StubSearchTool()
                    registry = ToolRegistry([tool])
                    classifier = DecisionModelClassifier(
                        settings.decision_model_url, registry,
                        timeout_s=max(settings.decision_model_timeout_s, 5))
                    llm = LLMClient(settings.llm_base_url,
                                    settings.llm_api_key,
                                    settings.llm_model)
                    loop = AgentLoop(llm, registry, classifier=classifier)
                    capture.events.clear()
                    outputs = await asyncio.wait_for(
                        _collect(loop, case_messages(case)), timeout=90)
                    enforced = any(
                        e.get("event") == "tool_enforcement"
                        for e in capture.events)
                    classifier_source = next(
                        (e.get("source") for e in capture.events
                         if e.get("event") == "classifier"), None)
                    expect_tool = case["expect"]["tool_call"]
                    if expect_tool:
                        if classifier_source == "decision_model_unavailable":
                            # AVA-39: the router was down — the turn
                            # routed to NO tool by policy (accepted
                            # trade-off: the model answers directly from
                            # context). Degraded, not a violation.
                            self.assertEqual(tool.calls, [])
                            outcome = "no_tool_unavailable"
                        else:
                            self.assertGreaterEqual(
                                len(tool.calls), 1,
                                f"tool never executed for {case['text']!r}")
                            actual_query = str(
                                tool.calls[0].get("query", "")).lower()
                            for needle in case["expect"].get(
                                    "query_contains", []):
                                self.assertIn(
                                    needle.lower(), actual_query,
                                    f"search query {actual_query!r} missing "
                                    f"{needle!r} for {case['text']!r}")
                            for needle in case["expect"].get(
                                    "query_not_contains", []):
                                self.assertNotIn(
                                    needle.lower(), actual_query,
                                    f"search query {actual_query!r} still "
                                    f"contains {needle!r} for {case['text']!r}")
                            if enforced:
                                outcome = "enforced"
                            else:
                                outcome = "direct"
                    else:
                        self.assertEqual(
                            tool.calls, [],
                            f"unexpected tool execution for "
                            f"{case['text']!r}")
                        if enforced:
                            outcome = (f"VIOLATION enforced tool on a "
                                       f"no-tool case ({case['text']!r})")
                        elif classifier_source == \
                                "decision_model_unavailable":
                            outcome = "no_tool_unavailable"
                        else:
                            outcome = "direct"
                    self.assertTrue(
                        any(o.kind == "speech" for o in outputs),
                        f"no answer was produced for {case['text']!r}")
                    ToolCallComplianceLiveTests.results.append(
                        (case["category"], case["id"], outcome))
        finally:
            logger.removeHandler(capture)


if __name__ == "__main__":
    unittest.main()
