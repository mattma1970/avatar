"""Run the golden prompt set (golden/intent_prompts.json) against a classifier.

Pure intent-classification feedback loop: no LLM, no network, no TTS.
The same suite evaluates either classifier implementation — the
expectations stay the same, only the scope differs (AVA-32):

* ``RegexClassifier`` (explicitly configured, AVA-39): every expectation
  is enforced — ``needs_search``, ``intent``, ``suggested_tool`` and the
  extracted ``search_query`` (regex-specific artifacts).
* ``DecisionModelClassifier`` (live, opt-in via DECISION_MODEL_GOLDEN_URL):
  ``needs_search`` parity across all cases plus the ``tool_routing``
  expectations (tool + prompt hint). Regex-specific expectations
  (``intent`` labels, ``search_query`` extraction) are skipped: the
  decision model only picks a tool — the chat LLM writes the tool
  arguments.

Run the live decision-model eval against the composed service:

  docker compose up -d decision-model
  docker compose run --rm -e DECISION_MODEL_GOLDEN_URL=http://decision-model:8000 \
      -v "$PWD/backend/app:/app/app:ro" -v "$PWD/backend/tests:/app/tests:ro" \
      backend python -m unittest tests.test_intent_golden -v
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import unittest
from pathlib import Path

from app.agent.classifier import (
    DecisionModelClassifier,
    IntentClassifier,
    RegexClassifier,
)
from app.agent.tools import FirecrawlSearch, ToolRegistry

GOLDEN_PATH = Path(__file__).parent / "golden" / "intent_prompts.json"

DECISION_MODEL_GOLDEN_URL = os.environ.get(
    "DECISION_MODEL_GOLDEN_URL", "").strip()
DECISION_MODEL_GOLDEN_TIMEOUT_S = float(
    os.environ.get("DECISION_MODEL_GOLDEN_TIMEOUT_S", "15"))


def load_golden_cases() -> list[dict]:
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    return data["cases"]


def is_book_turn(case: dict) -> bool:
    """Source-bound golden case (AVA-44): runs against the book-turn
    classifier — a book_search-only catalog with the production
    selected-book state context and the source-material gate."""
    return bool(case.get("book_turn"))


def classify_case(classifier: IntentClassifier, case: dict):
    history = case.get("history", [])
    messages = [dict(message) for message in history]
    messages.append({"role": "user", "content": case["text"]})
    return classifier.classify(case["text"], messages)


def case_failures(result, case: dict, *, tool_routing: bool) -> list[str]:
    """Assertion failures for one golden case (empty list = pass).

    ``tool_routing`` marks a classifier that routes across the whole tool
    catalog (DecisionModelClassifier): regex-only expectations (intent
    labels, search-query extraction) do not apply, and the gated
    ``routing`` block does.
    """
    expect = case["expect"]
    failures: list[str] = []
    if result.needs_search != expect["needs_search"]:
        failures.append(
            f"needs_search: expected {expect['needs_search']}, "
            f"got {result.needs_search}")

    if not tool_routing:
        if "intent" in expect and result.intent != expect["intent"]:
            failures.append(
                f"intent: expected {expect['intent']!r}, "
                f"got {result.intent!r}")
        if "suggested_tool" in expect and \
                result.suggested_tool != expect["suggested_tool"]:
            failures.append(
                f"suggested_tool: expected {expect['suggested_tool']!r}, "
                f"got {result.suggested_tool!r}")
        if expect["needs_search"]:
            if result.search_query is None:
                failures.append("search_query: expected one, got None")
            elif "search_query" in expect and \
                    result.search_query != expect["search_query"]:
                failures.append(
                    f"search_query: expected {expect['search_query']!r}, "
                    f"got {result.search_query!r}")
            else:
                for needle in expect.get("search_query_contains", []):
                    if needle.lower() not in (result.search_query or "").lower():
                        failures.append(
                            f"search_query: missing {needle!r} in "
                            f"{result.search_query!r}")
        elif result.search_query is not None:
            failures.append(
                f"search_query: expected None for an exempt case, "
                f"got {result.search_query!r}")

    routing = case.get("routing")
    if routing and tool_routing:
        if result.suggested_tool != routing["tool"]:
            failures.append(
                f"routing tool: expected {routing['tool']!r}, "
                f"got {result.suggested_tool!r}")
        hint = (result.prompt_hint or "").lower()
        if routing["prompt_hint_contains"].lower() not in hint:
            failures.append(
                f"routing prompt_hint: missing "
                f"{routing['prompt_hint_contains']!r} in "
                f"{result.prompt_hint!r}")
    return failures


class IntentGoldenTests(unittest.TestCase):
    classifier: IntentClassifier = RegexClassifier()
    cases: list[dict] = []

    @classmethod
    def setUpClass(cls):
        cls.cases = load_golden_cases()

    def _assert_case(self, case: dict):
        if is_book_turn(case) and \
                not getattr(self.classifier, "supports_tool_routing", False):
            self.skipTest(
                "book_turn case: needs source-bound routing "
                "(decision model); regex classifier is web-only")
        result = asyncio.run(classify_case(self.classifier, case))
        failures = case_failures(
            result, case,
            tool_routing=getattr(
                self.classifier, "supports_tool_routing", False))
        if failures:
            self.fail(
                "; ".join(failures) +
                f" [{case['id']}] {case['text']!r} -> {result}")

    def test_golden_dataset_is_well_formed(self):
        self.assertGreater(len(self.cases), 0, "golden set is empty")
        ids: set[str] = set()
        for case in self.cases:
            with self.subTest(case=case.get("id", "<missing id>")):
                self.assertIsInstance(case.get("id"), str)
                self.assertNotIn(case["id"], ids, "duplicate golden case id")
                ids.add(case["id"])
                self.assertIn("category", case)
                self.assertIsInstance(case["text"], str)
                expect = case.get("expect")
                self.assertIsInstance(expect, dict)
                self.assertIsInstance(expect.get("needs_search"), bool)
                for key in ("intent", "suggested_tool", "search_query"):
                    if key in expect:
                        self.assertIsInstance(expect[key], str)
                if "search_query_contains" in expect:
                    self.assertIsInstance(expect["search_query_contains"], list)
                    self.assertTrue(
                        all(isinstance(s, str) for s in expect["search_query_contains"]))
                if "history" in case:
                    self.assertIsInstance(case["history"], list)
                if "book_turn" in case:
                    self.assertIsInstance(case["book_turn"], bool)
                if "routing" in case:
                    routing = case["routing"]
                    self.assertIsInstance(routing.get("tool"), str)
                    self.assertIsInstance(
                        routing.get("prompt_hint_contains"), str)

    def test_tool_routing_cases_are_tracked(self):
        routing_cases = [c for c in self.cases if "routing" in c]
        self.assertGreater(
            len(routing_cases), 0,
            "golden set must keep at least one future routing case")
        if not getattr(self.classifier, "supports_tool_routing", False):
            self.skipTest(
                f"{len(routing_cases)} tool-routing cases pending: "
                f"{type(self.classifier).__name__} has "
                f"supports_tool_routing=False (expectations enforced once a "
                f"routing classifier is wired in)")


def _make_golden_case_test(case: dict):
    """One unittest method per labelled prompt, so the runner count matches
    the dataset size and failures name the exact case id."""

    def test(self: IntentGoldenTests):
        self._assert_case(case)

    slug = re.sub(r"[^0-9A-Za-z_]+", "_", case["id"])
    test.__name__ = f"test_golden_{slug}"
    test.__doc__ = f"[{case['category']}] {case['text']}"
    return test


for _case in load_golden_cases():
    _test = _make_golden_case_test(_case)
    setattr(IntentGoldenTests, _test.__name__, _test)


# ---- live decision-model evaluation (AVA-32) ---------------------------------

class _CatalogTool:
    """Declared golden-eval tool: implements the Tool protocol so the
    catalog is built exactly like production (name + description)."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.parameters = {"type": "object", "properties": {}}

    async def execute(self, arguments: dict):  # never executed in the eval
        return {}


def decision_model_classifier() -> DecisionModelClassifier:
    """The declared eval catalog: the production web_search description
    plus the two future tools the tool_routing golden cases expect."""
    return DecisionModelClassifier(
        DECISION_MODEL_GOLDEN_URL,
        ToolRegistry([
            _CatalogTool("web_search", FirecrawlSearch.description),
            _CatalogTool(
                "weather_tool",
                "Look up current weather conditions and forecasts for a "
                "location."),
            _CatalogTool(
                "stock_tool",
                "Look up current stock prices and market data for a "
                "company."),
        ]),
        timeout_s=DECISION_MODEL_GOLDEN_TIMEOUT_S,
    )


GOLDEN_BOOK_TITLE = "The Buddha for Modern Minds"


def golden_book_classifier() -> DecisionModelClassifier:
    """The book-turn classifier exactly as production builds it
    (AVA-44): a book_search-only catalog bound to the golden book
    title, the production selected-book state context, and the
    source-material gate."""
    from app.agent.tools import BookSearch
    from app.sources import KnowledgeSource

    book = BookSearch(GOLDEN_BOOK_TITLE, "book_golden", "/golden")
    return DecisionModelClassifier(
        DECISION_MODEL_GOLDEN_URL,
        ToolRegistry([book]),
        timeout_s=DECISION_MODEL_GOLDEN_TIMEOUT_S,
        state_context=KnowledgeSource.for_book(
            {"slug": "golden-book", "title": GOLDEN_BOOK_TITLE}
        ).state_context,
        source_bound=True)


@unittest.skipUnless(
    DECISION_MODEL_GOLDEN_URL,
    "DECISION_MODEL_GOLDEN_URL not set (live decision-model eval)")
class DecisionModelGoldenTests(unittest.TestCase):
    """The same golden prompts against the live d1 decision model.

    Web cases run on the declared eval catalog; ``book_turn`` cases
    run on the source-bound book classifier (AVA-44). One test method
    with subTests so every case runs even when some fail; tearDownClass
    prints the per-category accuracy report and the miss list that gets
    posted on the AVA-32 issue.
    """

    web_classifier: DecisionModelClassifier
    book_classifier: DecisionModelClassifier
    cases: list[dict] = []
    results: list[tuple[str, str, bool, str]] = []

    @classmethod
    def setUpClass(cls):
        cls.cases = load_golden_cases()
        cls.web_classifier = decision_model_classifier()
        cls.book_classifier = golden_book_classifier()
        cls.results = []

    @classmethod
    def tearDownClass(cls):
        if not cls.results:
            return
        by_category: dict[str, dict] = {}
        for category, case_id, ok, message in cls.results:
            bucket = by_category.setdefault(
                category, {"total": 0, "passed": 0, "misses": []})
            bucket["total"] += 1
            if ok:
                bucket["passed"] += 1
            else:
                bucket["misses"].append(f"{case_id}: {message}")
        total = len(cls.results)
        passed = sum(1 for entry in cls.results if entry[2])
        print(f"\n=== Decision-model golden results "
              f"({DECISION_MODEL_GOLDEN_URL}) ===")
        for category in sorted(by_category):
            bucket = by_category[category]
            print(f"  {category:<18} {bucket['passed']}/{bucket['total']}")
            for miss in bucket["misses"]:
                print(f"    MISS {miss}")
        print(f"  OVERALL {passed}/{total} ({100.0 * passed / total:.1f}%)")

    def test_golden_search_parity_and_tool_routing(self):
        for case in self.cases:
            with self.subTest(case=case["id"]):
                classifier = (self.book_classifier if is_book_turn(case)
                              else self.web_classifier)
                result = asyncio.run(classify_case(classifier, case))
                failures = case_failures(result, case, tool_routing=True)
                DecisionModelGoldenTests.results.append(
                    (case["category"], case["id"], not failures,
                     "; ".join(failures)))
                if failures:
                    self.fail(
                        "; ".join(failures) +
                        f" [{case['id']}] {case['text']!r} -> {result}")


if __name__ == "__main__":
    unittest.main()
