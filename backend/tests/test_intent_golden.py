"""Run the golden prompt set (golden/intent_prompts.json) against a classifier.

Pure intent-classification feedback loop: no LLM, no network, no TTS.
The same suite is intended to evaluate a future DecisionModelClassifier —
swap the classifier under test and the expectations (including the
future-gated `routing` block) stay the same.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from app.agent.classifier import IntentClassifier, RegexClassifier

GOLDEN_PATH = Path(__file__).parent / "golden" / "intent_prompts.json"


def load_golden_cases() -> list[dict]:
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    return data["cases"]


def classify_case(classifier: IntentClassifier, case: dict):
    history = case.get("history", [])
    messages = [dict(message) for message in history]
    messages.append({"role": "user", "content": case["text"]})
    return classifier.classify(case["text"], messages)


class IntentGoldenTests(unittest.TestCase):
    classifier: IntentClassifier = RegexClassifier()
    cases: list[dict] = []

    @classmethod
    def setUpClass(cls):
        cls.cases = load_golden_cases()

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
                if "routing" in case:
                    routing = case["routing"]
                    self.assertIsInstance(routing.get("tool"), str)
                    self.assertIsInstance(
                        routing.get("prompt_hint_contains"), str)

    def test_golden_prompts(self):
        for case in self.cases:
            with self.subTest(case=case["id"]):
                expect = case["expect"]
                result = classify_case(self.classifier, case)
                self.assertEqual(
                    result.needs_search,
                    expect["needs_search"],
                    f"needs_search mismatch for {case['text']!r} -> {result}",
                )
                if "intent" in expect:
                    self.assertEqual(
                        result.intent,
                        expect["intent"],
                        f"intent mismatch for {case['text']!r} -> {result}",
                    )
                if "suggested_tool" in expect:
                    self.assertEqual(
                        result.suggested_tool,
                        expect["suggested_tool"],
                        f"suggested_tool mismatch for {case['text']!r} -> {result}",
                    )
                if expect["needs_search"]:
                    self.assertIsNotNone(result.search_query)
                    if "search_query" in expect:
                        self.assertEqual(
                            result.search_query,
                            expect["search_query"],
                            f"search_query mismatch for {case['text']!r} -> {result}",
                        )
                    for needle in expect.get("search_query_contains", []):
                        self.assertIn(
                            needle.lower(),
                            (result.search_query or "").lower(),
                            f"search_query for {case['text']!r} missing {needle!r}: "
                            f"{result.search_query!r}",
                        )
                else:
                    self.assertIsNone(
                        result.search_query,
                        f"exempt case {case['text']!r} should not produce a query",
                    )

                routing = case.get("routing")
                if routing and getattr(
                        self.classifier, "supports_tool_routing", False):
                    self.assertEqual(
                        result.suggested_tool,
                        routing["tool"],
                        f"routing tool mismatch for {case['text']!r} -> {result}",
                    )
                    hint = (result.prompt_hint or "").lower()
                    self.assertIn(
                        routing["prompt_hint_contains"].lower(),
                        hint,
                        f"routing prompt_hint for {case['text']!r} missing "
                        f"{routing['prompt_hint_contains']!r}: {result.prompt_hint!r}",
                    )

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


if __name__ == "__main__":
    unittest.main()
