"""Unit tests for the book_search tool + grounding policy (AVA-37).

Mocked Qdrant/Ollama throughout (no live services):
- BookSearch tool: result shape, book-restriction, ToolFailure paths
- Agent loop: grounding-policy line present for book_search turns,
  absent for non-book turns; safe spoken fallback on tool errors
- BookSearcher: hybrid RRF prefetch construction, dense-only fallbacks,
  result mapping
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
from qdrant_client.models import Fusion, FusionQuery

from app.agent.classifier import (
    ForcedToolClassifier,
    IntentClassifier,
    IntentResult,
)
from app.agent.loop import AgentLoop
from app.agent.llm_client import LLMEvent, ToolCall
from app.agent.prompts import BOOK_GROUNDING_PROMPT
from app.agent.tools import BookSearch, ToolFailure, ToolRegistry
from app.rag.bm25 import BM25Index
from app.rag.search import BookSearcher


# ---- test doubles ----------------------------------------------------------

class FixedClassifier(IntentClassifier):
    def __init__(self, result):
        self.result = result

    async def classify(self, text, messages):
        return self.result


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def stream_events(self, messages, tools=None, trace=None,
                            call_id="", tool_choice=None, **kwargs):
        self.calls.append({"messages": list(messages), "tools": tools,
                           "tool_choice": tool_choice})
        events = self.responses.pop(0)
        for event in events:
            yield event


class FakeBookTool:
    """book_search double: returns canned chunks (or raises/fails)."""

    name = "book_search"
    description = "fake book search"
    parameters = BookSearch.parameters

    def __init__(self, chunks=None, error=None):
        self.chunks = chunks if chunks is not None else [
            {"heading_path": "Root > Ch. 1", "chunk_index": 0,
             "text": "Suffering has a cause.", "score": 0.7}]
        self.error = error
        self.calls = []

    async def execute(self, arguments):
        self.calls.append(arguments)
        if self.error:
            raise ToolFailure(self.error)
        return {"book": "Test Book", "query": arguments["query"],
                "chunks": self.chunks}


class FakeQdrant:
    """AsyncQdrantClient double: records query_points kwargs."""

    def __init__(self, points=()):
        self.points = list(points)
        self.calls = []

    async def query_points(self, collection, **kwargs):
        self.calls.append((collection, kwargs))
        return SimpleNamespace(points=self.points)

    async def close(self):
        pass


def fake_point(text="Body text.", heading="Root > Ch. 1", idx=0, score=0.5):
    return SimpleNamespace(
        payload={"text": text, "heading_path": heading, "chunk_index": idx},
        score=score)


def make_searcher(vocab_text=None, points=(), top_k=3):
    """BookSearcher with a fake Qdrant client and mocked embeddings."""
    tmp = tempfile.mkdtemp()
    vocab = Path(tmp) / "vocab.json"
    if vocab_text is not None:
        idx = BM25Index()
        idx.fit(vocab_text)
        idx.save(str(vocab))
    s = BookSearcher("book_test", vocab, qdrant_url="http://qdrant:6333",
                     embed_url="http://ollama:11434",
                     embed_model="nomic-embed-text", top_k=top_k)
    s._client = FakeQdrant(points)
    s._embed = mock.AsyncMock(return_value=[0.1] * 768)
    return s


# ---- BookSearch tool -------------------------------------------------------

class BookSearchToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_result_shape_is_the_context_payload(self):
        chunks = [{"heading_path": "Root", "chunk_index": 2,
                   "text": "Excerpt.", "score": 0.6}]

        class S:
            async def search(self, query):
                return chunks

        tool = BookSearch("My Book", "book_my-book", "/x/vocab.json",
                          searcher=S())
        result = await tool.execute({"query": "  what is the book?  "})
        # Tool result IS the payload: book, query, chunks — no synthesis
        self.assertEqual(result, {"book": "My Book",
                                  "query": "what is the book?",
                                  "chunks": chunks})

    async def test_metadata_question_is_augmented_with_the_book_title(self):
        # AVA-44: forced book turns run book_search with the user's words
        # (or the LLM's short query) — "Who wrote" must still retrieve the
        # title page, so metadata questions name the bound book. Content
        # questions are not diluted by the title.
        seen = []

        class S:
            async def search(self, query):
                seen.append(query)
                return [{"heading_path": "", "chunk_index": 0,
                         "text": "Lenorë Lambert", "score": 1.0}]

        tool = BookSearch("The Buddha for Modern Minds", "book_x", "/x",
                          searcher=S())
        result = await tool.execute({"query": "Who wrote"})
        await tool.execute({"query": "who is the author of this book"})
        await tool.execute({"query": "What is the title of this book?"})
        await tool.execute({"query": "Who wrote The Buddha for Modern Minds"})
        await tool.execute({"query": "What does the book say about attachment?"})

        self.assertEqual(seen, [
            "Who wrote The Buddha for Modern Minds",
            "who is the author of this book The Buddha for Modern Minds",
            "What is the title of this book? The Buddha for Modern Minds",
            "Who wrote The Buddha for Modern Minds",
            "What does the book say about attachment?",
        ])
        self.assertEqual(result["query"], seen[0])

    async def test_parameters_expose_query_only(self):
        tool = BookSearch("B", "book_b", "/x")
        self.assertEqual(tool.name, "book_search")
        self.assertEqual(tool.parameters["properties"],
                         {"query": tool.parameters["properties"]["query"]})
        self.assertEqual(tool.parameters["required"], ["query"])
        self.assertFalse(tool.parameters["additionalProperties"])
        # Description names the bound book (routing catalog needs it)
        self.assertIn("B", tool.description)

    async def test_empty_query_raises_tool_failure(self):
        tool = BookSearch("B", "book_b", "/x", searcher=mock.AsyncMock())
        with self.assertRaises(ToolFailure):
            await tool.execute({"query": "   "})

    async def test_unreachable_backend_raises_tool_failure(self):
        class S:
            async def search(self, query):
                raise httpx.ConnectError("qdrant down")

        tool = BookSearch("B", "book_b", "/x", searcher=S())
        with self.assertRaises(ToolFailure):
            await tool.execute({"query": "q"})

    async def test_empty_results_raise_tool_failure(self):
        class S:
            async def search(self, query):
                return []

        tool = BookSearch("B", "book_b", "/x", searcher=S())
        with self.assertRaises(ToolFailure):
            await tool.execute({"query": "q"})

    async def test_registry_reports_failures_user_safely(self):
        searcher = mock.AsyncMock()
        searcher.search.side_effect = httpx.ConnectError("down")
        tool = BookSearch("B", "book_b", "/x", searcher=searcher)
        registry = ToolRegistry([tool])
        execution = await registry.execute("book_search", '{"query":"q"}')
        self.assertTrue(execution.error)
        self.assertIn("error", execution.result)


# ---- agent loop: grounding policy ------------------------------------------

class GroundingPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_preexecuted_book_search_adds_grounding_line(self):
        tool = FakeBookTool()
        llm = FakeLLM([[LLMEvent(kind="text", text="It says suffering has a cause.")]])
        loop = AgentLoop(llm, ToolRegistry([tool]),
                         classifier=FixedClassifier(IntentResult(
                             intent="book", needs_search=True,
                             search_query="what is the cause of suffering",
                             suggested_tool="book_search")))

        output = [event async for event in loop.stream(
            [{"role": "system", "content": "persona"},
             {"role": "user", "content": "What is the cause of suffering?"}])]

        self.assertEqual(tool.calls,
                         [{"query": "what is the cause of suffering"}])
        # The answer request carries the grounding policy line ...
        messages = llm.calls[0]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("answer ONLY from the retrieved book",
                      messages[0]["content"])
        # ... on top of (not instead of) the persona stack ...
        self.assertIn("persona", messages[1]["content"])
        # ... and the chunks ride as the tool message (no synthesis step)
        self.assertEqual(json.loads(messages[-1]["content"])["chunks"][0]
                         ["text"], "Suffering has a cause.")
        self.assertEqual(output[-1].text,
                         "It says suffering has a cause.")
        # Activity UI gets the excerpts mapped from chunks
        activity = [e for e in output if e.kind == "tool_activity"]
        self.assertEqual(activity[-1].activity_status, "complete")
        self.assertEqual(activity[-1].results[0]["title"], "Root > Ch. 1")
        # AVA-43: the chunk mapping carries score for the CLI-style
        # "Result i (score X.XXX) | heading" bubble reveal.
        self.assertEqual(activity[-1].results[0]["score"], 0.7)

    async def test_enforced_book_search_activity_carries_query_and_score(self):
        # AVA-43: on the decision-model path (hint -> LLM answers directly
        # -> enforced tool call with derived arguments) book_search must
        # emit the SAME activity the pre-execution path emits: a
        # "searching" indicator with the real query BEFORE execution, then
        # "complete" — previously this path sent query="" and no
        # "searching" event at all, so the chat bubble appeared late with
        # an empty header.
        tool = FakeBookTool()
        llm = FakeLLM([
            [LLMEvent(kind="text", text=(
                "The first noble truth is about suffering."))],
            [LLMEvent(kind="text", text="It says suffering has a cause.")],
        ])
        loop = AgentLoop(llm, ToolRegistry([tool]),
                         classifier=FixedClassifier(IntentResult(
                             intent="book_search", needs_search=True,
                             suggested_tool="book_search",
                             prompt_hint=("Use the 'book_search' to answer "
                                          "the following question."),
                             source="decision_model")))

        output = [event async for event in loop.stream(
            [{"role": "user",
              "content": "What is the cause of suffering?"}])]

        activity = [e for e in output if e.kind == "tool_activity"]
        self.assertEqual(
            [e.activity_status for e in activity], ["searching", "complete"])
        # The real query on BOTH events, matching what the tool executed.
        self.assertTrue(all(e.query for e in activity))
        self.assertEqual(activity[0].query, tool.calls[0]["query"])
        self.assertEqual(activity[1].query, tool.calls[0]["query"])
        # CLI-parity chunk mapping: heading + text + score.
        self.assertEqual(
            activity[1].results[0],
            {"title": "Root > Ch. 1", "url": "",
             "snippet": "Suffering has a cause.", "score": 0.7})
        # The refusal was not spoken; the answer came from the results.
        self.assertEqual(output[-1].text, "It says suffering has a cause.")
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(llm.calls[1]["messages"][-1]["role"], "tool")

    async def test_forced_classifier_runs_book_search_for_metadata_question(self):
        # AVA-44: with a book selected the orchestrator uses
        # ForcedToolClassifier — book_search runs on every turn, even when
        # the chat LLM refuses the forced handoff (the live "Who wrote" bug:
        # decision model said no tool, no activity, "I can't verify the
        # author"). The refusal is never spoken; chunks + activity + grounded
        # answer come from the tool.
        tool = FakeBookTool(chunks=[{
            "heading_path": "About the Author",
            "chunk_index": 1,
            "text": "Lenorë Lambert is a secular dharma teacher.",
            "score": 0.83,
        }])
        llm = FakeLLM([
            [LLMEvent(kind="text", text="I can't verify the author.")],
            [LLMEvent(
                kind="text",
                text="The author is Lenorë Lambert (About the Author).")],
        ])
        loop = AgentLoop(
            llm, ToolRegistry([tool]),
            classifier=ForcedToolClassifier(
                "book_search", source="book_selected"))

        output = [event async for event in loop.stream([
            {"role": "system",
             "content": "A book is selected for this chat."},
            {"role": "user", "content": "Who wrote"},
        ])]

        self.assertEqual(tool.calls, [{"query": "Who wrote"}])
        activity = [e for e in output if e.kind == "tool_activity"]
        self.assertEqual(
            [e.activity_status for e in activity], ["searching", "complete"])
        self.assertEqual(activity[-1].tool_name, "book_search")
        self.assertEqual(activity[-1].results[0]["title"], "About the Author")
        self.assertEqual(output[-1].text,
                         "The author is Lenorë Lambert (About the Author).")
        self.assertEqual(
            llm.calls[0]["tool_choice"],
            {"type": "function", "function": {"name": "book_search"}})
        self.assertNotIn("I can't verify the author.",
                         [e.text for e in output if e.kind == "speech"])

    async def test_non_book_turn_has_no_grounding_line(self):
        class FakeTool:
            name = "web_search"
            description = "Search web"
            parameters = {"type": "object",
                          "properties": {"query": {"type": "string"}},
                          "required": ["query"]}

            async def execute(self, arguments):
                return {"query": "q",
                        "results": [{"title": "T", "url": "u",
                                     "snippet": "s"}]}

        llm = FakeLLM([[LLMEvent(kind="text", text="The sky is blue.")]])
        loop = AgentLoop(llm, ToolRegistry([FakeTool()]),
                         classifier=FixedClassifier(IntentResult(
                             intent="factual", needs_search=True,
                             search_query="why is the sky blue",
                             suggested_tool="web_search")))

        output = [event async for event in loop.stream(
            [{"role": "system", "content": "persona"},
             {"role": "user", "content": "Why is the sky blue?"}])]

        contents = [m.get("content") for m in llm.calls[0]["messages"]
                    if m.get("role") == "system"]
        self.assertFalse(any("Grounding policy" in (c or "")
                             for c in contents))

    async def test_book_search_error_speaks_safe_fallback(self):
        tool = FakeBookTool(error="search backend down")
        llm = FakeLLM([])
        loop = AgentLoop(llm, ToolRegistry([tool]),
                         classifier=FixedClassifier(IntentResult(
                             intent="book", needs_search=True,
                             search_query="what is mindfulness",
                             suggested_tool="book_search")))

        output = [event async for event in loop.stream(
            [{"role": "user", "content": "What is mindfulness?"}])]

        self.assertEqual(llm.calls, [])  # no answer request without results
        self.assertEqual(output[-1].text,
                         "I couldn't look that up in the book just now.")

    async def test_function_calling_path_adds_grounding_line(self):
        tool = FakeBookTool()
        call = ToolCall("call-b1", "book_search",
                        '{"query":"what is the first noble truth"}')
        llm = FakeLLM([
            [LLMEvent(kind="tool_calls", tool_calls=(call,))],
            [LLMEvent(kind="text", text="It is dukkha, per Chapter 1.")],
        ])
        loop = AgentLoop(llm, ToolRegistry([tool]),
                         classifier=FixedClassifier(IntentResult(
                             intent="opinion", needs_search=False)))

        output = [event async for event in loop.stream(
            [{"role": "system", "content": "persona"},
             {"role": "user", "content": "What is the first noble truth?"}])]

        self.assertEqual(tool.calls,
                         [{"query": "what is the first noble truth"}])
        # Second (answer) request carries the grounding line; the first
        # (tool-selection) request does not.
        self.assertNotIn(BOOK_GROUNDING_PROMPT,
                         [m.get("content") for m in llm.calls[0]["messages"]
                          if m.get("role") == "system"])
        answer_messages = llm.calls[1]["messages"]
        self.assertIn("Grounding policy", answer_messages[0]["content"])
        self.assertEqual(output[-1].text, "It is dukkha, per Chapter 1.")


# ---- BookSearcher: hybrid retrieval construction ---------------------------

class BookSearcherTests(unittest.IsolatedAsyncioTestCase):
    async def test_hybrid_rrf_prefetch_construction(self):
        s = make_searcher(vocab_text=["the truth of suffering",
                                      "cessation of suffering"],
                          points=[fake_point()])
        hits = await s.search("what is suffering")
        collection, kwargs = s._client.calls[0]
        self.assertEqual(collection, "book_test")
        # Server-side RRF over both retriever legs
        self.assertIsInstance(kwargs["query"], FusionQuery)
        self.assertEqual(kwargs["query"].fusion, Fusion.RRF)
        self.assertTrue(kwargs["with_prefetch_scores"])
        self.assertEqual(kwargs["limit"], 3)
        usages = {p.using for p in kwargs["prefetch"]}
        self.assertEqual(usages, {"dense", "bm25"})
        # Result mapping: exactly the tool-payload chunk shape
        self.assertEqual(hits, [{"heading_path": "Root > Ch. 1",
                                 "chunk_index": 0,
                                 "text": "Body text.", "score": 0.5}])

    async def test_dense_only_when_no_vocab(self):
        s = make_searcher(vocab_text=None, points=[fake_point()])
        await s.search("anything")
        self.assertEqual(len(s._client.calls), 1)
        kwargs = s._client.calls[0][1]
        self.assertNotIn("prefetch", kwargs)
        self.assertEqual(kwargs["using"], "dense")

    async def test_dense_only_when_query_terms_out_of_vocab(self):
        s = make_searcher(vocab_text=["the truth of suffering"],
                          points=[fake_point()])
        await s.search("zzunknownterm")
        kwargs = s._client.calls[0][1]
        self.assertNotIn("prefetch", kwargs)  # sparse leg skipped

    async def test_bm25_leg_uses_indicator_query_vector(self):
        s = make_searcher(vocab_text=["the truth of suffering"],
                          points=[fake_point()])
        await s.search("suffering")
        kwargs = s._client.calls[0][1]
        sparse = [p for p in kwargs["prefetch"] if p.using == "bm25"][0]
        self.assertEqual(sparse.query.values, [1.0] * len(sparse.query.indices))


if __name__ == "__main__":
    unittest.main()