"""Small sequential tool loop for the avatar's streamed chat turns.

The loop uses an IntentClassifier to route each message: exempt
categories (small talk, introspection, creative, math, meta-conversation,
opinions) go straight to the model; everything else fires a web search
first, then the model synthesizes the results.

The classifier is abstracted (IntentClassifier interface) so the regex
implementation can be swapped for a decision model (e.g., d1-600M)
without changing this loop.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import AsyncIterator, Literal

from .classifier import (
    IntentClassifier,
    IntentResult,
    RegexClassifier,
)
from .llm_client import LLMClient, ToolCall, sentences_from_deltas
from .tools import ToolExecution, ToolRegistry


@dataclass(frozen=True)
class AgentOutput:
    kind: Literal["speech", "tool_timing", "tool_activity"]
    text: str = ""
    segment: Literal["progress", "answer"] = "answer"
    tool_name: str = ""
    duration_ms: float = 0.0
    call_id: str = ""
    activity_status: Literal["searching", "complete", "error"] = "searching"
    query: str = ""
    results: list[dict[str, str]] = field(default_factory=list)


class AgentLoop:
    """Run text streaming directly, or sequential registered tools then answer.

    The IntentClassifier decides the routing. The loop is agnostic to
    HOW the decision is made — regex patterns, a decision model, or a
    future RAG-aware classifier all implement the same interface.
    """

    def __init__(self, llm: LLMClient, tools: ToolRegistry,
                 classifier: IntentClassifier | None = None,
                 max_tool_calls: int = 4,
                 progress_text: str = "Okay, let me check that and get back to you."):
        self.llm = llm
        self.tools = tools
        self.classifier = classifier or RegexClassifier()
        self.max_tool_calls = max(1, min(4, max_tool_calls))
        self.progress_text = progress_text

    async def stream(self, messages: list[dict]) -> AsyncIterator[AgentOutput]:
        working = [dict(message) for message in messages]
        tool_calls_used = 0
        progress_sent = False

        # ---- classify: search or direct answer? --------------------------
        user_text = next(
            (m.get("content") for m in reversed(working)
             if m.get("role") == "user"),
            "",
        )
        intent = self.classifier.classify(user_text, working)

        if intent.needs_search and intent.search_query:
            # ---- pre-classifier says search: fire immediately ---------
            # (no first model call needed — the search fires before the
            # model even sees the message, saving one LLM round-trip)
            tool_name = intent.suggested_tool or "web_search"
            available = {t["function"]["name"] for t in self.tools.schemas}
            if tool_name not in available:
                tool_name = "web_search"  # fall back to the default

            call = ToolCall(
                id=f"call_{uuid.uuid4().hex}",
                name=tool_name,
                arguments=json.dumps({"query": intent.search_query}),
            )
            tool_calls_used = 1
            working.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    },
                }],
            })
            yield AgentOutput(
                kind="tool_activity",
                tool_name=call.name,
                call_id=call.id,
                query=intent.search_query,
                activity_status="searching")
            task = asyncio.create_task(
                self.tools.execute(call.name, call.arguments))
            try:
                progress_sent = True
                yield AgentOutput(
                    kind="speech", text=self.progress_text, segment="progress")
                execution = await task
            finally:
                if not task.done():
                    task.cancel()
            working.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(execution.result, ensure_ascii=False),
            })
            results = self._search_results(execution)
            yield AgentOutput(
                kind="tool_activity",
                tool_name=call.name,
                call_id=call.id,
                query=intent.search_query,
                activity_status=(
                    "complete" if results and not execution.error else "error"),
                results=results)
            if execution.duration_ms is not None:
                yield AgentOutput(
                    kind="tool_timing",
                    tool_name=call.name,
                    call_id=call.id,
                    duration_ms=execution.duration_ms)

            if execution.error:
                yield AgentOutput(
                    kind="speech",
                    text="I couldn't verify that with web search just now.",
                    segment="answer")
                return

        # ---- model generates the answer (with or without search results) --
        while True:
            response_tools = self.tools.schemas if tool_calls_used < self.max_tool_calls else None
            requested: tuple[ToolCall, ...] = ()

            # LFM2.5 keeps trying to emit tool calls even without tools
            # available. When the tool budget is exhausted, force an answer.
            if response_tools is None and tool_calls_used > 0:
                working.append({
                    "role": "user",
                    "content": "Please answer now based on the search results above. Do not try to search again.",
                })

            # Future: intent-aware prompt hints (from the classifier).
            # The classifier can return a prompt_hint that gets prepended
            # to the system messages for this turn (e.g., "Answer in metric
            # units" for weather intents). Not wired yet — the field exists.
            # if intent.prompt_hint:
            #     working.insert(0, {"role": "system", "content": intent.prompt_hint})

            async def deltas() -> AsyncIterator[str]:
                nonlocal requested
                async for event in self.llm.stream_events(working, response_tools):
                    if event.kind == "text":
                        yield event.text
                    elif event.kind == "tool_calls":
                        requested = event.tool_calls

            async for sentence in sentences_from_deltas(deltas()):
                yield AgentOutput(kind="speech", text=sentence, segment="answer")

            if not requested:
                return

            if response_tools is None:
                yield AgentOutput(
                    kind="speech",
                    text="I couldn't complete that lookup just now.",
                    segment="answer")
                return

            working.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call.arguments,
                        },
                    }
                    for call in requested
                ],
            })

            remaining = self.max_tool_calls - tool_calls_used
            executable = requested[:remaining]
            refused = requested[remaining:]
            tool_calls_used += len(executable)

            executions: list[ToolExecution] = []
            for call in executable:
                query = self._search_query(call.arguments) \
                    if call.name == "web_search" else ""
                if call.name == "web_search":
                    yield AgentOutput(
                        kind="tool_activity",
                        tool_name=call.name,
                        call_id=call.id,
                        query=query,
                        activity_status="searching")

                task = asyncio.create_task(
                    self.tools.execute(call.name, call.arguments))
                try:
                    if not progress_sent and requested:
                        progress_sent = True
                        yield AgentOutput(
                            kind="speech",
                            text=self.progress_text,
                            segment="progress")
                    execution = await task
                finally:
                    if not task.done():
                        task.cancel()
                working.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(execution.result, ensure_ascii=False),
                })
                results = self._search_results(execution)
                yield AgentOutput(
                    kind="tool_activity",
                    tool_name=call.name,
                    call_id=call.id,
                    query=query,
                    activity_status=(
                        "complete" if results and not execution.error
                        else "error"),
                    results=results)
                if execution.duration_ms is not None:
                    yield AgentOutput(
                        kind="tool_timing",
                        tool_name=call.name,
                        call_id=call.id,
                        duration_ms=execution.duration_ms)

    @staticmethod
    def _search_results(execution: ToolExecution) -> list[dict[str, str]]:
        if execution.error or not isinstance(execution.result, dict):
            return []
        return [
            {"title": r.get("title", ""), "url": r.get("url", ""),
             "snippet": r.get("snippet", "")}
            for r in execution.result.get("results", [])
            if isinstance(r, dict)
        ][:5]

    @staticmethod
    def _search_query(arguments: str) -> str:
        try:
            return json.loads(arguments).get("query", "")
        except (ValueError, TypeError):
            return ""
