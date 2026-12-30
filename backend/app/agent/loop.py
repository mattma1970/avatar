"""Small sequential tool loop for the avatar's streamed chat turns.

The IntentClassifier routes each message. The regex implementation
extracts a search query and the loop pre-executes the search before the
model answers; the decision-model implementation (AVA-32) picks one
registered tool and the loop prefixes "Use the '<tool>' to answer the
following question." onto the user's message, letting the LLM invoke the
tool itself via function calling. The classifier is abstracted
(IntentClassifier interface) so either implementation — or a future
RAG-aware one — drives the same loop.
"""

from __future__ import annotations

import asyncio
import json
import logging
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
from .trace import AgentTrace

log = logging.getLogger(__name__)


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

    async def stream(self, messages: list[dict],
                     trace: AgentTrace | None = None) -> AsyncIterator[AgentOutput]:
        trace = trace or AgentTrace(enabled=False)
        outputs: list[dict[str, str]] = []
        error: str | None = None
        try:
            async for output in self._stream(messages, trace, outputs):
                yield output
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            answer = " ".join(
                item["text"] for item in outputs if item["segment"] == "answer")
            trace.emit("agent_complete", answer=answer, outputs=outputs,
                       error=error)

    async def _stream(self, messages: list[dict], trace: AgentTrace,
                      outputs: list[dict[str, str]]) -> AsyncIterator[AgentOutput]:
        working = [dict(message) for message in messages]
        tool_calls_used = 0
        progress_sent = False
        llm_calls = 0

        def speech(text: str, segment: str = "answer") -> AgentOutput:
            outputs.append({"segment": segment, "text": text})
            trace.emit("agent_output", text=text, segment=segment)
            return AgentOutput(kind="speech", text=text, segment=segment)

        def trace_tool_call(call: ToolCall) -> None:
            try:
                parsed = json.loads(call.arguments)
            except (TypeError, ValueError):
                parsed = call.arguments
            trace.emit("tool_call", call_id=call.id, tool=call.name,
                       arguments=parsed, raw_arguments=call.arguments)

        def trace_tool_result(call: ToolCall, execution: ToolExecution) -> None:
            trace.emit("tool_result", call_id=call.id, tool=call.name,
                       outcome="error" if execution.error else "ok",
                       result=execution.result, error=execution.error,
                       duration_ms=execution.duration_ms)

        # ---- classify: which tool, if any? --------------------------------
        user_text = next(
            (m.get("content") for m in reversed(working)
             if m.get("role") == "user"),
            "",
        )
        intent = await self.classifier.classify(user_text, working)
        trace.emit("classifier",
                   intent=intent.intent,
                   needs_search=intent.needs_search,
                   search_query=intent.search_query,
                   suggested_tool=intent.suggested_tool,
                   prompt_hint=intent.prompt_hint,
                   confidence=intent.confidence,
                   source=intent.source)

        # ---- decision-model routing (AVA-32): prefix the chosen tool ---
        # onto the user's message and let the LLM invoke it via function
        # calling — no pre-execution (the catalog will grow past
        # web_search, and executable arguments are the LLM's job). The
        # regex path below keeps its pre-execution behavior.
        forced_tool_choice: dict | None = None
        if intent.prompt_hint and intent.suggested_tool:
            available = {t["function"]["name"] for t in self.tools.schemas}
            if intent.suggested_tool not in available:
                log.warning(
                    "classifier suggested unregistered tool %r; not "
                    "prefixing a hint", intent.suggested_tool)
            else:
                for i in range(len(working) - 1, -1, -1):
                    if working[i].get("role") == "user":
                        content = working[i].get("content")
                        if isinstance(content, str) and content.strip():
                            working[i] = {
                                **working[i],
                                "content":
                                    f"{intent.prompt_hint}\n\n{content}",
                            }
                        break
                # The router already decided the tool; force the call on
                # the FIRST LLM request so a weak tool-caller cannot
                # answer from memory instead (live-verified: LFM2-8B
                # ignored the prefix alone). The model still writes the
                # arguments; later requests return to "auto".
                forced_tool_choice = {
                    "type": "function",
                    "function": {"name": intent.suggested_tool},
                }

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
            trace_tool_call(call)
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
                yield speech(self.progress_text, "progress")
                execution = await task
            finally:
                if not task.done():
                    task.cancel()
            trace_tool_result(call, execution)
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
                yield speech(
                    "I couldn't verify that with web search just now.", "answer")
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

            # Intent-aware prompt hints are wired at the TOP of this loop
            # (AVA-32): a decision-model tool choice prefixes
            # "Use the '<tool>' to answer the following question." onto
            # the user's message before the first LLM call.

            llm_calls += 1
            llm_call_id = f"llm-{llm_calls}"
            # Router-decided tool calls go out LEAN: just the prefixed
            # user message. Live-verified (AVA-32): the persona system
            # stack makes this model speak instead of emitting the
            # forced call — writing tool arguments needs no persona. The
            # answer request below uses the full stack (persona +
            # policies + history + tool results).
            request_messages = working
            if forced_tool_choice is not None:
                request_messages = [
                    m for m in working if m.get("role") == "user"][-1:]
            async def deltas() -> AsyncIterator[str]:
                nonlocal requested
                async for event in self.llm.stream_events(
                        request_messages, response_tools, trace=trace,
                        call_id=llm_call_id,
                        tool_choice=forced_tool_choice):
                    if event.kind == "text":
                        yield event.text
                    elif event.kind == "tool_calls":
                        requested = event.tool_calls

            async for sentence in sentences_from_deltas(deltas()):
                yield speech(sentence, "answer")
            # Tool forcing applies to the first request of the routed
            # turn only; follow-ups (with results in context) choose freely.
            forced_tool_choice = None

            if not requested:
                return

            if response_tools is None:
                yield speech("I couldn't complete that lookup just now.", "answer")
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
                trace_tool_call(call)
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
                        yield speech(self.progress_text, "progress")
                    execution = await task
                finally:
                    if not task.done():
                        task.cancel()
                trace_tool_result(call, execution)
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
