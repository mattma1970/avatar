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
from .prompts import BOOK_GROUNDING_PROMPT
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

    # System message for the router-decided TOOL-CALL request only (the
    # answer request keeps the full persona stack). LFM2-8B has a
    # trained-in "I can't access real-time data" refusal prior that even
    # prompt-level tool_choice forcing cannot beat (live-verified on a
    # stock-price question) — this targets that prior directly, and the
    # enforcement path below catches whatever still refuses.
    _TOOL_CALL_SYSTEM_PROMPT = (
        "You are a tool-calling assistant. Your tools are real and are "
        "executed by the system. When instructed to use a tool, emit the "
        "tool call — never claim you cannot access real-time, current, or "
        "external information, and do not answer with text instead.")

    # Follow-up query rewrite (single-turn request): the forced lean call
    # has no conversation history (multi-turn forced calls made LFM2-8B
    # answer in text instead of emitting the forced call), and without
    # history the model writes unresolved searches like "it performed
    # over the last few months". A dedicated single-turn rewrite resolves
    # pronouns/references from the conversation first.
    _REWRITE_SYSTEM_PROMPT = (
        "You rewrite follow-up questions into standalone web search "
        "queries. Resolve pronouns and references using the conversation. "
        "Reply with ONLY the search query - no quotes, no explanation.")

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
                     trace: AgentTrace | None = None,
                     thinking: bool | None = None
                     ) -> AsyncIterator[AgentOutput]:
        trace = trace or AgentTrace(enabled=False)
        outputs: list[dict[str, str]] = []
        error: str | None = None
        try:
            async for output in self._stream(
                    messages, trace, outputs, thinking=thinking):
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
                      outputs: list[dict[str, str]],
                      thinking: bool | None = None
                      ) -> AsyncIterator[AgentOutput]:
        working = [dict(message) for message in messages]
        tool_calls_used = 0
        progress_sent = False
        llm_calls = 0
        # Set once a book_search result enters the context: the answer
        # request then carries the grounding policy line (AVA-37).
        book_grounding = False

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
                   is_follow_up=intent.is_follow_up,
                   confidence=intent.confidence,
                   source=intent.source)

        # ---- decision-model routing (AVA-32): prefix the chosen tool ---
        # onto the user's message and let the LLM invoke it via function
        # calling — no pre-execution (the catalog will grow past
        # web_search, and executable arguments are the LLM's job). The
        # regex path below keeps its pre-execution behavior.
        forced_tool_choice: dict | None = None
        rewritten_query: str | None = None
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
                            if intent.is_follow_up:
                                rewritten_query = \
                                    await self._rewrite_followup_query(
                                        content, working, trace)
                            prefixed = f"{intent.prompt_hint}\n\n{content}"
                            if rewritten_query:
                                prefixed = (
                                    f"{intent.prompt_hint}\n\n"
                                    f"Standalone search query: "
                                    f"{rewritten_query}\n\n"
                                    f"User question: {content}")
                            working[i] = {
                                **working[i],
                                "content": prefixed,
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
            available = [t["function"]["name"] for t in self.tools.schemas]
            if tool_name not in available:
                if len(available) == 1:
                    # AVA-39 hardening: the suggestion is unregistered but
                    # exactly one tool is registered (regex-configured
                    # book session: regex suggests web_search, only
                    # book_search is registered) — the sole tool is the
                    # only candidate; route there instead of erroring.
                    log.warning(
                        "classifier suggested unregistered tool %r; using "
                        "the sole registered tool %r instead",
                        tool_name, available[0])
                    tool_name = available[0]
                else:
                    # Zero or multiple tools: safe degradation as before
                    # — fire the default and let the registry report the
                    # error (no crash).
                    tool_name = "web_search"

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
                if tool_name == "book_search":
                    yield speech(
                        "I couldn't look that up in the book just now.",
                        "answer")
                else:
                    yield speech(
                        "I couldn't verify that with web search just now.",
                        "answer")
                return
            if tool_name == "book_search":
                # Grounding policy (AVA-37): the answer request below gets
                # the excerpts-only line.
                book_grounding = True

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
            # Router-decided tool calls go out LEAN: an anti-refusal
            # system line plus the prefixed user message. Live-verified
            # (AVA-32): the persona system stack makes this model speak
            # instead of emitting the forced call — writing tool
            # arguments needs no persona. The answer request below uses
            # the full stack (persona + policies + history + results).
            request_messages = working
            if forced_tool_choice is not None:
                request_messages = [
                    {"role": "system",
                     "content": self._TOOL_CALL_SYSTEM_PROMPT},
                    *[m for m in working if m.get("role") == "user"][-1:],
                ]
            elif book_grounding:
                # AVA-37: excerpts-only grounding line for this turn's
                # answer request — prepended, persona stack untouched.
                request_messages = [
                    {"role": "system", "content": BOOK_GROUNDING_PROMPT},
                    *working,
                ]
            async def deltas() -> AsyncIterator[str]:
                nonlocal requested
                async for event in self.llm.stream_events(
                        request_messages, response_tools, trace=trace,
                        call_id=llm_call_id,
                        tool_choice=forced_tool_choice,
                        thinking=thinking):
                    if event.kind == "text":
                        yield event.text
                    elif event.kind == "tool_calls":
                        requested = event.tool_calls

            forced = forced_tool_choice is not None
            async for sentence in sentences_from_deltas(deltas()):
                if forced:
                    # A forced request answering with text is a refusal
                    # ("I can't access real-time data") — never the
                    # answer. Drop it: the enforcement below runs the
                    # routed tool instead of speaking the refusal.
                    continue
                yield speech(sentence, "answer")

            if forced and not requested:
                # Enforcement (AVA-32): the router already decided this
                # tool; a refused handoff must not turn into a spoken
                # "I can't look that up". Execute the tool directly with
                # a derived argument and answer from the results.
                fallback = self._fallback_tool_arguments(
                    intent.suggested_tool, rewritten_query or user_text)
                if fallback is None:
                    trace.emit("tool_enforcement",
                               tool=intent.suggested_tool,
                               outcome="no_derivable_arguments")
                    yield speech("I couldn't look that up just now.", "answer")
                    return
                trace.emit("tool_enforcement",
                           tool=intent.suggested_tool,
                           outcome="executed_with_derived_arguments",
                           arguments=fallback)
                requested = (ToolCall(
                    id=f"call_{uuid.uuid4().hex}",
                    name=intent.suggested_tool,
                    arguments=json.dumps(fallback)),)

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
                # AVA-43: every search-shaped tool (web_search, book_search)
                # takes a "query" argument — extract it for all of them so
                # the activity UI shows the real query on every path.
                query = self._search_query(call.arguments)
                trace_tool_call(call)
                # AVA-43: the in-progress indicator for every search tool
                # (web_search AND book_search) — the bubble appears while
                # the tool runs, then converts in place on completion.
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
                if call.name == "book_search" and not execution.error:
                    book_grounding = True  # AVA-37 grounding policy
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

    async def _rewrite_followup_query(
            self, user_text: str, messages: list[dict],
            trace: AgentTrace) -> str | None:
        """Rewrite a follow-up into a standalone tool query using the
        conversation, via a single-turn LLM request. Returns the cleaned
        query, or None (caller falls back to the original user text)."""
        conversation = self._rewrite_conversation(messages)
        if not conversation:
            trace.emit("query_rewrite", original=user_text, rewritten=None,
                       outcome="skipped_no_history")
            return None
        prompt = (
            f"Conversation:\n{conversation}\n\n"
            f"Follow-up question: {user_text.strip()}\n\n"
            "Standalone search query:")
        parts: list[str] = []
        try:
            async for event in self.llm.stream_events(
                    [{"role": "system",
                      "content": self._REWRITE_SYSTEM_PROMPT},
                     {"role": "user", "content": prompt}],
                    None, trace=trace, call_id="query_rewrite",
                    thinking=False, purpose="followup_rewrite",
                    temperature=0.0, max_tokens=128):
                if event.kind == "text":
                    parts.append(event.text)
        except Exception as exc:
            log.warning(
                "follow-up query rewrite failed (%s); using the original "
                "question", exc)
            trace.emit("query_rewrite", original=user_text, rewritten=None,
                       outcome="failed", error=str(exc))
            return None
        rewritten = self._clean_rewritten_query("".join(parts))
        if not rewritten:
            trace.emit("query_rewrite", original=user_text, rewritten=None,
                       outcome="empty")
            return None
        trace.emit("query_rewrite", original=user_text, rewritten=rewritten,
                   outcome="rewritten")
        return rewritten

    @staticmethod
    def _rewrite_conversation(messages: list[dict], max_turns: int = 8,
                              max_chars: int = 800) -> str:
        """Prior user/assistant turns as plain text for the rewrite
        request (excludes system/tool messages and the current user turn)."""
        last_user = None
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                last_user = i
                break
        if last_user is None:
            return ""
        turns: list[tuple[str, str]] = []
        for message in messages[:last_user]:
            role = message.get("role")
            content = message.get("content")
            if role not in ("user", "assistant"):
                continue
            if not isinstance(content, str) or not content.strip():
                continue
            text = " ".join(content.split())[:max_chars]
            turns.append((role, text))
        turns = turns[-max_turns:]
        if not any(role == "assistant" for role, _ in turns):
            return ""
        return "\n".join(
            f"{'User' if role == 'user' else 'Assistant'}: {text}"
            for role, text in turns)

    @staticmethod
    def _clean_rewritten_query(text: str) -> str:
        raw = (text or "").strip()
        if not raw:
            return ""
        line = raw.splitlines()[0].strip()
        for prefix in ("Standalone search query:", "Search query:", "Query:"):
            if line.lower().startswith(prefix.lower()):
                line = line[len(prefix):].strip()
        line = line.strip(" \t\r\n\"'`“”‘’")
        return line[:300].strip()

    def _fallback_tool_arguments(self, tool_name: str,
                                 user_text: str) -> dict | None:
        """Derive executable arguments for a tool whose handoff the LLM
        refused (AVA-32 enforcement): fill the tool's first required
        string parameter (any string parameter when none is required)
        with the user's message, cleaned like a search query. Returns
        None when the tool declares no string parameter — nothing
        derivable, so the turn fails safely instead."""
        schema = next(
            (t["function"] for t in self.tools.schemas
             if t["function"]["name"] == tool_name), None)
        if not schema:
            return None
        parameters = schema.get("parameters") or {}
        properties = parameters.get("properties") or {}
        required = parameters.get("required") or []
        for name in [*required, *properties]:
            prop = properties.get(name)
            if isinstance(prop, dict) and prop.get("type") == "string":
                query = RegexClassifier._clean_search_query(user_text)
                return {name: query or user_text.strip()}
        return None

    @staticmethod
    def _search_results(execution: ToolExecution) -> list[dict[str, str]]:
        if execution.error or not isinstance(execution.result, dict):
            return []
        chunks = execution.result.get("chunks")
        if isinstance(chunks, list):
            # book_search result (AVA-37): excerpts drive the activity UI;
            # score rides along (AVA-43) so the expanded bubble can mirror
            # the RAG CLI's "Result i (score X.XXX) | heading" rows.
            return [
                {"title": c.get("heading_path")
                         or execution.result.get("book", ""),
                 "url": "",
                 "snippet": c.get("text", ""),
                 "score": c.get("score")}
                for c in chunks if isinstance(c, dict)
            ][:5]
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
