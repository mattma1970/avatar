"""Small sequential tool loop for the avatar's streamed chat turns."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import AsyncIterator, Literal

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
    """Run text streaming directly, or sequential registered tools then answer."""

    def __init__(self, llm: LLMClient, tools: ToolRegistry,
                 max_tool_calls: int = 4,
                 progress_text: str = "Okay, let me check that and get back to you."):
        self.llm = llm
        self.tools = tools
        self.max_tool_calls = max(1, min(4, max_tool_calls))
        self.progress_text = progress_text

    async def stream(self, messages: list[dict]) -> AsyncIterator[AgentOutput]:
        working = [dict(message) for message in messages]
        tool_calls_used = 0
        progress_sent = False

        while True:
            response_tools = self.tools.schemas if tool_calls_used < self.max_tool_calls else None
            requested: tuple[ToolCall, ...] = ()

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

            # The model is expected to choose either text or tool calls in a
            # response. LLMClient rejects mixed responses before this point.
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
                        # The tool is already running while this is
                        # synthesized and played through the normal TTS path.
                        yield AgentOutput(
                            kind="speech", text=self.progress_text,
                            segment="progress")
                    execution = await task
                finally:
                    if not task.done():
                        task.cancel()
                executions.append(execution)

                working.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(execution.result, ensure_ascii=False),
                })
                if call.name == "web_search":
                    result_query = execution.result.get("query")
                    if isinstance(result_query, str) and result_query.strip():
                        query = result_query.strip()[:500]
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
                            duration_ms=execution.duration_ms)

            if any(execution.error for execution in executions):
                yield AgentOutput(
                    kind="speech",
                    text="I couldn't verify that with web search just now.",
                    segment="answer")
                return

            for call in refused:
                working.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps({
                        "error": "Tool-call limit reached. Answer using the results already available."
                    }),
                })

    @staticmethod
    def _search_query(arguments: str) -> str:
        try:
            value = json.loads(arguments)
        except (ValueError, TypeError):
            return ""
        query = value.get("query") if isinstance(value, dict) else None
        return query.strip()[:500] if isinstance(query, str) else ""

    @staticmethod
    def _search_results(execution: ToolExecution) -> list[dict[str, str]]:
        if execution.error:
            return []
        raw_results = execution.result.get("results")
        if not isinstance(raw_results, list):
            return []
        results = []
        for item in raw_results[:5]:
            if not isinstance(item, dict):
                continue
            results.append({
                "title": str(item.get("title") or "")[:240],
                "url": str(item.get("url") or "")[:2048],
                "snippet": str(item.get("snippet") or "")[:1200],
            })
        return results
