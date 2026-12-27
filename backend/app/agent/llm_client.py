"""Streaming chat-completions client (OpenAI-compatible) + sentence chunker.

Works against llama-server (compose `llm` service) or any OpenAI-compatible
endpoint (OpenAI/Together/Groq/OpenRouter/...) — configure LLM_BASE_URL /
LLM_API_KEY / LLM_MODEL. Failures raise LLMUnavailable so the orchestrator
can degrade to a clean client-facing error.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import AsyncIterator

import httpx

from ..config import settings


class LLMUnavailable(RuntimeError):
    """LLM endpoint unreachable or misbehaving (clear client-facing error)."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class LLMEvent:
    kind: str
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str,
                 timeout_s: float = 120.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.transport = transport

    async def stream_events(self, messages: list[dict],
                            tools: list[dict] | None = None) -> AsyncIterator[LLMEvent]:
        """Yield text immediately or one completed, accumulated tool-call event.

        The configured model has been verified to emit text-only and tool-only
        responses. Fail closed if a provider mixes the two: text may already
        have reached speech and cannot be retracted.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": (
                settings.llm_tool_temperature if tools
                else settings.llm_temperature),
            "max_tokens": settings.llm_max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        tool_parts: dict[int, dict[str, str]] = {}
        mode: str | None = None
        tool_call_completed = False
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s,
                                         transport=self.transport) as client:
                async with client.stream(
                        "POST", f"{self.base_url}/chat/completions",
                        json=payload, headers=headers) as resp:
                    if resp.status_code != 200:
                        body = (await resp.aread()).decode(errors="replace")[:200]
                        raise LLMUnavailable(
                            f"LLM HTTP {resp.status_code}: {body}")
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue  # SSE comments / keepalives
                        data = line[len("data:"):].strip()
                        if data == "[DONE]":
                            if tool_parts and not tool_call_completed:
                                raise LLMUnavailable(
                                    "LLM stream ended before completing its tool call")
                            break
                        try:
                            obj = json.loads(data)
                        except ValueError:
                            continue
                        choices = obj.get("choices") or []
                        if choices:
                            choice = choices[0]
                            delta = choice.get("delta") or {}
                            piece = delta.get("content")
                            if piece:
                                if mode == "tools":
                                    raise LLMUnavailable(
                                        "LLM mixed text with a tool call in one response")
                                mode = "text"
                                yield LLMEvent(kind="text", text=piece)
                            for fragment in delta.get("tool_calls") or []:
                                if mode == "text":
                                    raise LLMUnavailable(
                                        "LLM mixed text with a tool call in one response")
                                mode = "tools"
                                try:
                                    index = int(fragment.get("index", 0))
                                except (TypeError, ValueError) as exc:
                                    raise LLMUnavailable(
                                        "LLM returned an invalid tool-call index") from exc
                                part = tool_parts.setdefault(
                                    index, {"id": "", "name": "", "arguments": ""})
                                if fragment.get("id"):
                                    part["id"] += str(fragment["id"])
                                function = fragment.get("function") or {}
                                if function.get("name"):
                                    part["name"] += str(function["name"])
                                if function.get("arguments"):
                                    part["arguments"] += str(function["arguments"])
                            if choice.get("finish_reason") == "tool_calls":
                                calls = tuple(
                                    ToolCall(id=v["id"], name=v["name"],
                                             arguments=v["arguments"])
                                    for _, v in sorted(tool_parts.items()))
                                if not calls or any(not c.id or not c.name for c in calls):
                                    raise LLMUnavailable(
                                        "LLM returned an incomplete tool call")
                                tool_call_completed = True
                                yield LLMEvent(kind="tool_calls", tool_calls=calls)
                                return
                    if tool_parts and not tool_call_completed:
                        raise LLMUnavailable(
                            "LLM stream ended before completing its tool call")
        except httpx.ConnectError as exc:
            raise LLMUnavailable(
                "cannot reach the LLM service — if this is the first start, "
                "it downloads the model for several minutes; try again "
                "shortly") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"LLM connection failed: {exc}") from exc

    async def stream_deltas(self, messages: list[dict]) -> AsyncIterator[str]:
        """Compatibility path for callers without tools."""
        async for event in self.stream_events(messages):
            if event.kind == "text":
                yield event.text


# A sentence is complete when terminal punctuation is followed by whitespace
# (or the stream ends). Long unpunctuated runs are flushed at a word
# boundary so the avatar never waits on a wall of text.
_SENT_END = re.compile(r"(?<=[.!?…])[ \t\n]+")


async def sentences_from_deltas(deltas: AsyncIterator[str],
                                max_len: int = 140) -> AsyncIterator[str]:
    """Re-chunk token deltas into speakable sentences.

    Yields stripped, non-empty sentences as they complete; anything left in
    the buffer at stream end is flushed as a final sentence. Mirrors the
    spirit of tts.split_sentences (short sentences = low TTFA) without
    re-implementing its batch heuristics.
    """
    buf = ""

    def take_complete() -> list[str]:
        nonlocal buf
        out: list[str] = []
        while True:
            m = _SENT_END.search(buf)
            if not m:
                break
            sent = buf[:m.start()].strip()  # includes the terminal punctuation
            buf = buf[m.end():]
            if sent:
                out.append(sent)
        return out

    async for piece in deltas:
        buf += piece
        for sent in take_complete():
            yield sent
        # Unpunctuated run too long: flush at the last word boundary.
        while len(buf) > max_len:
            cut = buf.rfind(" ", 0, max_len + 1)
            if cut <= 0:
                cut = max_len
            sent, buf = buf[:cut], buf[cut:].lstrip()
            if sent.strip():
                yield sent.strip()

    tail = buf.strip()
    if tail:
        yield tail
