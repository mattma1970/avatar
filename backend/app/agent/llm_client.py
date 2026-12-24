"""Streaming chat-completions client (OpenAI-compatible) + sentence chunker.

Works against llama-server (compose `llm` service) or any OpenAI-compatible
endpoint (OpenAI/Together/Groq/OpenRouter/...) — configure LLM_BASE_URL /
LLM_API_KEY / LLM_MODEL. Failures raise LLMUnavailable so the orchestrator
can degrade to a clean client-facing error.
"""

from __future__ import annotations

import json
import re
from typing import AsyncIterator

import httpx

from ..config import settings


class LLMUnavailable(RuntimeError):
    """LLM endpoint unreachable or misbehaving (clear client-facing error)."""


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str,
                 timeout_s: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    async def stream_deltas(self, messages: list[dict]) -> AsyncIterator[str]:
        """Yield content deltas from a streaming chat completion."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": settings.llm_temperature,
            "max_tokens": settings.llm_max_tokens,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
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
                            break
                        try:
                            obj = json.loads(data)
                        except ValueError:
                            continue
                        choices = obj.get("choices") or []
                        if choices:
                            piece = (choices[0].get("delta") or {}).get("content")
                            if piece:
                                yield piece
        except httpx.ConnectError as exc:
            raise LLMUnavailable(
                "cannot reach the LLM service — if this is the first start, "
                "it downloads the model for several minutes; try again "
                "shortly") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"LLM connection failed: {exc}") from exc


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
