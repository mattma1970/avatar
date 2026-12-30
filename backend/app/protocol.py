"""WebSocket protocol: the neutral contract between server and client.

Design rules (keep the seams cheap):
- This protocol speaks ONLY in neutral ARKit blendshape weights. It never mentions
  a specific character, renderer, or face-signal implementation.
- Audio is sent as base64-encoded WAV chunks in JSON messages. For a spike this
  beats binary framing on debuggability; the upgrade path is binary WS frames
  (noted in README).
- Face frames carry an absolute timestamp (ms from utterance start) so the browser
  can sync them to the Web Audio clock — the audio clock is master.

Client -> Server:
  {"type": "speak",  "text": "...", "utt_id": "..."}   request an utterance
                                                       optional: voice, style,
                                                       face_params, bs_multipliers
  {"type": "chat",   "text": "...", ...same optional fields,
                     "thinking": true|false,
                     "knowledge_source": "web"|"<book slug>"}  LLM reply, streamed back
                                                       sentence-by-sentence as
                                                       speak-able utterances.
                                                       Optional per-request
                                                       thinking toggle; a
                                                       leading "/thinking" or
                                                       "/nothinking" directive
                                                       in text does the same
                                                       and is stripped before
                                                       routing/history.
                                                       knowledge_source picks
                                                       the turn's knowledge
                                                       source: "web" (default,
                                                       also when absent) or a
                                                       book slug from
                                                       GET /books; the legacy
                                                       "book" field is a
                                                       deprecated alias with
                                                       the same semantics
  {"type": "cancel"}                                   barge-in: stop everything
  {"type": "ping"}

Server -> Client:
  {"type": "begin",    "utt_id": "...", "sample_rate": 24000, "shapes": [52 names]}
  {"type": "sentence", "utt_id": "...", "index": 0, "segment": "answer", "duration_ms": 1234.5, "audio_b64": "..."}
  {"type": "face",     "utt_id": "...", "frames": [[t_ms, w0..w51], ...]}   (batched)
  {"type": "state",    "state": "thinking"|"speaking"|"idle"}
  {"type": "agent_text", "utt_id": "...", "text": "..."}  one completed LLM
                                                        sentence (transcript UI)
  {"type": "agent_timing", "utt_id": "...", "tool": "web_search", "duration_ms": 123}
  {"type": "agent_search", "utt_id": "...", "call_id": "...",
   "status": "searching"|"complete"|"error", "query": "...",
   "results": [{"title": "...", "url": "...", "snippet": "..."}]}
  {"type": "end",      "utt_id": "..."}
  {"type": "error",    "message": "..."}
"""

from __future__ import annotations

import base64
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from .arkit import ARKIT_SHAPES

_THINKING_DIRECTIVE = re.compile(
    r"^\s*/(nothinking|thinking)(?=$|\s|:)[\s:]*", re.IGNORECASE)


def parse_thinking_directive(text: str) -> tuple[str, bool | None]:
    """Strip a leading ``/thinking`` or ``/nothinking`` per-request
    directive from chat text. Returns (remaining_text, mode); mode is
    None when no directive is present."""
    match = _THINKING_DIRECTIVE.match(text or "")
    if not match:
        return text, None
    return text[match.end():].strip(), match.group(1).lower() == "thinking"


# ---------------------------------------------------------------- client -> server

class SpeakMessage(BaseModel):
    type: str = Field(pattern=r"^speak$")
    text: str = Field(min_length=1, max_length=5000)
    utt_id: Optional[str] = None


class CancelMessage(BaseModel):
    type: str = Field(pattern=r"^cancel$")


class PingMessage(BaseModel):
    type: str = Field(pattern=r"^ping$")


# ---------------------------------------------------------------- server -> client

def begin_msg(utt_id: str, sample_rate: int) -> dict[str, Any]:
    return {
        "type": "begin",
        "utt_id": utt_id,
        "sample_rate": sample_rate,
        "shapes": ARKIT_SHAPES,  # sent once so the client can validate ordering
    }


def sentence_msg(utt_id: str, index: int, duration_ms: float, wav_bytes: bytes,
                 segment: str = "answer") -> dict[str, Any]:
    return {
        "type": "sentence",
        "utt_id": utt_id,
        "index": index,
        "segment": segment,
        "duration_ms": round(duration_ms, 1),
        "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
    }


def face_batch_msg(utt_id: str, frames: list[tuple[float, list[float]]]) -> dict[str, Any]:
    """frames: [(t_ms, dense 52-vector), ...] — compact arrays, not dicts."""
    return {
        "type": "face",
        "utt_id": utt_id,
        "frames": [[round(t, 1), [round(w, 3) for w in vec]] for t, vec in frames],
    }


def state_msg(state: str) -> dict[str, Any]:
    return {"type": "state", "state": state}


def agent_text_msg(utt_id: str, text: str) -> dict[str, Any]:
    """One completed LLM sentence (chat mode) — for the transcript UI."""
    return {"type": "agent_text", "utt_id": utt_id, "text": text}


def agent_timing_msg(utt_id: str, tool: str, duration_ms: float) -> dict[str, Any]:
    return {
        "type": "agent_timing",
        "utt_id": utt_id,
        "tool": tool,
        "duration_ms": round(duration_ms, 1),
    }


def agent_search_msg(utt_id: str, call_id: str, status: str, query: str,
                     results: list[dict[str, str]] | None = None,
                     tool: str = "") -> dict[str, Any]:
    """Search/retrieval activity for the transcript UI. ``tool`` names the
    tool that produced it (e.g. ``book_search`` vs ``web_search``) so the
    UI can label the activity; omitted when empty (additive field,
    AVA-38)."""
    msg: dict[str, Any] = {
        "type": "agent_search",
        "utt_id": utt_id,
        "call_id": call_id,
        "status": status,
        "query": query,
        "results": results or [],
    }
    if tool:
        msg["tool"] = tool
    return msg


def end_msg(utt_id: str) -> dict[str, Any]:
    return {"type": "end", "utt_id": utt_id}


def error_msg(message: str) -> dict[str, Any]:
    return {"type": "error", "message": message}
