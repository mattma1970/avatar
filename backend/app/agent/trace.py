"""Opt-in structured JSON tracing for agent turns (AVA-24).

Enable with ``AGENT_TRACE=1``. Each event is one JSON object on the standard
``logging`` logger ``app.agent.trace``, correlated by turn/utterance id and a
per-turn monotonic sequence number. Raw data is included: the actual LLM input
messages, full response text, reasoning/thinking tokens when the provider emits
them, tool calls and results, and the final agent output.

When enabled, events are both written to stderr (``docker compose logs``) and
appended as JSONL to ``AGENT_TRACE_FILE`` (default
``/logs/agent-trace-{timestamp}.jsonl``, mapped to host ``./logs`` by
compose). ``{timestamp}`` expands to the UTC startup time so each run gets a
new file and previous traces are preserved.

Disabled by default: routine application logs never contain conversation
bodies, and no trace file/handler is written to unless tracing is enabled.
Provider credentials/headers are never included in events.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any

from ..config import settings

trace_log = logging.getLogger("app.agent.trace")
trace_log.setLevel(logging.INFO)
if not any(type(handler) is logging.StreamHandler
           for handler in trace_log.handlers):
    _stream_handler = logging.StreamHandler(sys.stderr)
    _stream_handler.setFormatter(logging.Formatter("%(message)s"))
    trace_log.addHandler(_stream_handler)
trace_log.propagate = False

_file_handler: logging.FileHandler | None = None
_file_handler_path: str = ""
_file_handler_template: str = ""


def resolve_trace_file_path(file_path: str,
                            now: datetime | None = None) -> str:
    """Expand ``{timestamp}`` (UTC ``YYYYMMDD-HHMMSS``) in a trace path.

    If a timestamped file already exists (e.g. two starts in the same second),
    add a numeric suffix so previous logs are never overwritten or merged.
    Paths without the placeholder are returned unchanged.
    """
    if not file_path or "{timestamp}" not in file_path:
        return file_path
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
    resolved = file_path.replace("{timestamp}", stamp)
    if not os.path.exists(resolved):
        return resolved
    root, ext = os.path.splitext(resolved)
    suffix = 1
    while os.path.exists(f"{root}-{suffix}{ext}"):
        suffix += 1
    return f"{root}-{suffix}{ext}"


def configure_trace_logging(enabled: bool | None = None,
                            file_path: str | None = None) -> str | None:
    """Attach/detach the JSONL trace file sink.

    Returns the active trace file path when enabled and writable, else None.
    The directory is created if needed; an unwritable path disables only the
    file sink (stderr tracing still works) instead of breaking the service.
    """
    if enabled is None:
        enabled = settings.agent_trace
    if file_path is None:
        file_path = settings.agent_trace_file
    global _file_handler, _file_handler_path, _file_handler_template
    if not enabled:
        if _file_handler is not None:
            trace_log.removeHandler(_file_handler)
            _file_handler.close()
        _file_handler = None
        _file_handler_path = ""
        _file_handler_template = ""
        return None
    if not file_path:
        return None
    if (_file_handler is not None
            and _file_handler_template == file_path):
        return _file_handler_path
    if _file_handler is not None:
        trace_log.removeHandler(_file_handler)
        _file_handler.close()
        _file_handler = None
        _file_handler_path = ""
        _file_handler_template = ""
    resolved_path = resolve_trace_file_path(file_path)
    try:
        parent = os.path.dirname(resolved_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        handler = logging.FileHandler(resolved_path, encoding="utf-8")
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "agent trace file %s unavailable (%s); stderr trace remains on",
            resolved_path, exc)
        return None
    handler.setFormatter(logging.Formatter("%(message)s"))
    trace_log.addHandler(handler)
    _file_handler = handler
    _file_handler_path = resolved_path
    _file_handler_template = file_path
    return resolved_path


class AgentTrace:
    """Emit ordered, correlated JSON trace events for one agent turn."""

    def __init__(self, turn_id: str = "", *, enabled: bool | None = None):
        self.turn_id = str(turn_id or "")
        self.enabled = settings.agent_trace if enabled is None else bool(enabled)
        self._seq = 0

    def emit(self, event: str, **fields: Any) -> None:
        if not self.enabled:
            return
        self._seq += 1
        record = {
            "type": "agent_trace",
            "version": 1,
            "ts": datetime.now(timezone.utc).isoformat(),
            "turn_id": self.turn_id,
            "seq": self._seq,
            "event": event,
            **fields,
        }
        trace_log.info(json.dumps(record, ensure_ascii=False, default=str))
