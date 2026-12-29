"""Opt-in structured JSON tracing for agent turns (AVA-24).

Enable with ``AGENT_TRACE=1``. Each event is one JSON object on the standard
``logging`` logger ``app.agent.trace`` (stderr -> ``docker compose logs``),
correlated by turn/utterance id and a per-turn monotonic sequence number.
Raw data is included: the actual LLM input messages, full response text,
reasoning/thinking tokens when the provider emits them, tool calls and
results, and the final agent output.

Disabled by default: routine application logs never contain conversation
bodies, and no trace handler is written to unless tracing is enabled.
Provider credentials/headers are never included in events.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from ..config import settings

trace_log = logging.getLogger("app.agent.trace")
trace_log.setLevel(logging.INFO)
if not trace_log.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    trace_log.addHandler(_handler)
trace_log.propagate = False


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
