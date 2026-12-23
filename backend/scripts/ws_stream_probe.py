"""WebSocket streaming probe: speaks one utterance through the LIVE backend
and times every protocol message. Verifies Level 1 (incremental face relay):

  per sentence, the first `face` batch should arrive shortly after the
  `sentence` message (NIM startup latency, tens of ms) — not one whole-
  sentence batch after the full NIM round trip (~0.3-1.1 s) — and there
  should be several batches per sentence, each advancing the frame horizon.

The utterance is served by the real stack (TTS -> NIM -> dump), so a fresh
NIM dump lands in ./dumps as a side effect.

Run inside the backend image against the live stack (compose publishes 8000):

  docker run --rm --network host avatar-backend \
    python scripts/ws_stream_probe.py [text] [ws://localhost:8000/ws]

Note: face batches are attributed to the most recent `sentence` message.
That is exact in practice (the NIM runs ~8x real time, so sentence k's
batches finish before sentence k+1's TTS does), but pipelined overlap would
show up as a shifted attribution, not as missing measurements.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

import websockets

DEFAULT_TEXT = "The five boxing wizards jump quickly over the lazy dog."


async def main(uri: str, text: str) -> int:
    t0 = time.monotonic()
    timeline: list[tuple[float, str, str]] = []
    cur_sentence = -1
    sentence_at: dict[int, float] = {}
    stats: dict[int, dict] = {}

    async with websockets.connect(uri, max_size=20 * 1024 * 1024) as ws:
        await ws.send(json.dumps({"type": "speak", "text": text,
                                  "utt_id": "stream-probe"}))
        async for raw in ws:
            msg = json.loads(raw)
            now = time.monotonic()
            kind = msg.get("type")
            if kind == "sentence":
                cur_sentence = msg["index"]
                sentence_at[cur_sentence] = now
                timeline.append((now - t0, "sentence",
                                 f"#{msg['index']} dur={msg['duration_ms'] / 1000:.2f}s"))
            elif kind == "face":
                frames = msg["frames"]
                st = stats.setdefault(cur_sentence, {
                    "batches": 0, "first_dt": None, "frames": 0,
                    "horizon_ms": None})
                st["batches"] += 1
                if st["first_dt"] is None and cur_sentence in sentence_at:
                    st["first_dt"] = now - sentence_at[cur_sentence]
                st["frames"] += len(frames)
                if frames:
                    st["horizon_ms"] = frames[-1][0]
                if st["batches"] <= 3:  # show the first few, not all ~30/s
                    timeline.append((now - t0, "face",
                                     f"#{cur_sentence} +{len(frames)}f "
                                     f"t<= {frames[-1][0]:.0f}ms"))
            elif kind == "end":
                timeline.append((now - t0, "end", ""))
                break
            elif kind == "error":
                print(f"ERROR: {msg.get('message')}")
                return 1

    print(f"{'t_ms':>8}  event")
    for t, kind, info in timeline:
        print(f"{t * 1000:8.0f}  {kind:<9} {info}")
    print()
    print("Level 1 check — per sentence (first_face should be ~tens of ms "
          "after its sentence row above, batches > 1):")
    print(f"{'sent':>5} {'batches':>8} {'first_face_ms':>13} "
          f"{'frames':>7} {'horizon_ms':>11}")
    ok = True
    for i in sorted(stats):
        st = stats[i]
        first = (round(st["first_dt"] * 1000)
                 if st["first_dt"] is not None else None)
        print(f"{i:>5} {st['batches']:>8} {str(first):>13} "
              f"{st['frames']:>7} {round(st['horizon_ms']):>11}")
        if st["batches"] < 2:
            ok = False
    print()
    print("RESULT:", "streaming OK" if ok and stats else
          "NOT STREAMING (single batch per sentence)")
    return 0 if ok and stats else 2


if __name__ == "__main__":
    _text = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TEXT
    _uri = sys.argv[2] if len(sys.argv) > 2 else "ws://localhost:8000/ws"
    raise SystemExit(asyncio.run(main(_uri, _text)))
