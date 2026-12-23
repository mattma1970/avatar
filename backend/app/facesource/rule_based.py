"""Rule-based face source: naive grapheme->phoneme->ARKit mapping.

No models, no downloads: a crude English letter-to-sound pass produces a
mini-IPA phoneme stream, phoneme class weights distribute it across the actual
sentence duration, and a triangular coarticulation kernel smooths targets into
30 fps frames.

This is deliberately the STIFF baseline (the Azure-viseme quality you wanted to
move away from). Its job is to prove the pipeline and give Audio2Face-3D an
A/B control. Production upgrades: use Kokoro/misaki phoneme timing, or replace
this source entirely with A2FBridgeSource.
"""

from __future__ import annotations

import re

from ..arkit import ARKIT_INDEX, weights_to_vector
from ..tts.base import SentenceAudio
from .arkit_map import DEFAULT_CLASS_WEIGHT, PHONEME_CLASS, PHONEME_TO_ARKIT
from .base import FaceFrame

# Multi-char grapheme rules, matched longest-first.
_GRAPHEME_RULES: list[tuple[str, list[str]]] = [
    ("tion", ["sh", "n"]), ("sion", ["zh", "n"]), ("ough", ["ao"]),
    ("eigh", ["ey"]), ("igh", ["ay"]), ("sch", ["sk"]),
    ("ch", ["ch"]), ("sh", ["sh"]), ("th", ["th"]), ("ph", ["f"]),
    ("wh", ["w"]), ("ck", ["k"]), ("ng", ["ng"]), ("qu", ["k", "w"]),
    ("ee", ["iy"]), ("ea", ["iy"]), ("oo", ["uw"]), ("ou", ["aw"]),
    ("ow", ["ow"]), ("ai", ["ey"]), ("ay", ["ey"]), ("oa", ["ow"]),
    ("oi", ["oy"]), ("oy", ["oy"]), ("au", ["ao"]), ("aw", ["ao"]),
    ("ue", ["uw"]),
]
_GRAPHEME_RULES.sort(key=lambda r: len(r[0]), reverse=True)

_SINGLE: dict[str, str] = {
    "a": "aa", "e": "eh", "i": "ih", "o": "ao", "u": "uh", "y": "ih",
    "b": "b", "c": "k", "d": "d", "f": "f", "g": "g", "h": "h", "j": "j",
    "k": "k", "l": "l", "m": "m", "n": "n", "p": "p", "q": "k", "r": "r",
    "s": "s", "t": "t", "v": "v", "w": "w", "x": "k", "z": "z",
}


class RuleBasedSource:
    name = "rule-based"

    def __init__(self, fps: int = 30, kernel_ms: float = 90.0):
        self.fps = fps
        self.kernel_ms = kernel_ms

    # ------------------------------------------------------------- phonemization
    @staticmethod
    def _phonemize(text: str) -> list[str]:
        out: list[str] = []
        words = re.findall(r"[A-Za-z']+", text)
        for wi, word in enumerate(words):
            if wi:
                out.append("sil")
            w = word.lower().strip("'")
            if not w:
                continue
            # crude silent-final-e handling (magic e is out of scope here)
            if len(w) >= 3 and w.endswith("e") and not w.endswith(("ee", "ye", "ue")):
                w = w[:-1]
            i = 0
            while i < len(w):
                matched = False
                for surf, syms in _GRAPHEME_RULES:
                    if w.startswith(surf, i):
                        out.extend(syms)
                        i += len(surf)
                        matched = True
                        break
                if not matched:
                    ch = w[i]
                    if ch == "c":
                        nxt = w[i + 1] if i + 1 < len(w) else ""
                        out.append("s" if nxt in "eiy" else "k")
                    elif ch in _SINGLE:
                        out.append(_SINGLE[ch])
                    i += 1
        return out

    # ------------------------------------------------------------- frame building
    def generate(self, text: str, audio: SentenceAudio) -> list[FaceFrame]:
        symbols = self._phonemize(text)
        if not symbols:
            return []

        dur = max(float(audio.duration_ms), 50.0)
        weights = [PHONEME_CLASS.get(s, DEFAULT_CLASS_WEIGHT) for s in symbols]
        total_w = sum(weights) or 1.0

        # contiguous phoneme intervals scaled to the real sentence duration
        intervals: list[tuple[float, float, dict[str, float]]] = []
        t = 0.0
        for sym, w in zip(symbols, weights):
            span = dur * w / total_w
            intervals.append((t, t + span, PHONEME_TO_ARKIT.get(sym, {})))
            t += span
        intervals[-1] = (intervals[-1][0], dur, intervals[-1][2])

        # sample at fps with a triangular coarticulation kernel: each output
        # frame blends nearby phoneme targets, so mouth shapes glide instead of
        # snapping (this is most of what separates "stiff" from "plausible").
        step_ms = 1000.0 / self.fps
        w_ms = self.kernel_ms
        frames: list[FaceFrame] = []
        tt = 0.0
        while tt <= dur + 1e-6:
            acc = [0.0] * len(ARKIT_INDEX)
            wsum = 0.0
            for (a, b, target) in intervals:
                center = 0.5 * (a + b)
                d = abs(tt - center)
                reach = w_ms + 0.5 * (b - a)
                if d > reach:
                    continue
                kw = max(0.0, 1.0 - d / w_ms)
                if kw <= 0.0:
                    continue
                for name, val in target.items():
                    acc[ARKIT_INDEX[name]] += val * kw
                wsum += kw
            if wsum > 0:
                acc = [min(max(v / wsum, 0.0), 1.0) for v in acc]
            frames.append(FaceFrame(t_ms=tt, weights=weights_to_vector({})))
            frames[-1].weights = acc
            tt += step_ms
        return frames
