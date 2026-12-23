"""Phoneme-timed ARKit face source (CPU, zero model inference).

Ports the intelligence of the `phenomes` project's viseme-core (per-phoneme
timings -> shape envelopes -> blending -> smoothing) from the 15 Oculus
visemes to the full 52-shape ARKit set, and moves it server-side so one brain
drives any ARKit-rigged character the browser renders.

Timing contract: the TTS engine attaches real per-word timestamps + IPA
(`SentenceAudio.words`, from Kokoro/misaki `MToken.start_ts/end_ts`). Each
word's IPA is segmented against the inventory below and its REAL duration is
distributed across phonemes by class weight (vowels long, plosives short) --
the standard TalkingHead/Rhubarb approach. Word boundaries are real; only the
sub-word split is estimated, which is most of what separates "stiff" from
"plausible". Punctuation carries no phonemes -> the mouth stays still (the
phenomes M2.1 lesson: pauses must not animate).

When a sentence has no word timings (e.g. the stub TTS), this source delegates
per-sentence to the rule-based grapheme heuristic, so the wire protocol never
changes for the client.
"""

from __future__ import annotations

from ..arkit import ARKIT_INDEX, ARKIT_SHAPES
from ..tts.base import SentenceAudio
from .base import FaceFrame
from .rule_based import RuleBasedSource

# ---------------------------------------------------------------- IPA inventory
# Greedy longest-match segmentation of misaki's continuous IPA (no inter-phoneme
# spaces). Stress/length marks are stripped before matching; any other unknown
# character is skipped by the segmentation loop, so _STRIP stays minimal.
_DIPHTHONGS = ("eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "ʊə", "ɪə", "eə")
_MONOPHTHONGS = ("i", "ɪ", "u", "ʊ", "ʌ", "ɜ", "ə", "ɐ", "e", "ɛ", "æ", "ɑ", "ɔ", "o")
_CONSONANTS = ("tʃ", "dʒ", "p", "b", "t", "d", "k", "g", "f", "v", "θ", "ð",
               "s", "z", "ʃ", "ʒ", "h", "m", "n", "ŋ", "l", "ɹ", "r", "j", "w")
_STRIP = "ˈˌː "  # stress, length, whitespace
_INVENTORY = sorted(_DIPHTHONGS + _MONOPHTHONGS + _CONSONANTS,
                    key=len, reverse=True)

# Duration weights for distributing a word's real duration across its phonemes.
_CLASS_W: dict[str, float] = {}
_CLASS_W.update({p: 1.30 for p in _DIPHTHONGS})
_CLASS_W.update({p: 1.15 for p in "ɑaæɛeɔo"})
_CLASS_W.update({p: 0.95 for p in "ɪiuʊ"})
_CLASS_W.update({p: 0.90 for p in "ʌɜəɐ"})
_CLASS_W.update({p: 0.70 for p in "mnŋlɹrjw"})
_CLASS_W.update({p: 0.60 for p in "vðzʒbdgdʒ"})
_CLASS_W.update({p: 0.55 for p in "fθsʃhptktʃ"})
_DEFAULT_W = 0.60

# IPA -> ARKit mouth targets (0..1 per shape; jaw + lips + tongue only -- eyes
# and brows are left to the renderer's procedural blink/idle layer).
_MOUTH_MAP: dict[str, dict[str, float]] = {
    # vowels: jaw openness + lip spread or rounding
    "ɑ": {"jawOpen": 0.62}, "a": {"jawOpen": 0.58},
    "æ": {"jawOpen": 0.48, "mouthStretchLeft": 0.18,
         "mouthStretchRight": 0.18},
    "ɛ": {"jawOpen": 0.38, "mouthSmileLeft": 0.12,
         "mouthSmileRight": 0.12},
    "e": {"jawOpen": 0.30, "mouthSmileLeft": 0.20, "mouthSmileRight": 0.20},
    "i": {"jawOpen": 0.14, "mouthSmileLeft": 0.38, "mouthSmileRight": 0.38},
    "ɪ": {"jawOpen": 0.18, "mouthSmileLeft": 0.22,
         "mouthSmileRight": 0.22},
    "ʊ": {"jawOpen": 0.14, "mouthPucker": 0.22},
    "u": {"jawOpen": 0.10, "mouthPucker": 0.40, "mouthFunnel": 0.28},
    "o": {"jawOpen": 0.28, "mouthFunnel": 0.30, "mouthPucker": 0.18},
    "ɔ": {"jawOpen": 0.34, "mouthFunnel": 0.26},
    "ʌ": {"jawOpen": 0.30}, "ɜ": {"jawOpen": 0.24},
    "ə": {"jawOpen": 0.18}, "ɐ": {"jawOpen": 0.20},
    # diphthongs: mid jaw + the character of the glide
    "eɪ": {"jawOpen": 0.26, "mouthSmileLeft": 0.24,
          "mouthSmileRight": 0.24},
    "aɪ": {"jawOpen": 0.34},
    "ɔɪ": {"jawOpen": 0.26, "mouthPucker": 0.20},
    "oʊ": {"jawOpen": 0.24, "mouthFunnel": 0.22, "mouthPucker": 0.14},
    "aʊ": {"jawOpen": 0.30, "mouthPucker": 0.18},
    "ʊə": {"jawOpen": 0.22, "mouthPucker": 0.18},
    "ɪə": {"jawOpen": 0.22, "mouthSmileLeft": 0.14,
          "mouthSmileRight": 0.14},
    "eə": {"jawOpen": 0.26, "mouthSmileLeft": 0.14,
          "mouthSmileRight": 0.14},
    # plosives: closure + small jaw (the burst reads as a quick jaw tick)
    "p": {"mouthClose": 0.48, "jawOpen": 0.06},
    "b": {"mouthClose": 0.44, "jawOpen": 0.10},
    "t": {"mouthClose": 0.18, "jawOpen": 0.16, "tongueOut": 0.10},
    "d": {"mouthClose": 0.16, "jawOpen": 0.18, "tongueOut": 0.10},
    "k": {"jawOpen": 0.26, "mouthFunnel": 0.10},
    "g": {"jawOpen": 0.28, "mouthFunnel": 0.10},
    "tʃ": {"mouthClose": 0.20, "jawOpen": 0.18, "mouthPucker": 0.12},
    "dʒ": {"mouthClose": 0.18, "jawOpen": 0.20, "mouthPucker": 0.12},
    # fricatives
    "f": {"mouthRollLower": 0.30, "jawOpen": 0.10},
    "v": {"mouthRollLower": 0.28, "jawOpen": 0.12},
    "θ": {"tongueOut": 0.28, "jawOpen": 0.16},
    "ð": {"tongueOut": 0.24, "jawOpen": 0.16},
    "s": {"mouthSmileLeft": 0.18, "mouthSmileRight": 0.18, "jawOpen": 0.10},
    "z": {"mouthSmileLeft": 0.16, "mouthSmileRight": 0.16, "jawOpen": 0.12},
    "ʃ": {"mouthPucker": 0.24, "jawOpen": 0.12},
    "ʒ": {"mouthPucker": 0.22, "jawOpen": 0.14},
    "h": {"jawOpen": 0.24, "mouthFunnel": 0.14},
    # nasals: lips/tongue closed, jaw barely moves
    "m": {"mouthClose": 0.38, "jawOpen": 0.04},
    "n": {"mouthClose": 0.14, "jawOpen": 0.10, "tongueOut": 0.08},
    "ŋ": {"jawOpen": 0.16, "mouthClose": 0.10},
    # approximants
    "l": {"jawOpen": 0.18, "tongueOut": 0.14},
    "ɹ": {"mouthFunnel": 0.20, "jawOpen": 0.14},
    "r": {"mouthFunnel": 0.20, "jawOpen": 0.14},
    "w": {"mouthPucker": 0.38, "jawOpen": 0.10},
    "j": {"mouthSmileLeft": 0.22, "mouthSmileRight": 0.22, "jawOpen": 0.10},
}


def _segment(ipa: str) -> list[str]:
    """Greedy longest-match segmentation of one word's continuous IPA."""
    s = "".join(ch for ch in ipa.lower() if ch not in _STRIP)
    out: list[str] = []
    i = 0
    while i < len(s):
        for tok in _INVENTORY:
            if s.startswith(tok, i):
                out.append(tok)
                i += len(tok)
                break
        else:
            i += 1  # unknown mark: skip it
    return out


class PhonemeFaceSource:
    name = "phoneme"

    def __init__(self, fps: int = 30, kernel_ms: float = 90.0,
                 smooth_alpha: float = 0.55):
        self.fps = fps
        self.kernel_ms = kernel_ms
        self.smooth_alpha = smooth_alpha
        self._fallback = RuleBasedSource(fps=fps, kernel_ms=kernel_ms)

    def generate(self, text: str, audio: SentenceAudio) -> list[FaceFrame]:
        if not audio.words:
            return self._fallback.generate(text, audio)

        # (start_ms, end_ms, {shape: weight}) intervals from real word timings
        intervals: list[tuple[float, float, dict[str, float]]] = []
        for w in audio.words:
            phs = _segment(w.phonemes)
            if not phs:
                continue  # punctuation / unmappable: mouth stays still
            a, b = float(w.start_ms), float(w.end_ms)
            if b <= a:
                b = a + 60.0
            weights = [_CLASS_W.get(p, _DEFAULT_W) for p in phs]
            total = sum(weights) or 1.0
            t = a
            for p, wt in zip(phs, weights):
                span = (b - a) * wt / total
                intervals.append((t, t + span, _MOUTH_MAP.get(p, {})))
                t += span
            intervals[-1] = (intervals[-1][0], b, intervals[-1][2])
        if not intervals:
            return self._fallback.generate(text, audio)

        # Sample at fps with the same triangular coarticulation kernel as the
        # rule-based source, so shapes glide across phoneme boundaries instead
        # of snapping (this is most of what separates "stiff" from "plausible").
        dur = max(float(audio.duration_ms), 50.0)
        step_ms = 1000.0 / self.fps
        w_ms = self.kernel_ms
        n_shapes = len(ARKIT_SHAPES)
        frames: list[FaceFrame] = []
        for i in range(int(dur / step_ms) + 1):
            tt = i * step_ms
            acc = [0.0] * n_shapes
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
                    idx = ARKIT_INDEX.get(name)
                    if idx is not None:
                        acc[idx] += val * kw
                wsum += kw
            if wsum > 0:
                acc = [v / wsum for v in acc]
            frames.append(FaceFrame(
                t_ms=tt,
                weights=[min(max(v, 0.0), 1.0) for v in acc],
            ))

        # Light one-pole smoothing (the phenomes technique): removes frame-to-
        # frame jitter without softening jaw onsets.
        alpha = self.smooth_alpha
        prev: list[float] | None = None
        for f in frames:
            if prev is None:
                prev = f.weights
                continue
            f.weights = [p + alpha * (c - p) for p, c in zip(prev, f.weights)]
            prev = f.weights
        return frames
