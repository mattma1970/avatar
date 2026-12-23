"""Heuristic phoneme -> ARKit weight table (rule-based source).

PLACEHOLDER QUALITY ON PURPOSE: this is the stiff control group you mentioned
with Azure's 22 visemes. It exists to (a) validate the whole pipeline end to
end without any models, and (b) give you an A/B baseline when judging whether
Audio2Face-3D actually escapes the uncanny valley.

Phoneme alphabet: the mini-IPA set emitted by rule_based._phonemize(). When you
swap in real TTS-frontend phoneme timing (Kokoro/misaki or espeak-ng), add a
normalization layer mapping those symbols onto these keys.

Keys marked * are espeak-IPA-compatible so an espeak path can reuse them.
"""

from __future__ import annotations

# symbol -> {ARKit shape: target weight}
PHONEME_TO_ARKIT: dict[str, dict[str, float]] = {
    # --- vowels ---
    "ih": {"jawOpen": 0.18, "mouthStretchLeft": 0.15, "mouthStretchRight": 0.15},
    "iy": {"jawOpen": 0.10, "mouthSmileLeft": 0.35, "mouthSmileRight": 0.35,
            "mouthStretchLeft": 0.20, "mouthStretchRight": 0.20},
    "eh": {"jawOpen": 0.28, "mouthStretchLeft": 0.12, "mouthStretchRight": 0.12},
    "aa": {"jawOpen": 0.55, "mouthFunnel": 0.05},
    "ao": {"jawOpen": 0.38, "mouthFunnel": 0.30},
    "uh": {"jawOpen": 0.25},
    "ax": {"jawOpen": 0.15},
    "uw": {"jawOpen": 0.10, "mouthPucker": 0.35, "mouthFunnel": 0.20},
    "er": {"jawOpen": 0.18, "mouthPucker": 0.12},
    # --- diphthongs (two targets blended by the smoother) ---
    "ey": {"jawOpen": 0.20, "mouthSmileLeft": 0.15, "mouthSmileRight": 0.15},
    "ay": {"jawOpen": 0.35},
    "oy": {"jawOpen": 0.25, "mouthFunnel": 0.15},
    "ow": {"jawOpen": 0.30, "mouthFunnel": 0.25, "mouthPucker": 0.10},
    "aw": {"jawOpen": 0.45, "mouthFunnel": 0.15},
    # --- stops (lips together for p/b/m) ---
    "p": {"mouthPressLeft": 0.50, "mouthPressRight": 0.50, "jawOpen": 0.02},
    "b": {"mouthPressLeft": 0.45, "mouthPressRight": 0.45, "jawOpen": 0.05},
    "m": {"mouthPressLeft": 0.45, "mouthPressRight": 0.45, "jawOpen": 0.03},
    "t": {"jawOpen": 0.15, "tongueOut": 0.10},
    "d": {"jawOpen": 0.15, "tongueOut": 0.08},
    "k": {"jawOpen": 0.22},
    "g": {"jawOpen": 0.22},
    # --- fricatives ---
    "f": {"mouthRollLower": 0.30, "jawOpen": 0.06},
    "v": {"mouthRollLower": 0.30, "jawOpen": 0.06},
    "th": {"jawOpen": 0.18, "tongueOut": 0.30},
    "dh": {"jawOpen": 0.18, "tongueOut": 0.25},
    "s": {"mouthStretchLeft": 0.30, "mouthStretchRight": 0.30, "jawOpen": 0.10},
    "z": {"mouthStretchLeft": 0.28, "mouthStretchRight": 0.28, "jawOpen": 0.10},
    "sh": {"mouthPucker": 0.20, "mouthFunnel": 0.12, "jawOpen": 0.12},
    "zh": {"mouthPucker": 0.18, "mouthFunnel": 0.10, "jawOpen": 0.12},
    "h": {"jawOpen": 0.18},
    # --- affricates ---
    "ch": {"mouthPucker": 0.22, "jawOpen": 0.18},
    "j": {"mouthPucker": 0.20, "jawOpen": 0.15},
    # --- nasals / liquids / glides ---
    "n": {"jawOpen": 0.10, "tongueOut": 0.05},
    "ng": {"jawOpen": 0.10, "tongueOut": 0.03},
    "l": {"jawOpen": 0.20, "tongueOut": 0.12},
    "r": {"jawOpen": 0.14, "mouthPucker": 0.10},
    "w": {"mouthPucker": 0.40, "mouthFunnel": 0.28, "jawOpen": 0.08},
    "y": {"mouthSmileLeft": 0.18, "mouthSmileRight": 0.18, "jawOpen": 0.08},
    # --- pause ---
    "sil": {},
}

# Relative duration weight per phoneme class (drives timing in the stub path).
PHONEME_CLASS: dict[str, float] = {
    # vowels
    "ih": 0.95, "iy": 0.95, "eh": 0.95, "aa": 0.95, "ao": 0.95,
    "uh": 0.95, "ax": 0.80, "uw": 0.95, "er": 0.95,
    # diphthongs (slightly longer)
    "ey": 1.15, "ay": 1.15, "oy": 1.15, "ow": 1.15, "aw": 1.15,
    # stops (short)
    "p": 0.42, "b": 0.42, "t": 0.42, "d": 0.42, "k": 0.42, "g": 0.42,
    # fricatives / affricates
    "f": 0.52, "v": 0.52, "th": 0.52, "dh": 0.52, "s": 0.52, "z": 0.52,
    "sh": 0.55, "zh": 0.55, "h": 0.45, "ch": 0.58, "j": 0.58,
    # nasals / liquids / glides
    "m": 0.50, "n": 0.50, "ng": 0.50, "l": 0.55, "r": 0.55, "w": 0.62, "y": 0.62,
    # pause
    "sil": 0.55,
}

DEFAULT_CLASS_WEIGHT = 0.5
