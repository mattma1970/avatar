"""Canonical ARKit blendshape list (Apple ARFaceAnchor.BlendShapeLocation, 52 shapes).

This is the NEUTRAL protocol vocabulary. Both the face-signal sources (rule-based,
Audio2Face-3D bridge) and the browser renderers speak in these names. Keeping this
list in one place is what makes characters and animation sources swappable.

Order here is stable and is used to build compact weight vectors on the wire.
"""

from __future__ import annotations

# 52 ARKit blendshapes grouped by region (matches Apple's documentation grouping).
ARKIT_SHAPES: list[str] = [
    # Eyes (14)
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    # Brows (5)
    "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight",
    # Nose (2)
    "noseSneerLeft", "noseSneerRight",
    # Cheeks (3)
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    # Mouth and Jaw (27)
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker",
    "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight",
    "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight",
    "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    # Tongue (1)
    "tongueOut",
]

assert len(ARKIT_SHAPES) == 52, f"expected 52 ARKit shapes, got {len(ARKIT_SHAPES)}"

# Fast name -> index lookup for compact weight vectors.
ARKIT_INDEX: dict[str, int] = {name: i for i, name in enumerate(ARKIT_SHAPES)}

# Shapes a simple cartoon/placeholder character realistically needs.
MINIMAL_SHAPE_SET: list[str] = ["jawOpen", "mouthSmileLeft", "mouthSmileRight",
                                 "eyeBlinkLeft", "eyeBlinkRight", "browInnerUp"]


def weights_to_vector(weights: dict[str, float]) -> list[float]:
    """Convert a sparse {shape: weight} dict to a dense 52-length vector (0..1)."""
    vec = [0.0] * len(ARKIT_SHAPES)
    for name, w in weights.items():
        idx = ARKIT_INDEX.get(name)
        if idx is not None:
            vec[idx] = max(0.0, min(1.0, float(w)))
    return vec


def vector_to_weights(vec: list[float]) -> dict[str, float]:
    """Inverse of weights_to_vector (drops near-zero entries)."""
    return {name: float(vec[i]) for i, name in enumerate(ARKIT_SHAPES) if i < len(vec) and vec[i] > 1e-4}
