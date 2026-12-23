// Canonical ARKit blendshape list (Apple ARFaceAnchor.BlendShapeLocation, 52).
// MUST stay in sync with backend/app/arkit.py — the backend sends the shape
// order in the "begin" message; this is the compile-time copy used for typing
// and for the procedural/placeholder avatar.

export const ARKIT_SHAPES = [
  // Eyes (14)
  "eyeBlinkLeft", "eyeBlinkRight",
  "eyeLookDownLeft", "eyeLookDownRight",
  "eyeLookInLeft", "eyeLookInRight",
  "eyeLookOutLeft", "eyeLookOutRight",
  "eyeLookUpLeft", "eyeLookUpRight",
  "eyeSquintLeft", "eyeSquintRight",
  "eyeWideLeft", "eyeWideRight",
  // Brows (5)
  "browDownLeft", "browDownRight", "browInnerUp",
  "browOuterUpLeft", "browOuterUpRight",
  // Nose (2)
  "noseSneerLeft", "noseSneerRight",
  // Cheeks (3)
  "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
  // Mouth and Jaw (27)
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
  // Tongue (1)
  "tongueOut",
] as const;

export type ArkitShape = (typeof ARKIT_SHAPES)[number];

export const SHAPE_COUNT = ARKIT_SHAPES.length;

// Convenience: index of a shape, -1 if unknown.
export function shapeIndex(name: string): number {
  return (ARKIT_SHAPES as readonly string[]).indexOf(name);
}

export function neutralWeights(): number[] {
  return new Array(SHAPE_COUNT).fill(0);
}
