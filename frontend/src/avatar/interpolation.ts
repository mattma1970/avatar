import { ARKIT_SHAPES } from "./arkitShapes";
import type { FaceFrame } from "./types";

/**
 * Face-frame sampling + interpolation.
 *
 * Frames arrive with absolute utterance timestamps (t_ms). The rAF loop asks
 * for the frame pair bracketing the current audio-clock time and lerps between
 * them, so animation is smooth even though the server emits ~30 fps.
 */
export interface Sampled {
  a: FaceFrame | null;
  b: FaceFrame | null;
  f: number; // 0..1 blend factor between a and b
}

/** Binary search for the frames bracketing `tMs`. `frames` must be sorted by tMs. */
export function sampleFrames(frames: FaceFrame[], tMs: number): Sampled {
  if (frames.length === 0) return { a: null, b: null, f: 0 };
  if (tMs <= frames[0].tMs) return { a: null, b: frames[0], f: 0 };
  const last = frames[frames.length - 1];
  if (tMs >= last.tMs) return { a: last, b: null, f: 0 };

  let lo = 0, hi = frames.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].tMs <= tMs) lo = mid; else hi = mid;
  }
  const a = frames[lo], b = frames[hi];
  const span = b.tMs - a.tMs;
  const f = span > 0 ? (tMs - a.tMs) / span : 0;
  return { a, b, f };
}

/** Lerp two frames' weight vectors (both index-aligned to ARKIT_SHAPES). */
export function lerpWeights(a: FaceFrame | null, b: FaceFrame | null, f: number): number[] | null {
  if (!a && !b) return null;
  if (!a) return b!.weights;
  if (!b) return a.weights;
  const n = Math.min(a.weights.length, b.weights.length, ARKIT_SHAPES.length);
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) out[i] = a.weights[i] + (b.weights[i] - a.weights[i]) * f;
  return out;
}
