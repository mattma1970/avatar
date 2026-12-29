import type * as THREE from "three";
import { ARKIT_SHAPES, neutralWeights } from "./arkitShapes";
import type { GazeConfig, GazeMode } from "./gaze";

/** Avatar lifecycle states driven by the agent UX (not the lip sync). */
export type AvatarState = "idle" | "listening" | "thinking" | "speaking";

/** A single face-animation sample. weights is a dense vector in ARKIT_SHAPES order. */
export interface FaceFrame {
  /** Milliseconds from the start of the utterance (audio clock is master). */
  tMs: number;
  weights: number[];
}

/**
 * THE SEAM. One interface, swappable implementations:
 *   - ARKitGLBAvatar        (photoreal, Three.js morph targets)
 *   - ProceduralTestAvatar  (zero-asset placeholder for pipeline testing)
 *   - (future) VRMAvatar    (manga fallback via three-vrm adapter)
 *
 * Implementations own everything character-specific: how weights map onto the
 * mesh, procedural blinks, idle head motion. They know NOTHING about TTS,
 * WebSocket transport, or where frames came from.
 */
export interface AvatarRenderer {
  /** Root object3D to add to the Three.js scene. */
  readonly object3D: THREE.Object3D;
  /** Load any async assets (GLB, etc.). Must resolve before first update(). */
  load(): Promise<void>;
  /** Provide the current target frame; pass null to decay toward neutral. */
  applyFrame(frame: FaceFrame | null): void;
  /** Drive posture/expression state (idle sway amplitude, listening tilt...). */
  setState(state: AvatarState): void;
  /**
   * Uniform visual scale (UI slider). Implementations must scale around the
   * head/eye anchor, NOT the world origin, or scaling would shove the head
   * out of the camera's frame.
   */
  setScale(scale: number): void;
  /**
   * Where the scene's ground disc belongs under this character right now
   * (world y + a radius scale), or null/undefined to keep the scene default.
   * Only full-body implementations provide it; re-read after setScale().
   */
  readonly groundY?: { y: number; scale: number } | null;
  /** Per-frame integration: smoothing, blinks, idle motion. Call from rAF. */
  update(dtSeconds: number, elapsedSeconds: number): void;
  /** Release GPU resources. */
  dispose(): void;
  /** Camera reference for the gaze layer (eye contact with the user).
   *  Optional: implementations without a gaze layer ignore it. */
  setCamera?(camera: THREE.Camera): void;
  /** Gaze configuration (auto eye contact + manual resting offsets). */
  setGazeConfig?(cfg: GazeConfig): void;
  /** Active gaze rig support, for UI hints (null = no gaze layer). */
  readonly gazeMode?: GazeMode | null;
  /** AVA-31: live speech loudness (RMS 0..1) for the conversational head
   *  layer. Optional; implementations without the layer ignore it. */
  setSpeechLoudnessProvider?(fn: () => number): void;
  /** AVA-31: the user produced speech (an interim recognizer result) —
   *  a beat for the listening affirmations. Optional. */
  onSpeechBeat?(): void;

  /** HUD diagnostic: the named body-animation phase (e.g. "gesture:ArmStretch",
   *  "settle:ArmStretch→Still"). Present on body-animated characters. */
  readonly bodyPhaseLabel?: string;
  /** HUD diagnostic: the conversational head layer's current action
   *  (AVA-31). Present on characters with the head layer. */
  readonly headPhaseLabel?: string;
}

/** Ensure a weight vector has the right length, padding/truncating safely. */
export function alignWeights(w: number[]): number[] {
  const out = neutralWeights();
  const n = Math.min(w.length, ARKIT_SHAPES.length);
  for (let i = 0; i < n; i++) {
    const x = w[i];
    out[i] = Number.isFinite(x) ? Math.min(Math.max(x, 0), 1) : 0;
  }
  return out;
}

/** Lerp between two dense weight vectors. */
export function lerpWeights(a: number[], b: number[], t: number): number[] {
  const out = new Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] + (b[i] - a[i]) * t;
  return out;
}
