import * as THREE from "three";
import type { AvatarState } from "./types";

/**
 * Gaze layer: makes the character look AT the camera (the user) instead of
 * wherever the body clips happen to point. RPM idle clips bake a distant,
 * slightly-up gaze (measured on Matt's "Still": +3.5° pitch, -3.2° yaw at
 * loop mid) — this layer corrects it live, every frame, on top of whatever
 * the AnimationMixer wrote:
 *
 *   - EYES carry the correction (clamped ±28° yaw / ±22° pitch from the
 *     clip's authored gaze) — fast, precise, reads as intent.
 *   - HEAD follows ~35% of the error (±14°/±10°) — a fully head-locked
 *     stare reads robotic; eyes lead, head trails, like a real person.
 *   - Manual resting offsets (head + eyes, degrees) apply UNDER the auto
 *     layer: art-direct the resting posture and the eyes still find the
 *     camera on top of it. With auto off they're the whole correction.
 *   - Micro-life (auto only): slow wander + occasional saccades; while
 *     speaking, brief glance-aways; while thinking, a steady look away
 *     from the camera (matches the Distracted/NailIdle clips).
 *
 * Rig support is probed, not assumed:
 *   bones     — eye bones (+ head bone): geometric rotation (RPM path)
 *   eyesOnly  — eye bones but no head bone: eyes rotate; head offset goes
 *               to the avatar's sway pivot
 *   morphs    — no eye bones, ARKit eyeLook* shapes drive the gaze;
 *               head offset to the pivot (head-only assets, e.g. arkit52)
 *   pivot     — neither: manual head offset only, via the pivot
 *
 * Eye forward axes are CALIBRATED at bind pose: the eye-local axis whose
 * bind world direction best matches the head's bind forward (verified +Z
 * on RPM; robust to other conventions). Corrections are world-space
 * additive (local' = inv(parentWorld) * q_world * parentWorld * local),
 * recomputed from the mixer's fresh values each frame — no drift, and the
 * gaze stays locked through sway, gestures and camera pans.
 */

export interface GazeConfig {
  /** Auto eye contact with the camera. */
  auto: boolean;
  /** Manual resting offsets, degrees. */
  headYaw: number;
  headPitch: number;
  eyeYaw: number;
  eyePitch: number;
  /** AVA-31: conversational head motion — speech-driven nods/drift while
   *  the avatar talks, affirmation nods while the user talks (Head/Neck
   *  bones, additive world-space; head-only rigs skip it). */
  speechHead: boolean;
  /** AVA-31: magnitude multiplier for the speech head motion (0–2; 1 = the
   *  spec magnitudes; 0 ≡ off). An absolute per-axis cap in the layer
   *  bounds every setting regardless of this value. */
  speechGain: number;
  /** AVA-31: seconds for a nod to dip (lower = snappier; default 0.16). */
  speechNodDip: number;
  /** AVA-31: seconds for the head to recover after a nod (lower =
   *  snappier; default 0.40). */
  speechNodRecover: number;
  /** AVA-31: ceiling for the nod rotation, degrees (default 5; a strong
   *  emphasis nods the full amount, a weak one a fraction of it). */
  speechNodMax: number;
  /** AVA-31: minimum seconds between emphasis nods — the anti-bob
   *  threshold (default 0.4; raise to nod less often). */
  speechNodGap: number;
  /** AVA-31: emphasis sensitivity — how many standard deviations above
   *  the rolling average a loudness moment must be to nod (default 2.2;
   *  lower = more nods, higher = fewer). */
  speechNodTrigger: number;
  /** AVA-31: the action mix — raw shares of NOD / ROTATE / LEAN for
   *  emphasis and affirmation actions (any non-negative numbers,
   *  normalized to 100% at use; defaults 70 / 15 / 15). */
  speechMixNod: number;
  speechMixRotate: number;
  speechMixLean: number;
}

export const DEFAULT_GAZE: GazeConfig = {
  auto: true, headYaw: 0, headPitch: 0, eyeYaw: 0, eyePitch: 0,
  speechHead: true, speechGain: 1, speechNodDip: 0.16, speechNodRecover: 0.4,
  speechNodMax: 5, speechNodGap: 0.4, speechNodTrigger: 2.2,
  speechMixNod: 70, speechMixRotate: 15, speechMixLean: 15,
};

/** ARKit gaze morphs (the fallback path — e.g. arkit52.glb has no bones). */
export const GAZE_SHAPES = [
  "eyeLookUpLeft", "eyeLookUpRight", "eyeLookDownLeft", "eyeLookDownRight",
  "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
] as const;

const rad = (deg: number) => deg * Math.PI / 180;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const wrap180 = (a: number) => ((a + 180) % 360 + 360) % 360 - 180;

// Tuning (degrees; the "feel" knobs).
const HEAD_GAIN = 0.35;       // fraction of the gaze error the head takes
const HEAD_YAW_MAX = 14, HEAD_PITCH_MAX = 10;
// Eye clamps tightened (AVA-31 sitting: 28°/22° pushed the iris to the
// socket extremity on glance-aways and the thinking transition; 20°/16°
// keeps motion lively but inside a comfortable visual range).
const EYE_YAW_MAX = 20, EYE_PITCH_MAX = 16;
const MORPH_RANGE_DEG = 20;   // assumed eyeLook weight-1.0 angle (rig-dependent)
// Thinking look-away reduced (AVA-31 sitting: 34° + a step change made the
// eyes SLAM to their clamp on the listening→thinking transition — a hard
// glance to the socket extremity; 24° + the thinkBlend easing below keeps
// the look-away clear but never extreme).
const THINK_YAW = 24, THINK_PITCH = -8;
const HEAD_GAZE_RATE = 4;     // smooth camera correction over ~250 ms; clips move the eyes
const THINK_RATE = 4;         // ease the thinking look-away in/out (~250 ms)

export type GazeMode = "bones" | "eyesOnly" | "morphs" | "pivot";

export class GazeController {
  readonly mode: GazeMode;
  private cfg: GazeConfig = { ...DEFAULT_GAZE };
  private camera: THREE.Camera | null = null;
  private anchor: THREE.Object3D | null = null; // morph/pivot gaze origin

  private eyeL: THREE.Object3D | null = null;
  private eyeR: THREE.Object3D | null = null;
  private head: THREE.Object3D | null = null;
  private headAutoYaw = 0;
  private headAutoPitch = 0;
  // Thinking look-away blend (AVA-31 sitting: 0 = not thinking, 1 = fully
  // looking away — EASED so the eyes never slam to their clamp on the
  // state transition; they drift away and back naturally).
  private thinkBlend = 0;
  private fwdL = new THREE.Vector3(0, 0, 1);
  private fwdR = new THREE.Vector3(0, 0, 1);

  // Micro-life state.
  private phase1 = Math.random() * Math.PI * 2;
  private phase2 = Math.random() * Math.PI * 2;
  private sacNext = 2 + Math.random() * 3;
  private sacHold = 0;
  private sYaw = 0; private sPitch = 0;   // current saccade offset (deg)
  private tYaw = 0; private tPitch = 0;   // saccade target (deg)
  private wYaw = 0; private wPitch = 0;   // slow wander (deg)

  // Outputs for the fallback paths (read by the avatar each frame).
  private morphs: Record<string, number> = {};
  private pivotYaw = 0; private pivotPitch = 0; // radians, added to the sway

  // Scratch (allocated once; update runs per frame).
  private vPos = new THREE.Vector3();
  private vDir = new THREE.Vector3();
  private vCam = new THREE.Vector3();
  private q1 = new THREE.Quaternion();
  private q2 = new THREE.Quaternion();
  private q3 = new THREE.Quaternion(); // parent world — must NOT alias q1/q2
  private e1 = new THREE.Euler();

  constructor(root: THREE.Object3D, morphShapes: Iterable<string>) {
    const byName = new Map<string, THREE.Object3D>();
    root.traverse((o) => { if (o.name) byName.set(o.name, o); });
    const find = (...names: string[]): THREE.Object3D | null => {
      for (const n of names) if (byName.has(n)) return byName.get(n)!;
      for (const [k, o] of byName)
        if (names.some((n) => k.toLowerCase() === n.toLowerCase())) return o;
      return null;
    };
    this.eyeL = find("LeftEye", "EyeLeft", "eye_L");
    this.eyeR = find("RightEye", "EyeRight", "eye_R");
    this.head = find("Head", "head");

    const shapes = new Set(morphShapes);
    const hasGazeShapes = GAZE_SHAPES.some((s) => shapes.has(s));

    if (this.eyeL && this.eyeR) {
      this.mode = this.head ? "bones" : "eyesOnly";
      this.calibrateAxes();
    } else if (hasGazeShapes) {
      this.mode = "morphs";
    } else {
      this.mode = "pivot";
    }
  }

  /** Bind-pose calibration: which local axis of each eye is "forward".
   *  Call before the first AnimationMixer update (bones still at bind). */
  private calibrateAxes(): void {
    this.eyeL!.parent?.updateWorldMatrix(true, true) ?? this.eyeL!.updateWorldMatrix(true, true);
    const headFwd = this.head
      ? new THREE.Vector3(0, 0, 1).applyQuaternion(this.head.getWorldQuaternion(new THREE.Quaternion()))
      : new THREE.Vector3(0, 0, 1);
    const axes = [
      new THREE.Vector3(1, 0, 0), new THREE.Vector3(-1, 0, 0),
      new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, -1, 0),
      new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, -1),
    ];
    const calibrate = (eye: THREE.Object3D, out: THREE.Vector3): void => {
      const q = eye.getWorldQuaternion(new THREE.Quaternion());
      let best = -2;
      for (const axis of axes) {
        const d = axis.clone().applyQuaternion(q).dot(headFwd);
        if (d > best) { best = d; out.copy(axis); }
      }
    };
    calibrate(this.eyeL!, this.fwdL);
    calibrate(this.eyeR!, this.fwdR);
  }

  setCamera(camera: THREE.Camera | null): void { this.camera = camera; }
  /** Gaze origin for morph/pivot mode (the avatar's head anchor). */
  setEyeAnchor(anchor: THREE.Object3D): void { this.anchor = anchor; }
  setConfig(cfg: GazeConfig): void { this.cfg = { ...cfg }; }

  /** Sway-pivot additions (radians) — the avatar adds these to its idle sway
   *  whenever the rig has no head bone. */
  get pivotOffsets(): { yaw: number; pitch: number } {
    return { yaw: this.pivotYaw, pitch: this.pivotPitch };
  }

  /** Additive weight for an ARKit eyeLook shape (morph mode; else 0). */
  morphWeight(shape: string): number { return this.morphs[shape] ?? 0; }

  update(dt: number, elapsed: number, state: AvatarState): void {
    // Ease the thinking look-away in/out (AVA-31 sitting: the step change
    // made the eyes slam to their clamp on listening→thinking).
    const targetThink = state === "thinking" ? 1 : 0;
    this.thinkBlend += (targetThink - this.thinkBlend) * (1 - Math.exp(-dt * THINK_RATE));
    this.updateMicroLife(dt, elapsed, state);
    if (this.mode === "bones" || this.mode === "eyesOnly") this.updateBones(dt, state);
    else this.updateFallback(state);
  }

  // ---- micro-life: wander + saccades/glances --------------------------------
  private updateMicroLife(dt: number, elapsed: number, state: AvatarState): void {
    const wAmp = state === "thinking" ? 3 : state === "speaking" ? 1 : 2;
    this.wYaw = wAmp * (Math.sin(elapsed * 0.21 + this.phase1) * 0.6
      + Math.sin(elapsed * 0.47 + this.phase2) * 0.4);
    this.wPitch = wAmp * 0.6 * Math.sin(elapsed * 0.13 + this.phase2);

    if (state === "thinking") {
      // steady distant look — no saccades while thinking
      this.sacNext = 2; this.sacHold = 0;
      this.tYaw = 0; this.tPitch = 0; this.sYaw = 0; this.sPitch = 0;
      return;
    }
    this.sacNext -= dt;
    if (this.sacHold > 0) {
      this.sacHold -= dt;
      if (this.sacHold <= 0) { this.tYaw = 0; this.tPitch = 0; }
    } else if (this.sacNext <= 0) {
      // small saccade normally; occasional glance-away while speaking
      const glance = state === "speaking" && Math.random() < 0.25;
      if (glance) {
        // Glance-aways softened (AVA-31 sitting: 10-20° yaw combined with
        // the camera-error correction routinely hit the 28° clamp — the
        // iris at the socket extremity; 6-12° stays lively but comfortable).
        const side = Math.random() < 0.5 ? -1 : 1;
        this.tYaw = side * (6 + Math.random() * 6);
        this.tPitch = -4 + Math.random() * 5;
        this.sacHold = 0.5 + Math.random() * 0.4;
        this.sacNext = 4 + Math.random() * 5;
      } else {
        this.tYaw = (Math.random() - 0.5) * 8;
        this.tPitch = (Math.random() - 0.5) * 4;
        this.sacHold = 0.15 + Math.random() * 0.3;
        this.sacNext = 2 + Math.random() * 3;
      }
    }
    // eyes snap fast (real saccades take ~ms; 25/s reads crisp on screen)
    const k = 1 - Math.exp(-dt * 25);
    this.sYaw += (this.tYaw - this.sYaw) * k;
    this.sPitch += (this.tPitch - this.sPitch) * k;
  }

  // ---- bone path --------------------------------------------------------------
  private updateBones(dt: number, _state: AvatarState): void {
    const auto = this.cfg.auto && !!this.camera;
    const eyeR = this.eyeR!;
    const eyeL = this.eyeL!;
    // (A rig WITH a head bone takes its manual head offset on that bone; the
    // pivot offsets below stay zero so the avatar never applies them twice.)
    this.pivotYaw = 0;
    this.pivotPitch = 0;

    // Current gaze: eye midpoint + right-eye direction (both eyes share the
    // gaze; the additive below writes the same world rotation to both).
    const pos = eyeR.getWorldPosition(this.vPos).add(eyeL.getWorldPosition(this.vDir))
      .multiplyScalar(0.5);
    let curYaw = this.gazeAngles(eyeR, this.fwdR).yaw;
    let curPitch = this.gazeAngles(eyeR, this.fwdR).pitch;

    // Desired gaze angles (camera + state shaping). The thinking look-away
    // is BLENDED (eased over ~250 ms) so the eyes drift away naturally
    // instead of slamming to their clamp on the state transition.
    let dYaw = 0; let dPitch = 0;
    if (auto) {
      const toCam = this.camera!.getWorldPosition(this.vCam).sub(pos).normalize();
      dYaw = Math.atan2(toCam.x, toCam.z) * 180 / Math.PI;
      dPitch = Math.asin(clamp(toCam.y, -1, 1)) * 180 / Math.PI;
      if (this.thinkBlend > 0.01) {
        dYaw = wrap180(dYaw + THINK_YAW * this.thinkBlend);
        dPitch += THINK_PITCH * this.thinkBlend;
      }
    }

    // HEAD: manual resting offset + a fraction of the (auto) error.
    const errYaw = auto ? wrap180(dYaw - curYaw) : 0;
    const errPitch = auto ? dPitch - curPitch : 0;
    if (this.head) {
      // Body clips can change their authored eye direction abruptly at a
      // gesture/idle handoff. Applying the full camera error as a head
      // rotation in one frame makes the gaze layer visibly counter-steer
      // the clip, even when the underlying head track is continuous. Smooth
      // just the automatic component; manual offsets remain immediate.
      const rate = 1 - Math.exp(-HEAD_GAZE_RATE * dt);
      const targetYaw = auto ? HEAD_GAIN * errYaw : 0;
      const targetPitch = auto ? HEAD_GAIN * errPitch : 0;
      this.headAutoYaw += (targetYaw - this.headAutoYaw) * rate;
      this.headAutoPitch += (targetPitch - this.headAutoPitch) * rate;
      const hYaw = clamp(this.cfg.headYaw + this.headAutoYaw, -HEAD_YAW_MAX, HEAD_YAW_MAX);
      const hPitch = clamp(this.cfg.headPitch + this.headAutoPitch, -HEAD_PITCH_MAX, HEAD_PITCH_MAX);
      this.applyWorldAdditive(this.head, hYaw, hPitch);
    } else {
      // No head bone: manual head offset + auto fraction go to the pivot.
      this.pivotYaw = rad(clamp(this.cfg.headYaw + HEAD_GAIN * errYaw, -HEAD_YAW_MAX, HEAD_YAW_MAX));
      this.pivotPitch = rad(clamp(this.cfg.headPitch + HEAD_GAIN * errPitch, -HEAD_PITCH_MAX, HEAD_PITCH_MAX));
    }

    // EYES: recompute against the (possibly moved) head, then correct.
    // Manual eye offsets + micro-life land here — the head must not jitter
    // with saccades, so they ride the eyes only.
    const after = this.gazeAngles(eyeR, this.fwdR);
    curYaw = after.yaw; curPitch = after.pitch;
    const errYaw2 = auto ? wrap180(dYaw - curYaw) : 0;
    const errPitch2 = auto ? dPitch - curPitch : 0;
    const eYaw = clamp(
      errYaw2 + this.cfg.eyeYaw + (auto ? this.wYaw + this.sYaw : 0),
      -EYE_YAW_MAX, EYE_YAW_MAX);
    const ePitch = clamp(
      errPitch2 + this.cfg.eyePitch + (auto ? this.wPitch + this.sPitch : 0),
      -EYE_PITCH_MAX, EYE_PITCH_MAX);
    this.applyWorldAdditive(eyeL, eYaw, ePitch);
    this.applyWorldAdditive(eyeR, eYaw, ePitch);
  }

  /** World yaw/pitch (degrees) of an eye's forward axis. */
  private gazeAngles(eye: THREE.Object3D, fwd: THREE.Vector3): { yaw: number; pitch: number } {
    const dir = this.vDir.copy(fwd).applyQuaternion(eye.getWorldQuaternion(this.q1));
    return {
      yaw: Math.atan2(dir.x, dir.z) * 180 / Math.PI,
      pitch: Math.asin(clamp(dir.y, -1, 1)) * 180 / Math.PI,
    };
  }

  /** Rotate a bone in WORLD space, additively over whatever the mixer wrote:
   *  local' = inv(parentWorld) * q_world * parentWorld * local.
   *  NB: q's Euler X is NEGATED — a positive-x Euler pitches the +Z forward
   *  DOWN, while our pitch convention is "up = positive". */
  private applyWorldAdditive(bone: THREE.Object3D, yawDeg: number, pitchDeg: number): void {
    if (yawDeg === 0 && pitchDeg === 0) return;
    const q = this.q2.setFromEuler(this.e1.set(-rad(pitchDeg), rad(yawDeg), 0, "YXZ"));
    const parent = bone.parent;
    if (!parent) { bone.quaternion.premultiply(q); return; }
    const pq = parent.getWorldQuaternion(this.q3);
    this.q1.copy(pq).invert().multiply(q).multiply(pq); // inv(P)*q*P (pq never mutated)
    bone.quaternion.premultiply(this.q1);
  }

  // ---- morph/pivot fallback (no eye bones) -------------------------------------
  private updateFallback(_state: AvatarState): void {
    const auto = this.cfg.auto && !!this.camera && !!this.anchor;
    this.morphs = {};
    this.pivotYaw = rad(this.cfg.headYaw);
    this.pivotPitch = rad(this.cfg.headPitch);
    if (!auto) return;

    // Gaze origin: the avatar's head anchor. Head-only assets look where the
    // head points; the pivot's tiny sway self-corrects on the next frame.
    const pos = this.anchor!.getWorldPosition(this.vPos);
    const toCam = this.camera!.getWorldPosition(this.vCam).sub(pos).normalize();
    let dYaw = Math.atan2(toCam.x, toCam.z) * 180 / Math.PI;
    let dPitch = Math.asin(clamp(toCam.y, -1, 1)) * 180 / Math.PI;
    if (this.thinkBlend > 0.01) {
      dYaw = wrap180(dYaw + THINK_YAW * this.thinkBlend);
      dPitch += THINK_PITCH * this.thinkBlend;
    }

    // Head (pivot) takes its fraction; the eyes take the rest as morphs.
    this.pivotYaw += rad(clamp(HEAD_GAIN * dYaw, -HEAD_YAW_MAX, HEAD_YAW_MAX));
    this.pivotPitch += rad(clamp(HEAD_GAIN * dPitch, -HEAD_PITCH_MAX, HEAD_PITCH_MAX));

    const lookYaw = clamp(
      (1 - HEAD_GAIN) * dYaw + this.cfg.eyeYaw + this.wYaw + this.sYaw,
      -EYE_YAW_MAX, EYE_YAW_MAX);
    const lookPitch = clamp(
      (1 - HEAD_GAIN) * dPitch + this.cfg.eyePitch + this.wPitch + this.sPitch,
      -EYE_PITCH_MAX, EYE_PITCH_MAX);

    if (this.mode === "morphs") {
      // +X is the character's LEFT (Y-up, Z-forward): left eye Out, right eye In.
      const wx = clamp(Math.abs(lookYaw) / MORPH_RANGE_DEG, 0, 1);
      const wy = clamp(Math.abs(lookPitch) / MORPH_RANGE_DEG, 0, 1);
      if (lookYaw > 0) { this.morphs.eyeLookOutLeft = wx; this.morphs.eyeLookInRight = wx; }
      else if (lookYaw < 0) { this.morphs.eyeLookInLeft = wx; this.morphs.eyeLookOutRight = wx; }
      if (lookPitch > 0) { this.morphs.eyeLookUpLeft = wy; this.morphs.eyeLookUpRight = wy; }
      else if (lookPitch < 0) { this.morphs.eyeLookDownLeft = wy; this.morphs.eyeLookDownRight = wy; }
    }
  }
}
