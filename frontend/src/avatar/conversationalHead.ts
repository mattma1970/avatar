import * as THREE from "three";
import type { AvatarState } from "./types";

/**
 * Conversational head motion (AVA-31): small, speech-CORRELATED head
 * movement — the appearance of relation, not text-to-motion mapping.
 *
 *  - SPEAKING (driven by the player's live audio graph — RMS of what is
 *    audible, per frame):
 *      · slow irregular yaw/tilt drift (turns and tilts, ~2–4°) while the
 *        voice is audible — the pitch axis belongs to the actions, so drift
 *        can never stack onto one;
 *      · small ACTION pulses on loudness jumps — an RMS z-score against a
 *        rolling ~1.6 s baseline (the sensitivity is user-tunable: Nod
 *        trigger) — whose axis is drawn from the user's MIX weights: NOD
 *        (pitch dip), ROTATE (yaw turn) or LEAN (roll tilt), randomly
 *        left/right, amplitude proportional to a user-tunable ceiling
 *        (Action max) — with a user-tunable minimum gap (~0.4 s default)
 *        that GROWS with recent action density plus a hard rate cap
 *        (6 per 12 s), so the head never bobs even under constant emphasis;
 *        the pulse is EASED (smoothstep — zero slope at the endpoints; a
 *        linear ramp reads mechanical), its dip/recovery times are
 *        user-tunable, and a NOD dips with a small random left/right
 *        rotation (a fraction of its amplitude, ≤ 3°) so no two nods
 *        repeat in a single plane;
 *      · smooth settle back to the idle baseline during pauses ≥ ~0.3 s
 *        (sentence gaps read as silence; barge-in/cancel settles for free —
 *        audio stops, the envelope falls, the targets return to zero).
 *  - LISTENING: a small affirmation nod/tilt (2–4°) per interim recognizer
 *    result, throttled to ≥ 2 s (the Web Speech API exposes no user-audio
 *    stream, so beats — not amplitude — drive them; consumed only while
 *    the state is "listening").
 *
 * Writes are WORLD-SPACE ADDITIVE on the Head bone (a fraction on Neck),
 * exactly the gaze layer's convention (local' = inv(P)·q·P · local,
 * premultiplied), and rely on the same assumption gaze makes: the
 * AnimationMixer writes every animated bone ABSOLUTELY each frame, so
 * last frame's delta is discarded before this frame's is applied — no
 * accumulation, no un-set needed. The per-frame write order in
 * ARKitGLBAvatar.update is fixed: mixer → THIS LAYER → gaze — so gaze
 * measures the turned head and counter-rotates the eyes to hold contact
 * in the SAME frame: the head turns, the eyes hold, like a real person.
 *
 * Head-only rigs (no Head bone) skip the layer — speech motion on the
 * sway pivot would move the whole body. gain 0 / disabled → zero output
 * by construction (targets decay to zero, nothing is written).
 */

// Tuning (degrees, seconds; the "feel" knobs — emphasis thresholds get a
// final pass against real Kokoro audio in the judgment sitting).
const SILENCE_FLOOR = 0.015;  // RMS under this = silence (speech reads ~0.05–0.3)
const ENV_ATTACK = 25, ENV_RELEASE = 8; // envelope smoothing (per s): emphasis must show same-frame
const PAUSE_SETTLE = 0.3;     // s of silence before settling back to baseline
const BASELINE_N = 96;        // envelope samples in the rolling baseline (~1.6 s @ 60 fps)
const BASELINE_SKIP = 10;     // newest samples excluded — a spike must not raise its own bar
const EMPH_Z_RANGE = [0.1, 5] as const;
// …the sensitivity itself is user-tunable (Nod trigger, Gaze panel — how
// many standard-deviations-above-average a moment must be; lower = more
// nods, higher = fewer). The absolute jump below stays internal: it is the
// degenerate-silence guard, not a feel knob.
const DEF_EMPH_Z = 2.2;
const EMPH_ABS = 0.06;        // …and the absolute jump (degenerate-silence guard)
const NOD_WINDOW = 12, NOD_CAP = 6; // hard rate cap: nods per window
// Minimum seconds between emphasis nods — the user-facing anti-bob
// threshold (AVA-31 judgment: exposed as a Gaze-panel knob, persisted with
// GazeConfig). The adaptive growth (GAP_STEP) and the hard rate cap above
// stay internal: they keep even a very low gap from ever chaining into a
// bob under constant emphasis.
const DEF_NOD_GAP = 0.4;
const NOD_GAP_RANGE = [0.2, 6] as const;
const GAP_STEP = 0.25;        // …growing by this per recent nod — constant
                              // emphasis degrades to organic spacing, never a bob
// The nod's tunables (AVA-31 judgment feedback): the rotation CEILING in
// degrees (a loudness jump maps proportionally onto it — a barely-emphasized
// syllable nods a quarter of it, a strong one the full amount), and the
// dip/recovery times. All persisted with GazeConfig, rendered in the Gaze
// panel.
const DEF_NOD_MAX = 5;
const NOD_MAX_RANGE = [1, 8] as const;
const DEF_NOD_RISE = 0.16, DEF_NOD_FALL = 0.40;
const NOD_DIP_RANGE = [0.06, 0.5] as const;
const NOD_RECOVER_RANGE = [0.15, 1.2] as const;
// Each nod dips with a small randomly-chosen left/right rotation — a
// FRACTION of its amplitude, capped at 3 deg — so no two nods repeat in a
// single plane (AVA-31 judgment feedback).
const NOD_SIDE_MAX = 3;
const DRIFT_YAW = 3, DRIFT_TILT = 2.5;  // drift range (deg, at gain 1) — turns and
                                        // TILTS only; the pitch axis belongs to nods
const DRIFT_REPICK_MIN = 1.5, DRIFT_REPICK_MAX = 3.5;     // s between new drift targets
const DRIFT_RATE = 1.2;       // slow approach (per s): drift reads as life, not steering
const BEAT_GAP = 2;           // min s between listening affirmations
const BEAT_MIN = 2, BEAT_MAX = 4;
const NECK_FRACTION = 0.3;    // a little in the neck, most in the head
const COMPOSE_CAP = 5;        // per-axis composition bound at gain 1 (the
                              // spec's <=5 deg/axis — drift and a nod's side
                              // rotation SHARE the yaw axis; their sum must
                              // stay inside it at every gain)
const AXIS_CAP = 8;           // ABSOLUTE per-axis cap — no setting can exceed it

const rad = (deg: number) => deg * Math.PI / 180;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
/** Smoothstep: zero slope at both ends — the eased nod shape. A linear
 *  ramp reads mechanical; this accelerates in and decelerates out. */
const smooth = (x: number) => { const t = clamp(x, 0, 1); return t * t * (3 - 2 * t); };

/** The tunable speech-head settings (the AVA-31 slice of GazeConfig). */
export interface SpeechHeadConfig {
  enabled: boolean;
  /** Global magnitude multiplier (0–2; 0 ≡ off). */
  gain: number;
  /** Seconds for a nod to dip (lower = snappier). */
  nodDip: number;
  /** Seconds for the head to recover after a nod (lower = snappier). */
  nodRecover: number;
  /** Ceiling for the nod rotation, degrees. */
  nodMax: number;
  /** Minimum seconds between emphasis nods (the anti-bob threshold). */
  nodGap: number;
  /** Emphasis sensitivity: how many standard deviations above the rolling
   *  average a loudness moment must be to nod (lower = more nods). */
  nodTrigger: number;
  /** The action mix — raw shares (any non-negative numbers; normalized to
   *  sum 1 at use) of NOD / ROTATE / LEAN for emphasis and affirmation
   *  actions alike. */
  mixNod: number;
  mixRotate: number;
  mixLean: number;
}

export class ConversationalHead {
  private head: THREE.Object3D | null = null;
  private neck: THREE.Object3D | null = null;
  private enabled = true;
  private gain = 1;

  // clock + loudness envelope + rolling baseline
  private t = 0;
  private env = 0;
  private buf = new Float32Array(BASELINE_N);
  private bufLen = 0;
  private bufI = 0;
  private silenceFor = 1e9;

  // ---- one action pulse (emphasis + affirmations share it) -----------------
  // The axis is drawn from the user's mix weights; the amplitudes were
  // fixed at fire time (fireAction). One shape for everything.
  private pulseT = -1;     // -1 = no pulse live
  private pulsePitch = 0;  // amplitudes (deg, pre-gain): nod carries pitch
  private pulseYaw = 0;    // + its garnish; rotate is yaw; lean is roll
  private pulseRoll = 0;
  private lastAction = -1e9;
  // HUD diagnostics: the last action's axis + peak amplitude (persist past
  // the pulse so gaps are visible on the HUD line).
  private lastAxis: "nod" | "rotate" | "lean" = "nod";
  private lastPeak = 0;

  // the action mix (weights, normalized; nod-only until configured —
  // the app always passes the full GazeConfig triple)
  private mixNod = 1;
  private mixRot = 0;
  private mixLean = 0;
  // the raw shares as configured (for partial config updates)
  private mixRawNod = 100;
  private mixRawRot = 0;
  private mixRawLean = 0;

  // action tunables (AVA-31 judgment feedback)
  private nodRise = DEF_NOD_RISE; // dip time (s, user-tunable)
  private nodFall = DEF_NOD_FALL; // recovery time (s, user-tunable)
  private nodMax = DEF_NOD_MAX;   // rotation ceiling (deg, user-tunable)
  private nodGap = DEF_NOD_GAP;   // min s between actions (user-tunable)
  private emphZ = DEF_EMPH_Z;     // z-threshold: sensitivity (user-tunable)
  private nodTimes: number[] = [];

  // drift (current / target, degrees — yaw and tilt only; pitch is the
  // nods' axis, so drift can never stack onto a nod)
  private dYaw = 0; private dTilt = 0;
  private tYaw = 0; private tTilt = 0;
  private nextRepick = 0;

  // listening affirmations (queued by onSpeechBeat, consumed in update)
  private beatQueued = false;
  private lastBeat = -1e9;

  // last applied output (deg, post-gain, post-clamp) — diagnostics + smokes
  private outYaw = 0; private outPitch = 0; private outRoll = 0;

  // scratch (per-frame; no allocations)
  private q1 = new THREE.Quaternion();
  private q2 = new THREE.Quaternion();
  private q3 = new THREE.Quaternion();
  private e1 = new THREE.Euler();

  constructor(root: THREE.Object3D) {
    const byName = new Map<string, THREE.Object3D>();
    root.traverse((o) => { if (o.name) byName.set(o.name, o); });
    const find = (name: string): THREE.Object3D | null => {
      if (byName.has(name)) return byName.get(name)!;
      for (const [k, o] of byName) if (k.toLowerCase() === name.toLowerCase()) return o;
      return null;
    };
    this.head = find("Head");
    this.neck = find("Neck");
  }

  /** Whether this rig can carry the layer (a Head bone exists). */
  get active(): boolean { return !!this.head; }

  /** Last applied rotation (degrees, post-gain, post-clamp). */
  get lastOutput(): { yaw: number; pitch: number; roll: number } {
    return { yaw: this.outYaw, pitch: this.outPitch, roll: this.outRoll };
  }

  /** HUD diagnostic: the current/last head action + the loudness envelope.
   *  Shows what the layer is doing and how long since the last event —
   *  the gap-diagnosis line for sittings. */
  get headLabel(): string {
    if (this.pulseT >= 0) {
      return `${this.lastAxis} ${this.lastPeak.toFixed(1)}°`;
    }
    const since = this.t - this.lastAction;
    if (this.lastAction > -1e8 && since < 15) {
      return `${this.lastAxis} ${this.lastPeak.toFixed(1)}° · ${since.toFixed(1)}s ago`;
    }
    if (this.env > SILENCE_FLOOR) return `env ${this.env.toFixed(2)} · waiting`;
    return "—";
  }

  setConfig(cfg: Partial<SpeechHeadConfig>): void {
    if (cfg.enabled !== undefined) this.enabled = cfg.enabled;
    if (cfg.gain !== undefined) this.gain = clamp(cfg.gain, 0, 2);
    if (cfg.nodDip !== undefined) this.nodRise = clamp(cfg.nodDip, ...NOD_DIP_RANGE);
    if (cfg.nodRecover !== undefined) this.nodFall = clamp(cfg.nodRecover, ...NOD_RECOVER_RANGE);
    if (cfg.nodMax !== undefined) this.nodMax = clamp(cfg.nodMax, ...NOD_MAX_RANGE);
    if (cfg.nodGap !== undefined) this.nodGap = clamp(cfg.nodGap, ...NOD_GAP_RANGE);
    if (cfg.nodTrigger !== undefined) this.emphZ = clamp(cfg.nodTrigger, ...EMPH_Z_RANGE);
    if (cfg.mixNod !== undefined || cfg.mixRotate !== undefined || cfg.mixLean !== undefined) {
      // Any non-negative shares; normalized to weights that sum to 1 (the
      // user thinks in percentages — 70/15/15 or 1/1/2, same thing).
      const n = Math.max(0, cfg.mixNod ?? this.mixRawNod);
      const r = Math.max(0, cfg.mixRotate ?? this.mixRawRot);
      const l = Math.max(0, cfg.mixLean ?? this.mixRawLean);
      const sum = n + r + l;
      if (sum > 0) {
        this.mixNod = n / sum; this.mixRot = r / sum; this.mixLean = l / sum;
        this.mixRawNod = n; this.mixRawRot = r; this.mixRawLean = l;
      }
    }
  }

  /** The user produced speech (an interim recognizer result arrived).
   *  Consumed by the next update; affirmations fire only while the avatar
   *  state is "listening", throttled to BEAT_GAP. */
  onSpeechBeat(): void {
    this.beatQueued = true;
  }

  /** One frame. loudness: RMS (0..~1) of what is audible right now. */
  update(dt: number, loudness: number, state: AvatarState): void {
    this.t += dt;
    if (!this.head) return;

    // ---- loudness envelope: fast attack, slower release --------------------
    const k = 1 - Math.exp(-dt * (loudness > this.env ? ENV_ATTACK : ENV_RELEASE));
    this.env += (loudness - this.env) * k;
    const speaking = this.env > SILENCE_FLOOR;
    this.silenceFor = speaking ? 0 : this.silenceFor + dt;
    const live = speaking && this.silenceFor < PAUSE_SETTLE;

    // ---- rolling baseline over the OLDER samples ---------------------------
    // (the newest BASELINE_SKIP are excluded so a spike cannot raise the
    // bar it is measured against; ring order is irrelevant to mean/std)
    this.buf[this.bufI] = this.env;
    this.bufI = (this.bufI + 1) % BASELINE_N;
    this.bufLen = Math.min(this.bufLen + 1, BASELINE_N);
    let mean = 0, n = 0;
    const oldest = this.bufLen < BASELINE_N ? 0 : this.bufI;
    const count = Math.max(0, this.bufLen - BASELINE_SKIP);
    for (let j = 0; j < count; j++) { mean += this.buf[(oldest + j) % BASELINE_N]; n++; }
    mean /= Math.max(n, 1);
    let varSum = 0;
    for (let j = 0; j < count; j++) {
      const v = this.buf[(oldest + j) % BASELINE_N] - mean;
      varSum += v * v;
    }
    const std = Math.sqrt(varSum / Math.max(n, 1));

    // ---- emphasis action: a loudness jump over the baseline ------------------
    if (this.enabled && this.gain > 0 && live) {
      const z = (this.env - mean) / Math.max(std, 0.01);
      const recent = this.nodTimes.filter((tt) => this.t - tt < NOD_WINDOW).length;
      // The gap GROWS with recent action density: sustained loudness decays
      // into sparse, organic actions instead of chaining into a bob. The
      // base gap is the user's knob (Nod gap, Gaze panel).
      const gap = this.nodGap + GAP_STEP * recent;
      if (z > this.emphZ && this.env - mean > EMPH_ABS
          && this.t - this.lastAction >= gap && recent < NOD_CAP) {
        this.lastAction = this.t;
        this.nodTimes.push(this.t);
        if (this.nodTimes.length > 32) this.nodTimes.shift();
        // The loudness jump maps proportionally onto the user-tunable
        // ceiling: a barely-emphasized syllable acts at 40% of it, a
        // strong one the full amount. (AVA-31 sitting: the old 25% floor
        // produced ~1.25° actions at the default max — invisible; 40%
        // keeps even the weakest emphasis clearly visible at 2°.)
        const zf = clamp((z - this.emphZ) / 3.5, 0, 1);
        this.fireAction(this.nodMax * (0.40 + 0.60 * zf));
      }
    }

    // ---- drift: slow irregular wander while the voice is live --------------
    if (this.enabled && this.gain > 0 && live) {
      if (this.t >= this.nextRepick) {
        this.nextRepick = this.t + DRIFT_REPICK_MIN
          + Math.random() * (DRIFT_REPICK_MAX - DRIFT_REPICK_MIN);
        this.tYaw = (Math.random() * 2 - 1) * DRIFT_YAW;
        this.tTilt = (Math.random() * 2 - 1) * DRIFT_TILT;
      }
    } else {
      // pauses / silence / disabled: everything eases back to zero
      this.tYaw = 0; this.tTilt = 0;
      this.nextRepick = this.t + 0.5;
    }
    const dr = 1 - Math.exp(-dt * DRIFT_RATE);
    this.dYaw += (this.tYaw - this.dYaw) * dr;
    this.dTilt += (this.tTilt - this.dTilt) * dr;

    // ---- listening affirmation (queued beat, listening state only) ---------
    if (this.beatQueued) {
      this.beatQueued = false;
      if (this.enabled && this.gain > 0 && state === "listening"
          && this.t - this.lastBeat >= BEAT_GAP) {
        this.lastBeat = this.t;
        this.fireAction((BEAT_MIN + Math.random() * (BEAT_MAX - BEAT_MIN))
          * (this.nodMax / DEF_NOD_MAX));
      }
    }

    // ---- one action pulse, EASED (smoothstep — zero slope at each
    // phase's endpoints): the action accelerates in, eases to its peak and
    // eases back out. A linear ramp reads mechanical. The axis was chosen
    // at fire time (fireAction); emphasis and affirmations share this.
    let pulsePitch = 0, pulseYaw = 0, pulseRoll = 0;
    if (this.pulseT >= 0) {
      this.pulseT += dt;
      if (this.pulseT >= this.nodRise + this.nodFall) this.pulseT = -1;
      else {
        const s = this.pulseT < this.nodRise
          ? smooth(this.pulseT / this.nodRise)
          : 1 - smooth((this.pulseT - this.nodRise) / this.nodFall);
        pulsePitch = this.pulsePitch * s;
        pulseYaw = this.pulseYaw * s;
        pulseRoll = this.pulseRoll * s;
      }
    }

    // ---- compose, clamp, write ----------------------------------------------
    if (!this.enabled || this.gain <= 0) {
      this.outYaw = 0; this.outPitch = 0; this.outRoll = 0;
      return; // nothing is written; the next mixer write resets the bone
    }
    // Compose, clamp, write. The per-axis bound is gain-proportional (the
    // spec's <=5 deg/axis at gain 1, so drift + a nod's side rotation can
    // never exceed the composition bound) with AXIS_CAP as the absolute
    // ceiling no setting can pass.
    const axisCap = Math.min(AXIS_CAP, COMPOSE_CAP * this.gain);
    this.outYaw = clamp((this.dYaw + pulseYaw) * this.gain, -axisCap, axisCap);
    this.outPitch = clamp(pulsePitch * this.gain, -axisCap, axisCap);
    this.outRoll = clamp((this.dTilt + pulseRoll) * this.gain, -axisCap, axisCap);
    this.applyWorldAdditive(this.head, this.outYaw, this.outPitch, this.outRoll);
    if (this.neck) {
      this.applyWorldAdditive(
        this.neck, this.outYaw * NECK_FRACTION,
        this.outPitch * NECK_FRACTION, this.outRoll * NECK_FRACTION);
    }
  }

  /** Fire ONE head action: the axis is drawn from the user's mix weights
   *  (nod = pitch, rotate = yaw turn, lean = roll tilt), the amplitude was
   *  computed by the caller from the loudness jump, the left/right sign is
   *  random, and a NOD keeps its small random side garnish — the
   *  anti-single-plane touch. Emphasis and affirmations share this. */
  private fireAction(amp: number): void {
    const r = Math.random() * (this.mixNod + this.mixRot + this.mixLean);
    const side = Math.random() < 0.5 ? -1 : 1;
    this.pulseT = 0;
    this.pulsePitch = 0; this.pulseYaw = 0; this.pulseRoll = 0;
    if (r < this.mixNod) {
      this.pulsePitch = -amp;
      this.pulseYaw = side * Math.min(amp * (0.4 + Math.random() * 0.35), NOD_SIDE_MAX);
      this.lastAxis = "nod";
    } else if (r < this.mixNod + this.mixRot) {
      this.pulseYaw = side * amp;
      this.lastAxis = "rotate";
    } else {
      this.pulseRoll = side * amp;
      this.lastAxis = "lean";
    }
    this.lastPeak = amp;
  }

  /** Rotate a bone in WORLD space, additively over whatever the mixer wrote
   *  (the gaze layer's convention): local' = inv(P)·q·P · local.
   *  NB: Euler X is NEGATED — positive-x pitches +Z down, while "up" is
   *  our positive pitch. Roll rides Z (head-tilt). */
  private applyWorldAdditive(bone: THREE.Object3D, yawDeg: number, pitchDeg: number, rollDeg: number): void {
    if (yawDeg === 0 && pitchDeg === 0 && rollDeg === 0) return;
    const q = this.q2.setFromEuler(this.e1.set(-rad(pitchDeg), rad(yawDeg), rad(rollDeg), "YXZ"));
    const parent = bone.parent;
    if (!parent) { bone.quaternion.premultiply(q); return; }
    const pq = parent.getWorldQuaternion(this.q3);
    this.q1.copy(pq).invert().multiply(q).multiply(pq); // inv(P)·q·P (pq never mutated)
    bone.quaternion.premultiply(this.q1);
  }
}
