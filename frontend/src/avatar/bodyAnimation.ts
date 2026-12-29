import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/examples/jsm/loaders/DRACOLoader.js";
import type { AvatarState } from "./types";

/**
 * Whole-body animation for full-body characters (Ready Player Me-style
 * exports ship a sibling *Animations.glb with skeletal clips: Matt has
 * Still/Distracted/Texting/Swipe/ArmStretch/NeckStretch, AfroMale has
 * Still/HeadNod/DwarfIdle/Sitting/...). The clips ride the SAME Armature
 * bone names as the character GLBs, so they retarget by name through a
 * THREE.AnimationMixer bound to the character's scene root.
 *
 * State machine (driven by AvatarRenderer.setState, i.e. the agent UX):
 *   idle/listening/speaking -> the idle loop (body calm while the face
 *     works; procedural sway adds life on top)
 *   thinking               -> the thinking loop (e.g. Distracted); with no
 *     thinking clip the idle loop simply continues (AfroMale: NailIdle is
 *     a bored GESTURE, not thinking — the gaze layer carries the thinking
 *     look-away)
 * plus occasional one-shot GESTURES — bored flourishes that fire only after
 * GESTURE_IDLE_DELAY seconds of TRUE idle; speaking/listening/thinking
 * pause and reset the clock, so they never fire while the character is
 * talking or the user is speaking. Two gesture mechanisms, selected by
 * ASSET (AVA-29): when the animation source ships <name>_Add variants
 * (quaternion deltas, identity at both endpoints — e.g.
 * AfroMale_additive.glb), gestures play as ADDITIVE layers over the
 * UNINTERRUPTED base loop — entry/exit are weight fades, no pose handoff,
 * no bridge. Otherwise the gesture action takes over the mixer and the
 * AVA-21/22 machinery applies: an import-time bridge warps each clip's
 * head/tail onto the idle rest pose (the gesture packs and the idle clip
 * do not share one), and natural completion settles back into the loop
 * with an eased, longer blend (GESTURE_EXIT) — a quick constant-velocity
 * fade from the clamped end pose reads robotic (AVA-21).
 *
 * Blendshapes are untouched: the clips have zero morph tracks (verified:
 * paths are translation/rotation/scale only), so lip sync and blinks —
 * which live on meshes, not bones — compose freely with body motion.
 */

/** Which clip plays for each agent-UX state, for one character. */
export interface BodyClipMapping {
  /** URL of the sibling Animations GLB. */
  animUrl: string;
  /** Looping clip for idle, listening AND speaking. */
  idle: string;
  /** Looping clip while the LLM is thinking. */
  thinking: string;
  /** One-shot flourish clips, fired occasionally during idle/listening. */
  gestures: string[];
}

/**
 * Per-character clip-name mappings (RPM exports name clips inconsistently,
 * and duplicate names exist — Matt has two "Still"s; first occurrence wins).
 * Keyed by the character GLB URL exactly as the picker stores it.
 * Pose-change clips (AfroMale Sitting/SitToStand/StandToSit) are deliberately
 * NOT wired: they need a sit/stand UX toggle, not an automatic state.
 */
const KNOWN_CHARACTERS: Record<string, BodyClipMapping> = {
  "/characters/Matt/Matt.glb": {
    animUrl: "/characters/Matt/MattAnimations.glb",
    idle: "Still",
    thinking: "Distracted",
    gestures: ["ArmStretch", "NeckStretch", "Swipe", "Texting"],
  },
  // AVA-29: AfroMale ships an additive sibling (originals + `_Add`
  // variants), so its gestures are additive layers — and its base idle is
  // DwarfIdle, which is BASE motion: it can never be applied additively
  // (roles come from this mapping alone). AVA-29 review: NailIdle is a
  // BORED GESTURE (like ArmStretch — a 50/50 pick after a true-idle quiet
  // stretch), NOT the thinking clip; with no thinking clip the idle loop
  // simply continues while the gaze layer carries the thinking look-away.
  "/characters/AfroMale/AfroMale.glb": {
    animUrl: "/characters/AfroMale/AfroMale_additive.glb",
    idle: "DwarfIdle",
    thinking: "",
    gestures: ["ArmStretch", "NailIdle"],
  },
};

/**
 * Resolve the body-clip mapping for a character URL. Known characters use
 * the explicit catalog; other /characters/<dir>/<name>.glb drops get a
 * convention probe (<name>Animations.glb — the RPM animation-export naming)
 * with role inference from clip names, resolved once the clips load. Returns
 * null when there is nothing to try (head-only assets, other paths).
 */
export function resolveBodyClips(characterUrl: string): BodyClipMapping | null {
  const known = KNOWN_CHARACTERS[characterUrl];
  if (known) return known;
  const m = /^\/characters\/([^/]+)\/([^/]+)\.glb$/.exec(characterUrl);
  if (!m) return null;
  return {
    // AVA-29: probe the additive sibling FIRST — <name>_additive.glb
    // (originals + `_Add` variants) selects the additive gesture path.
    // createBodyAnimator falls back to the plain Animations GLB when the
    // sibling does not exist, so characters without an additive export
    // keep the bridge path.
    animUrl: `/characters/${m[1]}/${m[2]}_additive.glb`,
    // Provisional names; finalized against the real clip list after load.
    idle: "Still",
    thinking: "",
    gestures: [],
  };
}

/** AVA-29: the plain-GLB URL a failed additive-sibling probe falls back to
 *  (exported for the convention smoke — createBodyAnimator uses it when a
 *  probed `<name>_additive.glb` does not exist). */
export function conventionFallbackUrl(animUrl: string): string {
  return animUrl.replace(/_additive\.glb$/, "Animations.glb");
}

/** Finalize a convention mapping against the clips that actually loaded. */
function finalizeMapping(mapping: BodyClipMapping, clipNames: string[]): BodyClipMapping | null {
  // AVA-29: `_Add` variants pair with their originals by name — roles are
  // inferred from the ORIGINAL names only (a `Still_Add` is not an idle
  // candidate, and an `_Add` suffix does not imply "gesture": base clips
  // like Still/NailIdle can carry variants too, which stay unused).
  const names = clipNames.filter((n) => !/_Add$/.test(n));
  if (names.some((n) => /still/i.test(n))) {
    const idle = names.find((n) => /still/i.test(n)) ?? mapping.idle;
    const thinking = names.find((n) => /distract|think|ponder/i.test(n))
      ?? names.find((n) => /idle/i.test(n) && !/still/i.test(n)) ?? "";
    return {
      ...mapping,
      idle,
      thinking,
      gestures: names.filter((n) =>
        !/still/i.test(n) && !/sit/i.test(n)
        && n !== thinking && !/^(Head|Eye|Blink)/i.test(n)),
    };
  }
  return null; // no idle clip to anchor on — leave the body unanimated
}

/** Load an Animations GLB and return its clips (the file has no meshes).
 *  RPM animation exports declare Draco compression as REQUIRED even with
 *  zero meshes to decode — the loader must have a decoder attached or it
 *  throws at parse time. The decoder is served locally from /draco/. */
async function loadClips(animUrl: string): Promise<THREE.AnimationClip[]> {
  const draco = new DRACOLoader();
  draco.setDecoderPath("/draco/");
  const loader = new GLTFLoader();
  loader.setDRACOLoader(draco);
  try {
    const gltf = await loader.loadAsync(animUrl);
    return gltf.animations;
  } finally {
    draco.dispose();
  }
}

/**
 * Rebind clips onto a character: drop tracks whose target bone name does not
 * exist in the character rig. The Animations GLBs animate all 83 of THEIR
 * rig's nodes; RPM characters share the 68 real bones but lack the 15 *_end
 * helper bones (no skin weights — visually irrelevant), and unbindable
 * tracks would log warnings per binding. Returns clips safe to play on root.
 */
export function rebindClips(
  clips: THREE.AnimationClip[], root: THREE.Object3D,
): { clips: THREE.AnimationClip[]; bound: number; total: number } {
  const names = new Set<string>();
  root.traverse((o) => { if (o.name) names.add(o.name); });
  let bound = 0;
  let total = 0;
  const out = clips.map((clip) => {
    const tracks = clip.tracks.filter((t) => {
      total++;
      const { nodeName } = THREE.PropertyBinding.parseTrackName(t.name);
      const ok = !!nodeName && names.has(nodeName);
      if (ok) bound++;
      return ok;
    });
    // Reuse the surviving tracks as-is; only the track list changes.
    return tracks.length === clip.tracks.length
      ? clip
      : new THREE.AnimationClip(clip.name, clip.duration, tracks);
  });
  return { clips: out, bound, total };
}

const STATE_FADE = 0.4;       // seconds for state-clip crossfades
const GESTURE_FADE = 0.35;    // seconds to fade into a gesture
const GESTURE_CAP = 10;       // seconds max a one-shot gesture may run
/** Seconds of TRUE idle before a bored gesture fires (AVA-29 review: flat,
 *  configurable — not random). The clock only runs in the idle state;
 *  speaking/listening/thinking pause AND reset it, so a bored gesture never
 *  fires while the character is talking or the user holds the mic. Knob
 *  home for a UI control: AVA-14. */
export const GESTURE_IDLE_DELAY = 15;
// Seamless looping: RPM clips are NOT authored to wrap cleanly (Matt's
// "Still": its first keyframe is a ~6° pose spike vs its end pose — a hard
// LoopRepeat snaps the head for 1-2 frames every 6.03 s, painfully visible
// once the gaze layer holds a steady baseline). Each looping clip gets a
// TWIN (a clone); near the loop end the outgoing twin fades out while the
// incoming twin fades in from t=0, blending the discontinuity away.
const LOOP_XFADE = 0.25;      // seconds of twin crossfade at the wrap
// Gesture exits (AVA-21/22): with the rest-pose bridge in place, a gesture's
// end pose sits within ~0.5 deg of the idle rest — the natural-completion
// exit is a plain SLOW crossfade (GESTURE_EXIT) via fadeIn/fadeOut
// interpolants. Interpolants specifically (not manual setEffectiveWeight):
// they are the weight machinery the mixer honors — a manual-weight settle
// let the incoming twin's OPENING SPIKE through at full strength (Still's
// first ~3 keyframes carry a ~1 deg out-and-back head/eye excursion — the
// same "first keyframe spike" behind the old loop-wrap glitch), which read
// as a few-frame head glitch right at the end of the return (PR #4 review).
// Interpolants ramp the twin from true zero, hiding the spike entirely.
// Interrupts (speak/think) still snap: the interpolants are swapped for
// fast ones (the endpoint jump is bounded by the ~0.5 deg post-bridge gap).
const GESTURE_EXIT = 1.2;     // seconds for the slow gesture -> idle crossfade
const EXIT_SNAP = 0.25;       // seconds for the interrupt catch-up
/** Smoothstep: zero slope at both ends — the bridge warp shape. */
const easeInOut = (t: number) => t * t * (3 - 2 * t);

// Rest-pose bridges (AVA-22): the RPM gesture packs and the idle clip do NOT
// share a rest pose (~580-660 deg summed offset, mostly hands/fingers —
// measured; the entry gap equals the exit gap to ~1 deg). At load time, each
// gesture clip's head/tail keyframes are warped onto the idle clip's rest
// pose so gestures START and END where idle lives: the entry crossfade then
// crosses ~0 deg, and the natural return is carried by the clip's own
// authored tail instead of the runtime blend. Keyframes outside the windows
// are untouched; inside, values become mix(original -> rest, smoothstep) —
// texture preserved, landing exact. The AVA-21 settle remains the
// cap-interrupt path.
const BRIDGE_HEAD = 1.0;      // s of clip head eased up from the idle rest
const BRIDGE_TAIL = 1.2;      // s of clip tail eased down onto the idle rest

/** Warp one clip's head/tail onto the idle rest pose. Pure: dense-samples
 *  the warp windows off the ORIGINAL interpolants (same animated curve, so
 *  authored texture is preserved exactly) and returns a NEW clip — loaded
 *  clips are shared objects and are never mutated. */
function bridgeClipToRest(clip: THREE.AnimationClip, rest: Map<string, Float32Array>): THREE.AnimationClip {
  const dur = clip.duration;
  const headEnd = Math.min(BRIDGE_HEAD, dur / 4); // longer head reads as easing
  const tailStart = dur - Math.min(BRIDGE_TAIL, dur / 3); // INTO the gesture
  const EPS = 1e-6;
  const STEP = 1 / 60;
  const blendAt = (t: number): number =>
    t <= headEnd + EPS ? 1 - easeInOut(t / headEnd)
    : t >= tailStart - EPS ? easeInOut((t - tailStart) / Math.max(dur - tailStart, EPS))
    : 0;
  const sampleTimes = (a: number, b: number): number[] => {
    const ts: number[] = [];
    for (let t = a; t < b - EPS; t += STEP) ts.push(t);
    ts.push(b);
    return ts;
  };
  const tracks = clip.tracks.map((track): THREE.KeyframeTrack => {
    const dot = track.name.lastIndexOf(".");
    const prop = track.name.slice(dot + 1);
    const isQuat = prop === "quaternion";
    const itemSize = isQuat ? 4 : 3;
    const target = rest.get(track.name.slice(0, dot) + "|" + prop);
    if (!target || (!isQuat && prop !== "position" && prop !== "scale")) return track;
    const eval0 = track.createInterpolant();
    const qa = new THREE.Quaternion(), qt = new THREE.Quaternion(), qo = new THREE.Quaternion();
    const outT: number[] = [], outV: number[] = [];
    const push = (t: number, src: ArrayLike<number>) => {
      const b = blendAt(t);
      outT.push(t);
      if (isQuat) {
        qa.set(src[0], src[1], src[2], src[3]);
        qt.set(target[0], target[1], target[2], target[3]);
        qo.slerpQuaternions(qa, qt, b);
        outV.push(qo.x, qo.y, qo.z, qo.w);
      } else {
        for (let k = 0; k < itemSize; k++) outV.push(src[k] + (target[k] - src[k]) * b);
      }
    };
    // Dense samples across the head window (t=0 lands EXACTLY on rest),
    // the untouched original keyframes between, then the tail window
    // (t=dur lands EXACTLY on rest). Tracks whose keys end early (held
    // value) are covered: the original interpolant holds through the tail.
    for (const t of sampleTimes(0, headEnd)) push(t, eval0.evaluate(t) as Float32Array);
    for (let i = 0; i < track.times.length; i++) {
      const t = track.times[i];
      if (t > headEnd + EPS && t < tailStart - EPS) push(t, track.values.subarray(i * itemSize, (i + 1) * itemSize));
    }
    for (const t of sampleTimes(tailStart, dur)) push(t, eval0.evaluate(t) as Float32Array);
    return isQuat
      ? new THREE.QuaternionKeyframeTrack(track.name, outT, outV)
      : new THREE.VectorKeyframeTrack(track.name, outT, outV);
  });
  return new THREE.AnimationClip(clip.name, dur, tracks);
}

/** Bridge every gesture clip onto the idle clip's rest pose (AVA-22). */
function bridgeClipsToRest(gestures: THREE.AnimationClip[], idle: THREE.AnimationClip): THREE.AnimationClip[] {
  // Rest pose = the idle clip evaluated at t=0 (near-periodic: t0 == end).
  const rest = new Map<string, Float32Array>();
  for (const track of idle.tracks) {
    const dot = track.name.lastIndexOf(".");
    rest.set(
      track.name.slice(0, dot) + "|" + track.name.slice(dot + 1),
      Float32Array.from(track.createInterpolant().evaluate(0)),
    );
  }
  return gestures.map((clip) => bridgeClipToRest(clip, rest));
}

/**
 * Plays body clips on a character root. Owns the mixer, the state->clip
 * crossfades and the gesture scheduler; knows nothing about faces or transport.
 */
export class BodyAnimator {
  private mixer: THREE.AnimationMixer;
  private clipByName = new Map<string, THREE.AnimationClip>();
  private actions = new Map<THREE.AnimationClip, THREE.AnimationAction>();
  private idleClip: THREE.AnimationClip | null = null;
  private thinkingClip: THREE.AnimationClip | null = null;
  private gestureClips: THREE.AnimationClip[] = [];
  /** AVA-29: gestures are additive delta layers (asset-selected via `_Add`
   *  variants) — the base loop never stops under a gesture. Public read for
   *  diagnostics + smokes. */
  readonly gesturesAdditive: boolean = false;
  private current: THREE.AnimationAction | null = null;
  private gesture: THREE.AnimationAction | null = null;
  private gestureT = 0;
  private gestureCap = 0;
  private nextGestureIn = GESTURE_IDLE_DELAY;
  /** Wall clock for fade-window bookkeeping (AVA-31 sitting fix). */
  private elapsed = 0;
  /** A bored gesture still fading out after its natural exit — compressed
   *  to EXIT_SNAP when the state leaves idle, so a gesture that ended right
   *  before speech never keeps fading INTO the first sentence (the
   *  "gesture plays while speaking" report). */
  private gestureFade: { action: THREE.AnimationAction; endsAt: number } | null = null;
  private state: AvatarState = "idle";
  // Active gesture-exit crossfade (null outside one): the weights are mixer
  // fadeIn/fadeOut interpolants; this struct only tracks WHEN to finish and
  // how to compress on interrupt (snapExitBlend).
  private exitBlend: {
    out: THREE.AnimationAction; inn: THREE.AnimationAction;
    elapsed: number; dur: number;
  } | null = null;
  // Seamless-loop bookkeeping (see LOOP_XFADE): twin clones per looping
  // clip, which twin is up, and every live action of the current state clip
  // (up to two during a wrap blend — ALL must fade on a switch).
  private loopTwins = new Map<THREE.AnimationClip, THREE.AnimationClip>();
  private loopPhase = new Map<THREE.AnimationClip, 0 | 1>();
  private loopActions = new Set<THREE.AnimationAction>();
  private currentLoopClip: THREE.AnimationClip | null = null;

  constructor(root: THREE.Object3D, clips: THREE.AnimationClip[], mapping: BodyClipMapping) {
    this.mixer = new THREE.AnimationMixer(root);
    for (const clip of clips) {
      if (!this.clipByName.has(clip.name)) this.clipByName.set(clip.name, clip); // first wins (dupes exist)
    }
    this.idleClip = this.clipByName.get(mapping.idle) ?? null;
    this.thinkingClip = mapping.thinking ? this.clipByName.get(mapping.thinking) ?? null : null;
    this.gestureClips = mapping.gestures
      .map((n) => this.clipByName.get(n))
      .filter((c): c is THREE.AnimationClip => !!c);
    // AVA-29: additive gesture selection — asset-driven. If the animation
    // source carries <name>_Add variants (quaternion deltas, identity at
    // both endpoints), the wired gestures play as additive layers over the
    // base loop instead of taking over the mixer. Roles come from the
    // mapping alone — base clips (idle/thinking) are never additive; a
    // wired gesture without an `_Add` variant is warned and skipped, never
    // silently bridged alongside additive siblings.
    const additiveVariants = new Map<string, THREE.AnimationClip>();
    for (const clip of clips) {
      const base = /^(.*)_Add$/.exec(clip.name)?.[1];
      if (base && !additiveVariants.has(base)) additiveVariants.set(base, clip);
    }
    if (additiveVariants.size > 0 && this.gestureClips.length > 0) {
      const baseRoles = new Set(
        [this.idleClip?.name, this.thinkingClip?.name].filter((n): n is string => !!n),
      );
      const additiveReady = this.gestureClips.filter(
        (c) => !baseRoles.has(c.name) && additiveVariants.has(c.name),
      );
      if (additiveReady.length > 0) {
        this.gesturesAdditive = true;
        for (const c of this.gestureClips) {
          if (additiveReady.includes(c)) continue;
          const why = baseRoles.has(c.name)
            ? "is a base clip (idle/thinking) — base clips are never additive"
            : `has no "${c.name}_Add" variant — no silent fallback to the bridge`;
          console.warn(`[BodyAnimator] gesture "${c.name}" ${why}; skipped`);
        }
        this.gestureClips = additiveReady.map((c) => additiveVariants.get(c.name)!);
      }
    }
    // AVA-22: import-time rest-pose bridge — gestures start and end where
    // idle lives (entry crosses ~0 deg; the natural return is carried by the
    // clip's own authored tail). Pure: gestureClips become new clips.
    // Normal-mode gestures only: additive deltas are already identity at
    // their endpoints — there is nothing to bridge.
    if (this.idleClip && this.gestureClips.length > 0 && !this.gesturesAdditive) {
      this.gestureClips = bridgeClipsToRest(this.gestureClips, this.idleClip);
    }

    // Animated skinned meshes can be wrongly culled by their static bounds.
    root.traverse((o) => {
      if ((o as THREE.SkinnedMesh).isSkinnedMesh) o.frustumCulled = false;
    });

    // Gentle settle from the export T-pose into the idle loop.
    this.playState(0.6);
  }

  get active(): boolean { return !!this.idleClip; }

  /** Named body phase for the HUD ("gesture:ArmStretch",
   *  "settle:ArmStretch→Still", "loop:Still"). AVA-29: additive layers
   *  report their base gesture name (the _Add suffix is an asset detail). */
  get phaseLabel(): string {
    if (this.gesture) return `gesture:${this.gesture.getClip().name.replace(/_Add$/, "")}`;
    if (this.exitBlend) return `settle:${this.exitBlend.out.getClip().name}→${this.currentLoopClip?.name ?? "?"}`;
    return `loop:${this.currentLoopClip?.name ?? "-"}`;
  }

  setState(state: AvatarState): void {
    if (state === this.state) return;
    this.state = state;
    // ANY activity: activity resets the bored-gesture clock (below), and a
    // gesture still fading out from a just-ended idle stretch is compressed
    // to the fast snap — the natural 1.2 s fade must never bleed into the
    // start of speech (AVA-31 sitting: "idle gestures played while the
    // character was speaking").
    this.snapGestureFade();
    this.nextGestureIn = GESTURE_IDLE_DELAY;
    // A new utterance interrupts a gesture immediately. An ADDITIVE layer
    // (AVA-29) just fades out fast and the state switch proceeds as normal
    // — the base loop was never displaced. Bridge gestures own the mixer
    // and hand it back via the interrupt crossfade.
    if (this.gesture) {
      if (this.gesturesAdditive) {
        this.endGesture(EXIT_SNAP);
        this.playState(STATE_FADE);
      } else {
        this.endGesture(0.3);
      }
      return;
    }
    // Mid-settle: compress the exit to a quick linear catch-up; the state
    // change itself applies when the settle completes (finishExitBlend ->
    // playState — a no-op when the state did not change).
    if (this.exitBlend) { this.snapExitBlend(); return; }
    this.playState(STATE_FADE);
  }

  update(dt: number): void {
    this.elapsed += dt;
    // Natural LoopOnce completion can expose a terminal-frame discontinuity
    // even when the imported clip's sampled tail lands on the idle rest pose.
    // Freeze on the previous bridged tail sample and begin the normal exit
    // crossfade BEFORE the mixer evaluates the exact duration endpoint. This
    // keeps a bad final runtime sample from being written at full weight.
    // Keep this guard for every added gesture; see characters/README.md and
    // .smoke/head_glitch_hunt.mjs (regression: AfroMale DwarfIdle/HeadNod).
    // AVA-29: applies to additive gestures too — their terminal delta is
    // identity by the asset gate, but the same runtime-sample protection
    // stays; the freeze just starts the fade one frame early.
    if (this.gesture && this.gesture.isRunning()
        && this.gesture.time + dt >= this.gesture.getClip().duration - 1e-6) {
      this.gesture.paused = true;
      this.endGesture(GESTURE_EXIT);
    }
    if (this.exitBlend) this.tickExitBlend(dt); // weights apply to this frame
    this.mixer.update(dt);
    // Seamless loop wrap: shortly before the current twin hits the clip end,
    // hand off to the other twin (fresh from t=0) over LOOP_XFADE — the
    // clip's end->start discontinuity blends through instead of snapping.
    // (Skipped during an exit settle: fadeIn/fadeOut interpolants would
    // fight the manual weights on the same actions.) AVA-29: NOT skipped
    // during an ADDITIVE gesture — the base loop must keep wrapping under
    // the delta layer; a gesture can outlast the loop period (ArmStretch
    // 8.9 s vs DwarfIdle's 8.3 s wrap).
    if ((!this.gesture || this.gesturesAdditive) && !this.exitBlend && this.currentLoopClip && this.current
        && this.loopActions.has(this.current)) {
      const clip = this.currentLoopClip;
      const xfade = Math.min(LOOP_XFADE, clip.duration / 4);
      if (this.current.time >= clip.duration - xfade) {
        const phase = ((this.loopPhase.get(clip) ?? 0) ^ 1) as 0 | 1;
        this.loopPhase.set(clip, phase);
        const next = this.actionFor(this.twin(clip, phase), true);
        next.reset().play().fadeIn(xfade);
        this.current.fadeOut(xfade);
        this.loopActions.add(next);
        this.current = next;
      }
    }
    if (this.gesture) {
      this.gestureT += dt;
      // Finished (LoopOnce + clampWhenFinished pauses the action) or capped.
      if (!this.gesture.isRunning() || this.gestureT >= this.gestureCap) {
        this.endGesture(GESTURE_EXIT); // eased settle; interrupts use 0.3
      }
      return;
    }
    // Bored gestures need TRUE idle (AVA-29 review): the clock only runs in
    // the idle state — listening (the user holds the mic), speaking and
    // thinking pause it, and every state change RESETS it (setState). A
    // gesture therefore cannot fire while the character is talking or the
    // user is speaking.
    if (!this.exitBlend && this.state === "idle" && this.gestureClips.length > 0) {
      this.nextGestureIn -= dt;
      if (this.nextGestureIn <= 0) this.startGesture();
    }
  }

  dispose(): void {
    this.mixer.stopAllAction();
    this.mixer.uncacheRoot(this.mixer.getRoot());
  }

  private actionFor(
    clip: THREE.AnimationClip | null, loop: boolean, blendMode?: THREE.AnimationBlendMode,
  ): THREE.AnimationAction {
    let a = this.actions.get(clip!);
    if (!a) {
      // AVA-29: the blend mode is chosen per USE at action creation (three
      // caches actions per clip+root) — additive gesture layers never
      // mutate the loaded clip objects.
      a = this.mixer.clipAction(clip!, undefined, blendMode);
      this.actions.set(clip!, a);
    }
    if (loop) a.setLoop(THREE.LoopRepeat, Infinity);
    else { a.setLoop(THREE.LoopOnce, 1); a.clampWhenFinished = true; }
    return a;
  }

  /** The twin pool: phase 0 plays the original clip, phase 1 its clone. */
  private twin(clip: THREE.AnimationClip, phase: 0 | 1): THREE.AnimationClip {
    if (!this.loopTwins.has(clip)) this.loopTwins.set(clip, clip.clone());
    return phase === 0 ? clip : this.loopTwins.get(clip)!;
  }

  private playState(fade: number): void {
    const clip = this.state === "thinking" ? this.thinkingClip : this.idleClip;
    if (!clip) return;
    const phase = this.loopPhase.get(clip) ?? 0;
    const next = this.actionFor(this.twin(clip, phase), true);
    if (this.currentLoopClip === clip && next === this.current) return;
    // Retire EVERYTHING live from the previous state (a wrap blend keeps a
    // second twin alive that must not outlive the switch).
    for (const act of this.loopActions) act.fadeOut(fade);
    this.loopActions.clear();
    this.current?.fadeOut(fade); // the outgoing gesture or stray twin
    this.currentLoopClip = clip;
    next.reset().play().fadeIn(fade);
    this.loopActions.add(next);
    this.current = next;
  }

  private startGesture(): void {
    const clip = this.gestureClips[Math.floor(Math.random() * this.gestureClips.length)];
    // AVA-31 sitting diagnostic: capture the state + elapsed idle time when
    // a bored gesture fires — combined with the [status] logs, a repro
    // during speech pinpoints the exact path that left the state "idle".
    if (this.state === "idle") {
      console.info(`[body] bored gesture ${clip.name} fired (idle clock ${GESTURE_IDLE_DELAY.toFixed(0)}s)`);
    } else {
      console.warn(`[body] bored gesture ${clip.name} fired OUTSIDE idle (state=${this.state}) — status leak upstream`);
    }
    this.gestureFade = null; // a live gesture owns its action; no stale fade
    const a = this.actionFor(
      clip, false, this.gesturesAdditive ? THREE.AdditiveAnimationBlendMode : undefined);
    this.gesture = a;
    this.gestureT = 0;
    this.gestureCap = Math.min(clip.duration, GESTURE_CAP) + 0.3;
    if (this.gesturesAdditive) {
      // AVA-29: the base loop keeps playing at full weight — the gesture is
      // a delta layer ramping in from true zero. No base fade-out, no pose
      // handoff; entry and exit are the weight fades alone.
      a.reset().play();
      a.setEffectiveWeight(1); // base weight for the fadeIn ramp — actions are
      // CACHED per clip: never inherit a base poisoned by a previous fade.
      a.fadeIn(GESTURE_FADE);
      return;
    }
    for (const act of this.loopActions) act.fadeOut(GESTURE_FADE);
    this.loopActions.clear();
    this.currentLoopClip = null;
    a.reset().play();
    a.setEffectiveWeight(1); // base weight for the fadeIn ramp — actions are
    // CACHED per clip: never inherit a base poisoned by a previous settle.
    a.fadeIn(GESTURE_FADE);
    this.current?.fadeOut(GESTURE_FADE);
    this.current = a;
  }

  /** Compress a still-fading bored gesture to the fast snap: the natural
   *  exit fade (1.2 s) must never bleed into the start of speech — a
   *  gesture that ended right before a reply looked like it was "playing
   *  while speaking" (AVA-31 sitting). Cleared once used or expired. */
  private snapGestureFade(): void {
    if (!this.gestureFade) return;
    if (this.elapsed < this.gestureFade.endsAt) {
      this.gestureFade.action.stopFading();
      this.gestureFade.action.setEffectiveWeight(1);
      this.gestureFade.action.fadeOut(EXIT_SNAP);
    }
    this.gestureFade = null;
  }

  private endGesture(fade: number): void {
    const outgoing = this.gesture;
    this.gesture = null;
    // Re-arm the bored-gesture clock from THIS gesture's end: the next one
    // waits a full quiet stretch after the character last did something
    // (AVA-29 review; state changes reset it further via setState).
    this.nextGestureIn = GESTURE_IDLE_DELAY;
    if (this.gesturesAdditive) {
      // AVA-29: nothing to crossfade back into — the base loop never
      // stopped. The delta layer's endpoints are identity, so the fade
      // eases an already-zero displacement. Restore the cached action's
      // base weight for its next use (the AVA-21 reuse-poisoning rule).
      if (outgoing) {
        outgoing.stopFading();
        outgoing.setEffectiveWeight(1);
        outgoing.fadeOut(fade);
        // Remember the fade so a state change can compress it (see
        // gestureFade) — the natural exit is 1.2 s, far too long to keep
        // playing into the start of a reply.
        this.gestureFade = fade > 0 ? { action: outgoing, endsAt: this.elapsed + fade } : null;
      }
      return;
    }
    if (outgoing && fade >= GESTURE_EXIT) {
      // Natural completion (or cap): slow interpolant crossfade back into
      // the loop. Post-bridge the pose gap is ~0.5 deg — a plain linear
      // fade over GESTURE_EXIT is imperceptible, and fadeIn/fadeOut are the
      // weight machinery the mixer honors (see the GESTURE_EXIT comment).
      outgoing.stopFading();
      outgoing.setEffectiveWeight(1);
      const inn = this.playLoopUnfaded();
      if (inn) {
        outgoing.fadeOut(GESTURE_EXIT);
        inn.fadeIn(GESTURE_EXIT);
        this.exitBlend = { out: outgoing, inn, elapsed: 0, dur: GESTURE_EXIT };
      } else {
        outgoing.fadeOut(STATE_FADE); // no loop clip to settle into (defensive)
      }
    } else {
      this.playState(fade); // interrupt: the unchanged quick linear crossfade
    }
  }

  /** Settle clock — the weights are mixer interpolants; finish on time. */
  private tickExitBlend(dt: number): void {
    const e = this.exitBlend!;
    e.elapsed += dt;
    if (e.elapsed >= e.dur) this.finishExitBlend();
  }

  /** Settle done: retire the gesture action, hand the loop clip full
   *  weight, and re-run playState so a state change queued during the
   *  settle applies (a no-op when the state did not change). */
  private finishExitBlend(): void {
    const e = this.exitBlend!;
    this.exitBlend = null;
    e.out.stop();
    // CRITICAL: restore the BASE weight. fadeIn() on the clip's next use
    // MULTIPLIES the base by its 0->1 ramp — a poisoned base made every
    // later gesture invisible and snapped 0->1 at the next settle (the
    // PR #3 review bug). stop() does not restore it; reset() neither.
    e.out.setEffectiveWeight(1);
    e.inn.stopFading();
    e.inn.setEffectiveWeight(1);
    this.playState(STATE_FADE);
  }

  /** Interrupt mid-settle: swap the interpolants for fast ones. The
   *  endpoints jump to their fixed values, but post-bridge that jump is
   *  bounded by the ~0.5 deg pose gap — invisible; barge-in stays snappy. */
  private snapExitBlend(): void {
    const e = this.exitBlend!;
    e.out.stopFading();
    e.out.fadeOut(EXIT_SNAP);
    e.inn.stopFading();
    e.inn.fadeIn(EXIT_SNAP);
    e.elapsed = 0;
    e.dur = EXIT_SNAP;
  }

  /** Start the state's loop clip with NO fades — the caller crossfades it
   *  (fadeIn) and returns the action, or null. NB: never setEffectiveWeight
   *  here — that sets the BASE weight, and fadeIn MULTIPLIES the base by
   *  its 0->1 ramp (a zero base = an action that can never fade in; the
   *  mixer then falls back to the bind pose — measured as a 1774 deg/frame
   *  snap). fadeIn alone starts the action from true zero safely. */
  private playLoopUnfaded(): THREE.AnimationAction | null {
    const clip = this.state === "thinking" ? this.thinkingClip : this.idleClip;
    if (!clip) return null;
    const phase = this.loopPhase.get(clip) ?? 0;
    const next = this.actionFor(this.twin(clip, phase), true);
    if (this.currentLoopClip === clip && next === this.current) return next;
    // Retire EVERYTHING live from the previous state (a wrap blend keeps a
    // second twin alive that must not outlive the switch).
    for (const act of this.loopActions) act.fadeOut(STATE_FADE);
    this.loopActions.clear();
    this.currentLoopClip = clip;
    next.stopFading();
    next.reset().play();
    this.loopActions.add(next);
    this.current = next;
    return next;
  }
}

/**
 * Build a BodyAnimator for a character URL, or null when the character has
 * no usable body animation (head-only assets, missing sibling, no idle clip).
 * Failures are logged, never thrown: the avatar must always load.
 */
export async function createBodyAnimator(
  characterUrl: string, characterRoot: THREE.Object3D,
): Promise<BodyAnimator | null> {
  const mapping = resolveBodyClips(characterUrl);
  if (!mapping) return null;
  const known = KNOWN_CHARACTERS[characterUrl];
  let clips: THREE.AnimationClip[];
  try {
    clips = await loadClips(mapping.animUrl);
  } catch (e) {
    // AVA-29: the convention probe prefers an additive sibling; when it
    // does not exist, fall back to the plain Animations GLB (the bridge
    // path) — a character without an additive export must keep working.
    // Cataloged (KNOWN_CHARACTERS) URLs have no fallback: a missing asset
    // there is a real gap, not a probe miss.
    const fallback = known ? null : conventionFallbackUrl(mapping.animUrl);
    let loaded: THREE.AnimationClip[] | null = null;
    if (fallback && fallback !== mapping.animUrl) {
      try { loaded = await loadClips(fallback); } catch { /* probe miss */ }
    }
    if (!loaded) {
      console.info("[BodyAnimator] no body animation for", characterUrl,
        "—", e instanceof Error ? e.message : e);
      return null;
    }
    clips = loaded;
  }
  if (clips.length === 0) return null;

  const finalMapping = known ?? finalizeMapping(mapping, clips.map((c) => c.name));
  if (!finalMapping) return null;

  const { clips: rebound, bound, total } = rebindClips(clips, characterRoot);
  const animator = new BodyAnimator(characterRoot, rebound, finalMapping);
  console.info(
    `[BodyAnimator] ${characterUrl}: ${clips.length} clips, ` +
    `idle="${finalMapping.idle}", thinking="${finalMapping.thinking || "(idle clip)"}", ` +
    `gestures=[${finalMapping.gestures.join(", ")}]` +
    (animator.gesturesAdditive ? " (additive layers)" : "") + "; " +
    `bound ${bound}/${total} tracks to the character rig`);
  return animator;
}
