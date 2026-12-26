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
 *   thinking               -> the thinking loop (e.g. Distracted / NailIdle)
 * plus occasional one-shot GESTURES fired from idle/listening only
 * (crossfade out early, never during speaking/thinking).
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
  "/characters/AfroMale/AfroMale.glb": {
    animUrl: "/characters/AfroMale/AfroMaleAnimationsv3.glb",
    idle: "Still",
    thinking: "NailIdle",
    gestures: ["HeadNod", "ArmStretch", "DwarfIdle"],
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
    animUrl: `/characters/${m[1]}/${m[2]}Animations.glb`,
    // Provisional names; finalized against the real clip list after load.
    idle: "Still",
    thinking: "",
    gestures: [],
  };
}

/** Finalize a convention mapping against the clips that actually loaded. */
function finalizeMapping(mapping: BodyClipMapping, clipNames: string[]): BodyClipMapping | null {
  if (clipNames.some((n) => /still/i.test(n))) {
    return {
      ...mapping,
      idle: clipNames.find((n) => /still/i.test(n)) ?? mapping.idle,
      thinking: clipNames.find((n) => /distract|think|ponder/i.test(n))
        ?? clipNames.find((n) => /idle/i.test(n) && !/still/i.test(n)) ?? "",
      gestures: clipNames.filter((n) =>
        !/still/i.test(n) && !/sit/i.test(n)
        && n !== mapping.thinking && !/^(Head|Eye|Blink)/i.test(n)),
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
const GESTURE_GAP = [15, 35]; // seconds in idle/listening before a gesture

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
  private current: THREE.AnimationAction | null = null;
  private gesture: THREE.AnimationAction | null = null;
  private gestureT = 0;
  private gestureCap = 0;
  private nextGestureIn = BodyAnimator.gapDelay();
  private state: AvatarState = "idle";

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

    // Animated skinned meshes can be wrongly culled by their static bounds.
    root.traverse((o) => {
      if ((o as THREE.SkinnedMesh).isSkinnedMesh) o.frustumCulled = false;
    });

    // Gentle settle from the export T-pose into the idle loop.
    const first = this.actionFor(this.idleClip, true);
    first.reset().play().fadeIn(0.6);
    this.current = first;
  }

  get active(): boolean { return !!this.idleClip; }

  setState(state: AvatarState): void {
    if (state === this.state) return;
    this.state = state;
    this.nextGestureIn = BodyAnimator.gapDelay();
    // A new utterance interrupts a gesture immediately.
    if (this.gesture) { this.endGesture(0.3); return; }
    this.playState(STATE_FADE);
  }

  update(dt: number): void {
    this.mixer.update(dt);
    if (this.gesture) {
      this.gestureT += dt;
      // Finished (LoopOnce + clampWhenFinished pauses the action) or capped.
      if (!this.gesture.isRunning() || this.gestureT >= this.gestureCap) {
        this.endGesture(STATE_FADE);
      }
      return;
    }
    if ((this.state === "idle" || this.state === "listening") && this.gestureClips.length > 0) {
      this.nextGestureIn -= dt;
      if (this.nextGestureIn <= 0) this.startGesture();
    }
  }

  dispose(): void {
    this.mixer.stopAllAction();
    this.mixer.uncacheRoot(this.mixer.getRoot());
  }

  private static gapDelay(): number {
    return GESTURE_GAP[0] + Math.random() * (GESTURE_GAP[1] - GESTURE_GAP[0]);
  }

  private actionFor(clip: THREE.AnimationClip | null, loop: boolean): THREE.AnimationAction {
    let a = this.actions.get(clip!);
    if (!a) {
      a = this.mixer.clipAction(clip!);
      this.actions.set(clip!, a);
    }
    if (loop) a.setLoop(THREE.LoopRepeat, Infinity);
    else { a.setLoop(THREE.LoopOnce, 1); a.clampWhenFinished = true; }
    return a;
  }

  private playState(fade: number): void {
    const clip = this.state === "thinking" ? this.thinkingClip : this.idleClip;
    if (!clip) return;
    const next = this.actionFor(clip, true);
    if (next === this.current) return;
    next.reset().play().fadeIn(fade);
    this.current?.fadeOut(fade);
    this.current = next;
  }

  private startGesture(): void {
    const clip = this.gestureClips[Math.floor(Math.random() * this.gestureClips.length)];
    const a = this.actionFor(clip, false);
    this.gesture = a;
    this.gestureT = 0;
    this.gestureCap = Math.min(clip.duration, GESTURE_CAP) + 0.3;
    this.nextGestureIn = BodyAnimator.gapDelay(); // for after it ends
    a.reset().play().fadeIn(GESTURE_FADE);
    this.current?.fadeOut(GESTURE_FADE);
    this.current = a;
  }

  private endGesture(fade: number): void {
    this.gesture = null;
    this.current?.fadeOut(fade);
    this.playState(fade);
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
  let clips: THREE.AnimationClip[];
  try {
    clips = await loadClips(mapping.animUrl);
  } catch (e) {
    console.info("[BodyAnimator] no body animation for", characterUrl,
      "—", e instanceof Error ? e.message : e);
    return null;
  }
  if (clips.length === 0) return null;

  const known = KNOWN_CHARACTERS[characterUrl];
  const finalMapping = known ?? finalizeMapping(mapping, clips.map((c) => c.name));
  if (!finalMapping) return null;

  const { clips: rebound, bound, total } = rebindClips(clips, characterRoot);
  const animator = new BodyAnimator(characterRoot, rebound, finalMapping);
  console.info(
    `[BodyAnimator] ${characterUrl}: ${clips.length} clips, ` +
    `idle="${finalMapping.idle}", thinking="${finalMapping.thinking || "(idle clip)"}", ` +
    `gestures=[${finalMapping.gestures.join(", ")}]; ` +
    `bound ${bound}/${total} tracks to the character rig`);
  return animator;
}
