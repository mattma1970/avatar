/**
 * AVA-29 regression smoke: additive gesture layers over the base loop.
 *
 * AfroMale fixture (additive path — real rig, DwarfIdle base, forced
 * gestures through the real BodyAnimator):
 *   A0 selection:  the _Add variants are picked by asset; nothing skipped
 *   A1 blend:      gesture action AdditiveAnimationBlendMode, base normal
 *   A2 asset gate: wired _Add deltas <= 2 deg from identity at t=0 AND
 *                  t=duration (the additive analogue of AVA-22's G1)
 *   A3 base:       the base loop runs uninterrupted through every gesture
 *                  (summed loop-action weight >= 0.9 while a gesture is
 *                  live; no exitBlend settle is ever constructed)
 *   A4 seams:      boundary head motion <= 4 deg/frame in the entry/exit
 *                  windows (threshold family of gesture_exit_smoke.mjs);
 *                  an interrupt cycle peaks <= 40 deg/frame (its
 *                  cycle-4 explosion bound) with the base handoff intact
 *   C  cadence:    bored gestures fire only after GESTURE_IDLE_DELAY of
 *                  TRUE idle; speaking/listening/thinking pause AND reset
 *                  the clock (never while the character talks or the user
 *                  holds the mic); with no thinking clip the idle loop
 *                  continues through thinking
 *   G  guards:     a wired gesture without an _Add variant is warned +
 *                  skipped; a base clip (idle/thinking) wired as a gesture
 *                  is rejected — never additive
 *
 * Matt fixture (bridge path, unchanged): gesturesAdditive false and the
 * bridged clip still lands within 2 deg of Still@t0 (G1 parity with
 * gesture_exit_smoke.mjs) — both branches stay covered.
 *
 * Run from frontend/:  node .smoke/additive_gesture_smoke.mjs
 */
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { BodyAnimator, rebindClips, GESTURE_IDLE_DELAY } from "./bodyAnimation.bundle.mjs";

let failures = 0;
const chk = (ok, label) => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${label}`);
  if (!ok) failures++;
};

const ADD = THREE.AdditiveAnimationBlendMode;
const NORMAL = THREE.NormalAnimationBlendMode;

// --- real rig (head_glitch_hunt.mjs pattern: bind pose from the GLB JSON) ---
const buildRig = (charPath) => {
  const buf = readFileSync(charPath);
  const json = JSON.parse(buf.slice(20, 20 + buf.readUInt32LE(12)).toString("utf8"));
  const nodes = json.nodes;
  const built = new Map();
  const buildNode = (i) => {
    if (built.has(i)) return built.get(i);
    const n = nodes[i];
    const o = new THREE.Bone();
    o.name = n.name ?? `node${i}`;
    if (n.rotation) o.quaternion.fromArray(n.rotation);
    if (n.translation) o.position.fromArray(n.translation);
    built.set(i, o);
    for (const c of n.children ?? []) o.add(buildNode(c));
    return o;
  };
  const root = new THREE.Group();
  root.name = "Scene";
  for (const s of json.scenes[json.scene ?? 0].nodes) root.add(buildNode(s));
  return root;
};

const loadClips = async (animPath) => {
  const loader = new GLTFLoader();
  loader.setDRACOLoader({ preload() {}, decodeGeometry: async (b, cb) => cb({}) });
  const clips = await new Promise((res, rej) =>
    loader.parse(readFileSync(animPath).buffer, "", (g) => res(g.animations), rej));
  loader.dracoLoader?.dispose?.();
  return clips;
};

/** Max delta-from-identity (deg) across a clip's quaternion tracks at t. */
const identityGap = (clip, t) => {
  let max = 0;
  for (const track of clip.tracks) {
    if (!track.name.endsWith(".quaternion")) continue;
    const it = track.createInterpolant();
    const v = it.evaluate(Math.min(t, track.times[track.times.length - 1]));
    const w = Math.min(1, Math.abs(v[3]));
    max = Math.max(max, THREE.MathUtils.radToDeg(2 * Math.acos(w)));
  }
  return max;
};

/** Max pose gap (deg) between a (possibly bridged) clip at t and a
 *  reference clip's t=0, across shared quaternion tracks (G1 family). */
const poseGapTo = (clip, ref, t) => {
  let max = 0;
  for (const track of clip.tracks) {
    if (!track.name.endsWith(".quaternion")) continue;
    const refTrack = ref.tracks.find((x) => x.name === track.name);
    if (!refTrack) continue;
    const v = track.createInterpolant().evaluate(Math.min(t, track.times[track.times.length - 1]));
    const rv = refTrack.createInterpolant().evaluate(0);
    max = Math.max(max, THREE.MathUtils.radToDeg(
      new THREE.Quaternion().fromArray(v).angleTo(new THREE.Quaternion().fromArray(rv))));
  }
  return max;
};

// ================= fixture 1: AfroMale — the additive path ==================
// AVA-29 review wiring: DwarfIdle base, NO thinking clip (NailIdle is a
// bored GESTURE now, like ArmStretch — 50/50 after a true-idle stretch).
const AFROMALE = {
  char: "public/characters/AfroMale/AfroMale.glb",
  anim: "public/characters/AfroMale/AfroMale_additive.glb",
  idle: "DwarfIdle", thinking: "", gestures: ["ArmStretch", "NailIdle"],
};
console.log("== AfroMale: additive layers over a DwarfIdle base ==");

const root = buildRig(AFROMALE.char);
const clips = await loadClips(AFROMALE.anim);
const { clips: rebound } = rebindClips(clips, root);
const animator = new BodyAnimator(root, rebound, {
  animUrl: "x", idle: AFROMALE.idle, thinking: AFROMALE.thinking, gestures: AFROMALE.gestures,
});

// A0 — asset-driven selection, nothing skipped
chk(animator.gesturesAdditive === true,
  "A0 additive mode selected by asset (DwarfIdle base + _Add gestures)");
chk(animator.gestureClips.length === 2
  && animator.gestureClips.every((c) => c.name === c.name.replace(/_Add$/, "") + "_Add"),
  `A0 wired gestures became their _Add variants: [${animator.gestureClips.map((c) => c.name).join(", ")}]`);

// A2 — asset gate: endpoint identity of the WIRED additive clips
for (const clip of animator.gestureClips) {
  const a = identityGap(clip, 0), b = identityGap(clip, clip.duration);
  chk(a <= 2 && b <= 2,
    `A2 ${clip.name}: endpoint deltas ${a.toFixed(2)}deg/${b.toFixed(2)}deg from identity (<= 2deg)`);
}

// --- per-frame trace ---------------------------------------------------------
// Head motion must be recorded live per frame (post-hoc re-derivation is
// impossible: the mixer overwrites the bone every frame).
const dt = 1 / 60;
const byName = new Map();
root.traverse((o) => { if (o.name) byName.set(o.name, o); });
const head = byName.get("Head");
// "Base motion present" = summed weight of every action playing an
// idle/thinking clip (twin clones share the clip name). loopActions alone
// undercounts during a state switch — playState clears the set while the
// outgoing base action is still fading.
const baseClipNames = new Set([AFROMALE.idle, AFROMALE.thinking]);
const baseWeight = () => {
  let w = 0;
  for (const a of animator.actions.values()) {
    if (baseClipNames.has(a.getClip().name)) w += a.getEffectiveWeight();
  }
  return w;
};
const frames = [];
const stepFrame = () => {
  const prevQ = head.quaternion.clone();
  animator.update(dt);
  frames.push({
    t: frames.length * dt,
    gesture: !!animator.gesture,
    settle: !!animator.exitBlend,
    loopW: baseWeight(),
    headDeg: THREE.MathUtils.radToDeg(head.quaternion.angleTo(prevQ)),
  });
};

const armStretch = animator.gestureClips.find((c) => c.name === "ArmStretch_Add");
const nailIdle = animator.gestureClips.find((c) => c.name === "NailIdle_Add");

const cycles = [];
/** Run one forced cycle and record it. mode: "natural" runs to completion;
 *  "interrupt" fires setState("thinking") after holdS (mid-gesture). */
const runLive = (clip, mode, holdS) => {
  const allGestures = animator.gestureClips.slice(); // restore after
  animator.gestureClips = [clip]; // deterministic forced gesture
  const from = frames.length;
  for (let i = 0; i < Math.ceil(1.5 / dt); i++) stepFrame(); // settle to idle
  const start = frames.length;
  animator.startGesture();
  animator.nextGestureIn = 1e9; // forced cycles only, no scheduler noise
  const blend = animator.gesture?.blendMode; // A1 evidence (asserted below)
  let end;
  if (mode === "interrupt") {
    for (let i = 0; i < Math.ceil(holdS / dt); i++) stepFrame();
    end = frames.length;
    animator.setState("thinking");
    for (let i = 0; i < Math.ceil(1.5 / dt); i++) stepFrame();
    animator.setState("idle");
    for (let i = 0; i < Math.ceil(1.0 / dt); i++) stepFrame();
  } else {
    const total = Math.ceil((clip.duration + 2.5) / dt); // gesture + fade + margin
    for (let i = 0; i < total; i++) stepFrame();
    end = frames.map((f) => f.gesture).lastIndexOf(true);
  }
  animator.gestureClips = allGestures;
  cycles.push({ clip, mode, blend, from, start, end, to: frames.length - 1 });
};

runLive(armStretch, "natural");        // cycle 1: natural completion
runLive(armStretch, "natural");        // cycle 2: SAME clip reused (AVA-21 family)
runLive(nailIdle, "natural");          // cycle 3: the second bored gesture
runLive(nailIdle, "interrupt", 1.0);   // cycle 4: mid-gesture interrupt

// A1 — blend modes on the live actions
const c1 = cycles[0];
chk(c1.blend === ADD, `A1 gesture action blendMode is Additive (${c1.blend})`);
const baseAction = [...animator.actions.values()].find(
  (a) => a.getClip().name === AFROMALE.idle);
chk(baseAction?.blendMode === NORMAL, "A1 base (idle) action blendMode is Normal");

// A3 — the base loop never stops, and no settle is ever built
let minLoopWDuringGesture = Infinity;
for (const c of cycles) {
  for (let i = c.start; i <= c.end; i++) {
    minLoopWDuringGesture = Math.min(minLoopWDuringGesture, frames[i].loopW);
    if (frames[i].settle) {
      chk(false, `A3 ${c.clip.name}/${c.mode}: exitBlend settle constructed at frame ${i}`);
    }
  }
}
chk(minLoopWDuringGesture >= 0.9,
  `A3 base loop weight >= 0.9 through every gesture (min ${minLoopWDuringGesture.toFixed(3)})`);

// A4 — boundary seams (deg/frame on the Head bone)
const seamWindow = (c, fromS, toS) => {
  let max = 0, at = -1;
  for (let i = c.start + Math.ceil(fromS / dt); i <= Math.min(c.to, c.start + Math.ceil(toS / dt)); i++) {
    if (frames[i].headDeg > max) { max = frames[i].headDeg; at = i; }
  }
  return { max, at };
};
for (const c of cycles) {
  const label = `${c.clip.name.replace(/_Add$/, "")}/${c.mode}`;
  if (c.mode === "natural") {
    const entry = seamWindow(c, -1 / 60, 0.5);
    const exit = seamWindow(c, (c.end - c.start) * dt - 0.1, (c.end - c.start) * dt + 1.5);
    chk(entry.max <= 4, `A4 ${label} entry seam ${entry.max.toFixed(2)} deg/frame (<= 4) @f${entry.at}`);
    chk(exit.max <= 4, `A4 ${label} exit seam ${exit.max.toFixed(2)} deg/frame (<= 4) @f${exit.at}`);
    const visible = Math.max(...frames.slice(c.start, c.end).map((f) => f.headDeg));
    console.log(`       ${label}: peak head motion during the gesture ${visible.toFixed(2)} deg/frame (visible gesture expected)`);
  } else {
    const intr = seamWindow(c, 1.0 - 0.1, 1.0 + 0.5);
    chk(intr.max <= 40, `A4 ${label} interrupt peak ${intr.max.toFixed(2)} deg/frame (<= 40) @f${intr.at}`);
    // the base handoff must still happen: a thinking-clip action appears
    const switched = frames.slice(c.end, c.end + Math.ceil(0.5 / dt))
      .some((f) => f.loopW > 0 && f.settle === false && f.gesture === false);
    chk(switched, `A4 ${label}: base handed off to the state clip after the interrupt`);
  }
}

// ================= fixture 2: bored-gesture cadence (AVA-29 review) ========
console.log("== cadence: bored gestures need TRUE idle ==");
{
  const mk = () => {
    const r = buildRig(AFROMALE.char);
    const { clips: rb } = rebindClips(clips, r);
    return new BodyAnimator(r, rb, {
      animUrl: "x", idle: AFROMALE.idle, thinking: "", gestures: ["ArmStretch", "NailIdle"],
    });
  };
  const quiet = (a, s) => { for (let i = 0; i < Math.ceil(s / dt); i++) a.update(dt); };

  // C1 — a bored gesture fires after the full idle delay (not before)
  const a1 = mk();
  quiet(a1, GESTURE_IDLE_DELAY - 1);
  chk(!a1.gesture, `C1 nothing fires before the idle delay (${GESTURE_IDLE_DELAY - 1}s quiet)`);
  quiet(a1, 2);
  chk(!!a1.gesture, `C1 a bored gesture fires ~${GESTURE_IDLE_DELAY}s into true idle`);
  const fired = a1.gesture.getClip().name;
  quiet(a1, 12); // let it finish (cap 10s) + fade
  chk(!a1.gesture, `C1 ${fired} ended cleanly`);

  // C2 — speaking pauses AND resets the clock
  const a2 = mk();
  quiet(a2, GESTURE_IDLE_DELAY - 1);
  a2.setState("speaking");
  quiet(a2, 20);
  chk(!a2.gesture, "C2 no gesture during a 20s speaking stretch");
  a2.setState("idle");
  quiet(a2, GESTURE_IDLE_DELAY - 1);
  chk(!a2.gesture, "C2 the clock RESET on activity - nothing right after speaking ends");
  quiet(a2, 2);
  chk(!!a2.gesture, "C2 fires only after a full quiet stretch post-speaking");

  // C3 — listening (the user holds the mic) pauses AND resets the clock
  const a3 = mk();
  quiet(a3, GESTURE_IDLE_DELAY - 1);
  a3.setState("listening");
  quiet(a3, 30);
  chk(!a3.gesture, "C3 no gesture while the user holds the mic (30s)");
  a3.setState("idle");
  quiet(a3, GESTURE_IDLE_DELAY - 1);
  chk(!a3.gesture, "C3 the clock RESET on listening - nothing right after release");
  quiet(a3, 2);
  chk(!!a3.gesture, "C3 fires only after a full quiet stretch post-listening");

  // C4 — no thinking clip: the idle loop continues through thinking, and
  // thinking still gates gestures
  const a4 = mk();
  quiet(a4, GESTURE_IDLE_DELAY - 1);
  a4.setState("thinking");
  quiet(a4, 10);
  chk(!a4.gesture, "C4 no gesture while thinking");
  chk(a4.phaseLabel === `loop:${AFROMALE.idle}`,
    `C4 thinking with no thinking clip stays on the idle loop (${a4.phaseLabel})`);
}

// ================= fixture 3: guards (bad wirings, no cycles) ===============
console.log("== guards: bad wirings are rejected loudly ==");
{
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => { warns.push(a.join(" ")); origWarn(...a); };
  try {
    const r2 = buildRig(AFROMALE.char);
    const { clips: rb2 } = rebindClips(clips, r2);
    // DwarfIdle is the IDLE clip but wired as a gesture — the
    // base-never-additive guard must reject it. Sitting is wired though it
    // has no _Add variant and is no base clip — warn + skip. ArmStretch is
    // the valid one.
    const a2 = new BodyAnimator(r2, rb2, {
      animUrl: "x", idle: "DwarfIdle", thinking: "",
      gestures: ["ArmStretch", "DwarfIdle", "Sitting"],
    });
    chk(a2.gesturesAdditive === true && a2.gestureClips.length === 1
      && a2.gestureClips[0].name === "ArmStretch_Add",
      "G only the valid additive gesture survives: [ArmStretch_Add]");
    chk(warns.some((w) => /DwarfIdle.*base clip/.test(w)),
      "G base-clip gesture rejected with a warning (DwarfIdle is idle here)");
    chk(warns.some((w) => /Sitting.*_Add.*variant/.test(w)),
      "G missing-variant gesture skipped with a warning (Sitting has no _Add)");
  } finally {
    console.warn = origWarn;
  }
}

// ================= fixture 4: Matt — the bridge path unchanged ==============
console.log("== Matt: bridge path unchanged (both branches covered) ==");
{
  const r = buildRig("public/characters/Matt/Matt.glb");
  const mc = await loadClips("public/characters/Matt/MattAnimations.glb");
  const { clips: mrb } = rebindClips(mc, r);
  const m = new BodyAnimator(r, mrb, {
    animUrl: "x", idle: "Still", thinking: "Distracted", gestures: ["NeckStretch"],
  });
  chk(m.gesturesAdditive === false, "M0 Matt stays on the bridge path (no _Add variants)");
  const still = mrb.find((c) => c.name === "Still");
  const bridged = m.gestureClips[0];
  const g0 = poseGapTo(bridged, still, 0);
  const g1 = poseGapTo(bridged, still, bridged.duration);
  chk(g0 <= 2 && g1 <= 2,
    `M0 bridged NeckStretch still lands on Still@t0: ${g0.toFixed(2)}deg/${g1.toFixed(2)}deg (<= 2deg)`);
}

console.log(failures === 0 ? "\nAVA-29 PASS: additive layers gate green" : `\nAVA-29 FAIL: ${failures} check(s) failed`);
process.exit(failures === 0 ? 0 : 1);
