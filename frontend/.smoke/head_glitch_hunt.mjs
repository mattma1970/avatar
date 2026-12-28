/**
 * AVA-22 review bug hunt: "right at the end of the return to idle, a few
 * frames where the head glitches."
 *
 * Reproduces the FULL head pipeline headlessly: real character rig hierarchy
 * (bind pose from the GLB JSON) + real clips through the BodyAnimator (the
 * bridge path on Matt, the AVA-29 additive layers on AfroMale) + the real
 * GazeController with the app's home camera — the same update order as
 * ARKitGLBAvatar.update (mixer -> gaze). Sway is excluded by construction
 * (a pure function of elapsed time on the pivot — continuous).
 *
 * Tracks the HEAD bone's local + world quaternion per frame across a
 * forced gesture: tail warp -> clip end -> settle -> pure idle, and
 * flags few-frame discontinuities.
 */
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { BodyAnimator, rebindClips } from "./bodyAnimation.bundle.mjs";
import { GazeController } from "./gaze.bundle.mjs";

const GESTURE = process.argv[2] ?? "NeckStretch";

// --- per-character fixtures (the reported glitch is AfroMale's DwarfIdle) ---
const CHARS = {
  matt: {
    char: "public/characters/Matt/Matt.glb",
    anim: "public/characters/Matt/MattAnimations.glb",
    idle: "Still", thinking: "Distracted",
  },
  // AVA-29: AfroMale is the additive-path fixture — DwarfIdle is the BASE
  // loop, the bored gestures (ArmStretch/NailIdle) fire as additive layers
  // over it; no thinking clip (the idle loop continues through thinking).
  afromale: {
    char: "public/characters/AfroMale/AfroMale.glb",
    anim: "public/characters/AfroMale/AfroMale_additive.glb",
    idle: "DwarfIdle", thinking: "",
  },
};
const CH = CHARS[process.argv[4] ?? "matt"];

// --- real rig (gaze_smoke.mjs pattern) ----------------------------------------
const charJson = JSON.parse(
  readFileSync(CH.char).slice(20, 20 + (() => {
    const b = readFileSync(CH.char); return b.readUInt32LE(12);
  })()).toString("utf8"));
const nodes = charJson.nodes;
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
for (const s of charJson.scenes[charJson.scene ?? 0].nodes) root.add(buildNode(s));
const byName = new Map();
root.traverse((o) => { if (o.name) byName.set(o.name, o); });
const head = byName.get("Head");

const loader = new GLTFLoader();
loader.setDRACOLoader({ preload() {}, decodeGeometry: async (b, cb) => cb({}) });
const clips = await new Promise((res, rej) =>
  loader.parse(readFileSync(CH.anim).buffer, "",
    (g) => res(g.animations), rej));
const { clips: rebound } = rebindClips(clips, root);
const animator = new BodyAnimator(root, rebound, {
  animUrl: "x", idle: CH.idle, thinking: CH.thinking, gestures: [GESTURE],
});
const additive = animator.gesturesAdditive; // AVA-29: fixture path selector

// --- gaze: camera per the app's poses (argv: "home" | "far" | "left" | "right" | "high") --
const CAM = process.argv[3] ?? "home";
const CAM_POSES = {
  home: [0, 1.5, 1.05],      // scene.ts HOME_POS
  far: [0, 1.3, 2.8],        // zoomed out (full-body viewing)
  left: [-1.4, 1.4, 2.2],    // panned left
  right: [1.4, 1.4, 2.2],    // panned right
  high: [0, 1.9, 2.6],       // zoomed out + up
};
const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 50);
camera.position.fromArray(CAM_POSES[CAM] ?? CAM_POSES.home);
root.position.y += (1.47 - 1.71);
const gaze = new GazeController(root, []);
gaze.setCamera(camera);
gaze.setConfig({ auto: process.argv[5] !== "nogaze", headYaw: 0, headPitch: 0, eyeYaw: 0, eyePitch: 0 });

// --- per-frame trace ------------------------------------------------------------
const dt = Number(process.argv[6] ?? 1 / 60);
let T = 0;
const bones = [];
root.traverse((o) => { if (o.isBone) bones.push(o); });
let prevLocal = bones.map((b) => b.quaternion.clone());
let prevHeadW = head.getWorldQuaternion(new THREE.Quaternion());
const frames = []; // {t, headLocal, headWorld, body, gesture, settle, mixerHead, gazeHead, eyeYaw, eyePitch, sac, sacNext, sacHold}

const eyeFwd = () => {
  const d = new THREE.Vector3(0, 0, 1)
    .applyQuaternion(byName.get("RightEye").getWorldQuaternion(new THREE.Quaternion()));
  return { yaw: Math.atan2(d.x, d.z) * 180 / Math.PI, pitch: Math.asin(d.y) * 180 / Math.PI };
};

const stepFrame = () => {
  animator.update(dt);                       // 1. mixer writes bones
  const preQ = head.quaternion.clone();      // head as the mixer left it
  const eyeA = eyeFwd();                     // what gaze's curYaw will see
  gaze.update(dt, T, "idle");                // 2. gaze writes on top
  const mixerHead = THREE.MathUtils.radToDeg(preQ.angleTo(
    frames.length ? frames[frames.length - 1].preQ : preQ));
  const gazeHead = THREE.MathUtils.radToDeg(head.quaternion.angleTo(preQ));
  const innW = animator.current?.getEffectiveWeight() ?? -1;
  const outW = animator.exitBlend?.out.getEffectiveWeight() ?? -1;
  const innT = animator.current?.time ?? -1;
  root.updateMatrixWorld(true);              // 3. matrices for world reads
  let bodyDeg = 0;
  bones.forEach((b, i) => {
    bodyDeg += THREE.MathUtils.radToDeg(b.quaternion.angleTo(prevLocal[i]));
    prevLocal[i].copy(b.quaternion);
  });
  const headW = head.getWorldQuaternion(new THREE.Quaternion());
  const headLocalDeg = THREE.MathUtils.radToDeg(head.quaternion.angleTo(
    frames.length ? frames[frames.length - 1].postQ : head.quaternion));
  const headWorldDeg = THREE.MathUtils.radToDeg(headW.angleTo(prevHeadW));
  prevHeadW.copy(headW);
  frames.push({
    t: T, headLocalDeg, headWorldDeg, bodyDeg, mixerHead, gazeHead, innW, outW, innT,
    eyeYaw: eyeA.yaw, eyePitch: eyeA.pitch,
    sac: gaze.sYaw, sacNext: gaze.sacNext, sacHold: gaze.sacHold,
    preQ, postQ: head.quaternion.clone(),
    gesture: !!animator.gesture, settle: !!animator.exitBlend,
    exitOutTime: animator.exitBlend?.out.time ?? -1,
    exitOutPaused: animator.exitBlend?.out.paused ?? false,
    actions: [...animator.actions.values()].filter((a) => a.isRunning() || a.getEffectiveWeight() > 0.001)
      .map((a) => `${a.getClip().name}@${a.time.toFixed(3)} w${a.getEffectiveWeight().toFixed(3)}${a.paused ? "P" : ""}`),
  });
  T += dt;
};

for (let i = 0; i < Math.ceil(1.5 / dt); i++) stepFrame(); // warm-up idle + gaze settle

// pristine bind pose of the head (the rig's GLB node rotation, pre-animation)
const bindHeadQ = head.quaternion.clone();
// head quaternion sources for the boundary comparison
const clipStill = rebound.find((c) => c.name === CH.idle);
const bridged = animator.gestureClips[0];
const headTrackOf = (clip) => clip.tracks.find((t) => t.name.endsWith("Head.quaternion"));
const sampleHead = (clip, t) => {
  const tr = headTrackOf(clip);
  const it = tr.createInterpolant();
  const tt = Math.min(t, tr.times[tr.times.length - 1]);
  return new THREE.Quaternion().fromArray(it.evaluate(tt));
};
const gestureEndHead = sampleHead(bridged, bridged.duration);
const stillHeadAt = (t) => sampleHead(clipStill, t);
// head track of the ORIGINAL (un-bridged) NeckStretch for reference
const clipRawNeck = rebound.find((c) => c.name === GESTURE);

const cycles = Number(process.argv[7] ?? 1);
const traceLen = Math.ceil((animator.gestureClips[0].duration + 6) / dt);
for (let cycle = 0; cycle < cycles; cycle++) {
  animator.startGesture();
  animator.nextGestureIn = 1e9; // keep the test's forced cycle count deterministic
  for (let i = 0; i < traceLen; i++) stepFrame(); // gesture + return + settle + idle
  if (cycle + 1 < cycles) {
    for (let i = 0; i < Math.ceil(15 / dt); i++) stepFrame(); // earliest real scheduler gap
  }
}

// --- mechanism identification: what is the mixer actually writing? -----------
// (Bridge path only: the slerp-forensics compare the written head against
// the bridged terminal pose and the idle twin. AVA-29 additive layers have
// no settle/crossfade to dissect — their boundary story is the spike gate.)
if (!additive) {
  console.log("\nboundary pose forensics (angle of the actual written head vs candidates, deg):");
  const endI = frames.map((f) => f.gesture).lastIndexOf(true);
  for (let i = endI + 1; i <= Math.min(endI + 8, frames.length - 1); i++) {
    const f = frames[i];
    const idleTwin = stillHeadAt(f.innT);
    const w = f.innW;
    const correct = new THREE.Quaternion()
      .slerpQuaternions(gestureEndHead, idleTwin, Math.min(1, w / Math.max(outWTotal(f), w)));
    const D = (q) => THREE.MathUtils.radToDeg(f.preQ.angleTo(q)).toFixed(2).padStart(6);
    console.log(`  f${i} innW ${w.toFixed(3)} innT ${f.innT.toFixed(3)} | vs gestureEnd ${D(gestureEndHead)} | vs idleTwin@t ${D(idleTwin)} | vs bind ${D(bindHeadQ)} | vs 50/50 ${D(new THREE.Quaternion().slerpQuaternions(gestureEndHead, idleTwin, 0.5))} | vs rawNeckEnd ${D(sampleHead(clipRawNeck, clipRawNeck.duration))}`);
  }
}
function outWTotal(f) { return f.outW >= 0 ? f.outW : 1; }


// --- analysis --------------------------------------------------------------------
const endIdx = frames.map((f) => f.gesture).lastIndexOf(true);
const settleEndIdx = frames.map((f) => f.settle).lastIndexOf(true);
console.log(`[cam=${CAM}] gesture ends at frame ${endIdx} (t=${frames[endIdx].t.toFixed(2)}s); settle ends at frame ${settleEndIdx}${additive ? " (additive: none expected)" : ""}`);
const gestureEnds = [];
for (let i = 0; i < frames.length; i++) {
  if (frames[i].gesture && !frames[i + 1]?.gesture) gestureEnds.push(i);
}
for (let cycle = 0; cycle < gestureEnds.length; cycle++) {
  const end = gestureEnds[cycle];
  const firstSettle = frames[end + 1];
  if (additive) {
    // AVA-29 invariants instead of the bridge freeze: the base loop never
    // stopped under the gesture, and no exitBlend settle was ever built.
    const start = Math.max(0, end - Math.ceil(animator.gestureClips[0].duration / dt));
    for (let i = start; i <= end; i++) {
      const baseLive = frames[i].actions.some((s) =>
        s.startsWith(CH.idle + "@") || (CH.thinking && s.startsWith(CH.thinking + "@")));
      if (!baseLive) {
        throw new Error(`cycle ${cycle + 1}: base loop "${CH.idle}" stopped during the additive gesture (frame ${i})`);
      }
      if (frames[i].settle) {
        throw new Error(`cycle ${cycle + 1}: additive gesture built an exitBlend settle (frame ${i})`);
      }
    }
    const stop = Math.min(frames.length - 1, end + Math.ceil(1.5 / dt));
    let localMax = 0, worldMax = 0;
    for (let i = Math.max(0, end - Math.ceil(1 / dt)); i <= stop; i++) {
      localMax = Math.max(localMax, frames[i].headLocalDeg);
      worldMax = Math.max(worldMax, frames[i].headWorldDeg);
    }
    console.log(`[cycle ${cycle + 1}] (additive) max head local/world around the exit: ${localMax.toFixed(2)}/${worldMax.toFixed(2)}°/frame`);
    continue;
  }
  if (!firstSettle?.exitOutPaused
      || firstSettle.exitOutTime >= animator.gestureClips[0].duration - 1e-4) {
    throw new Error(`cycle ${cycle + 1}: natural exit did not freeze before the terminal clip sample`);
  }
  const settleEnd = frames.findIndex((f, i) => i > end && !f.settle && frames[i - 1]?.settle);
  const stop = settleEnd >= 0 ? Math.min(frames.length - 1, settleEnd + Math.ceil(0.5 / dt)) : frames.length - 1;
  const start = Math.max(0, end - Math.ceil(1 / dt));
  let localMax = 0, worldMax = 0;
  for (let i = start; i <= stop; i++) {
    localMax = Math.max(localMax, frames[i].headLocalDeg);
    worldMax = Math.max(worldMax, frames[i].headWorldDeg);
  }
  console.log(`[cycle ${cycle + 1}] max head local/world: ${localMax.toFixed(2)}/${worldMax.toFixed(2)}°/frame`);
}

// print the trace around the return's end: last 1.0s of clip + settle + 0.5s
// (additive: no settle — show the exit fade window instead)
const from = Math.max(0, endIdx - Math.ceil(1 / dt));
const to = additive
  ? Math.min(frames.length - 1, endIdx + Math.ceil(1.5 / dt))
  : Math.min(frames.length - 1, settleEndIdx + Math.ceil(0.5 / dt));
let maxHead = 0, maxHeadAt = -1;
let maxHeadWorld = 0, maxHeadWorldAt = -1;
for (let i = from; i <= to; i++) {
  const f = frames[i];
  if (f.headLocalDeg > maxHead) { maxHead = f.headLocalDeg; maxHeadAt = i; }
  if (f.headWorldDeg > maxHeadWorld) { maxHeadWorld = f.headWorldDeg; maxHeadWorldAt = i; }
}
console.log(`max head local motion in the return window: ${maxHead.toFixed(2)} deg/frame at frame ${maxHeadAt} (t=${frames[maxHeadAt]?.t.toFixed(2)}s)`);
console.log(`max head WORLD motion in the return window: ${maxHeadWorld.toFixed(2)} deg/frame at frame ${maxHeadWorldAt} (t=${frames[maxHeadWorldAt]?.t.toFixed(2)}s)`);
console.log("\nper-frame around the boundary: observed | mixer | gaze writes (deg/frame) + eye angles + saccade state");
for (let i = from; i <= to; i++) {
  const f = frames[i];
  const mark = f.headLocalDeg > 1.5 ? "  <<<" : "";
  console.log(`  f${i} t=${f.t.toFixed(3)} ${f.gesture ? "G" : "."}${f.settle ? "S" : "."} | obs ${f.headLocalDeg.toFixed(2).padStart(5)} | mix ${f.mixerHead.toFixed(2).padStart(5)} | gaze ${f.gazeHead.toFixed(2).padStart(5)} | eyeYaw ${f.eyeYaw.toFixed(1).padStart(6)} eyePitch ${f.eyePitch.toFixed(1).padStart(6)} | innW ${f.innW.toFixed(3)} outW ${f.outW.toFixed(3)} innT ${f.innT.toFixed(3)} | sac ${f.sac.toFixed(1)} next ${f.sacNext.toFixed(2)} hold ${f.sacHold.toFixed(2)}${mark}`);
  if (f.actions.length > 1 || i >= endIdx && i <= endIdx + 6) console.log(`    actions: ${f.actions.join(" | ")}`);
}

// hard evidence gate (telemetry-parity threshold 0.5 deg/frame, ~10x the
// idle head baseline; a spike must ALSO be ~3x its local neighborhood so
// legitimate sustained clip motion — e.g. a head return inside the warp —
// is not flagged, only few-frame bursts against stillness)
const detectSpike = (field) => {
  const neighbors = (i) => frames.slice(Math.max(from, i - 12), Math.min(to, i + 12) + 1)
    .map((f) => f[field]).sort((a, b) => a - b);
  for (let i = from; i <= to; i++) {
    const around = neighbors(i);
    const med = around[Math.floor(around.length / 2)];
    if (frames[i][field] > Math.max(0.5, med * 3 + 0.2)) return { i, med };
  }
  return null;
};
const localGlitch = detectSpike("headLocalDeg");
const worldGlitch = detectSpike("headWorldDeg");
if (localGlitch || worldGlitch) {
  const g = localGlitch ?? worldGlitch;
  const field = localGlitch ? "local" : "WORLD";
  console.error(`\nHEAD GLITCH REPRODUCED (${field}): frame ${g.i} (t=${frames[g.i].t.toFixed(3)}s) — local ${frames[g.i].headLocalDeg.toFixed(2)} / world ${frames[g.i].headWorldDeg.toFixed(2)} deg/frame; neighborhood median ${g.med.toFixed(2)}`);
  process.exit(1);
}
console.log("\nno few-frame head discontinuity detected in local or world rotation");
