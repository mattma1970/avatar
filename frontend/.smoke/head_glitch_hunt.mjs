/**
 * AVA-22 review bug hunt: "right at the end of the return to idle, a few
 * frames where the head glitches."
 *
 * Reproduces the FULL head pipeline headlessly: real Matt rig hierarchy
 * (bind pose from the GLB JSON) + real clips through the (bridged)
 * BodyAnimator + the real GazeController with the app's home camera —
 * the same update order as ARKitGLBAvatar.update (mixer -> gaze).
 * Sway is excluded by construction (a pure function of elapsed time on
 * the pivot — continuous).
 *
 * Tracks the HEAD bone's local + world quaternion per frame across a
 * forced NeckStretch: tail warp -> clip end -> settle -> pure idle, and
 * flags few-frame discontinuities.
 */
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { BodyAnimator, rebindClips } from "./bodyAnimation.bundle.mjs";
import { GazeController } from "./gaze.bundle.mjs";

const GESTURE = "NeckStretch";

// --- real rig (gaze_smoke.mjs pattern) ----------------------------------------
const charJson = JSON.parse(
  readFileSync("public/characters/Matt/Matt.glb").slice(20, 20 + (() => {
    const b = readFileSync("public/characters/Matt/Matt.glb"); return b.readUInt32LE(12);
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
  loader.parse(readFileSync("public/characters/Matt/MattAnimations.glb").buffer, "",
    (g) => res(g.animations), rej));
const { clips: rebound } = rebindClips(clips, root);
const animator = new BodyAnimator(root, rebound, {
  animUrl: "x", idle: "Still", thinking: "Distracted", gestures: [GESTURE],
});

// --- gaze: camera at the app's home pose, rig lifted to the app's eye line --
const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 50);
camera.position.set(0, 1.5, 1.05); // scene.ts HOME_POS
root.position.y += (1.47 - 1.71);
const gaze = new GazeController(root, []);
gaze.setCamera(camera);
gaze.setConfig({ auto: true, headYaw: 0, headPitch: 0, eyeYaw: 0, eyePitch: 0 });

// --- per-frame trace ------------------------------------------------------------
const dt = 1 / 60;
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
  });
  T += dt;
};

for (let i = 0; i < 1.5 * 60; i++) stepFrame(); // warm-up idle + gaze settle

// pristine bind pose of the head (the rig's GLB node rotation, pre-animation)
const bindHeadQ = head.quaternion.clone();
// head quaternion sources for the boundary comparison
const clipStill = rebound.find((c) => c.name === "Still");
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

animator.startGesture();
for (let i = 0; i < 8 * 60; i++) stepFrame(); // gesture (3.2s) + return + settle + idle

// --- mechanism identification: what is the mixer actually writing? -----------
console.log("\nboundary pose forensics (angle of the actual written head vs candidates, deg):");
const endI = frames.map((f) => f.gesture).lastIndexOf(true);
for (let i = endI + 1; i <= endI + 8; i++) {
  const f = frames[i];
  const idleTwin = stillHeadAt(f.innT);
  const w = f.innW;
  const correct = new THREE.Quaternion()
    .slerpQuaternions(gestureEndHead, idleTwin, Math.min(1, w / Math.max(outWTotal(f), w)));
  const D = (q) => THREE.MathUtils.radToDeg(f.preQ.angleTo(q)).toFixed(2).padStart(6);
  console.log(`  f${i} innW ${w.toFixed(3)} innT ${f.innT.toFixed(3)} | vs gestureEnd ${D(gestureEndHead)} | vs idleTwin@t ${D(idleTwin)} | vs bind ${D(bindHeadQ)} | vs 50/50 ${D(new THREE.Quaternion().slerpQuaternions(gestureEndHead, idleTwin, 0.5))} | vs rawNeckEnd ${D(sampleHead(clipRawNeck, clipRawNeck.duration))}`);
}
function outWTotal(f) { return f.outW >= 0 ? f.outW : 1; }


// --- analysis --------------------------------------------------------------------
const endIdx = frames.map((f) => f.gesture).lastIndexOf(true);
const settleEndIdx = frames.map((f) => f.settle).lastIndexOf(true);
console.log(`gesture ends at frame ${endIdx} (t=${frames[endIdx].t.toFixed(2)}s); settle ends at frame ${settleEndIdx}`);

// print the trace around the return's end: last 1.0s of clip + settle + 0.5s
const from = Math.max(0, endIdx - 60), to = Math.min(frames.length - 1, settleEndIdx + 30);
let maxHead = 0, maxHeadAt = -1;
for (let i = from; i <= to; i++) {
  const f = frames[i];
  if (f.headLocalDeg > maxHead) { maxHead = f.headLocalDeg; maxHeadAt = i; }
}
console.log(`max head local motion in the return window: ${maxHead.toFixed(2)} deg/frame at frame ${maxHeadAt} (t=${frames[maxHeadAt]?.t.toFixed(2)}s)`);
console.log("\nper-frame around the boundary: observed | mixer | gaze writes (deg/frame) + eye angles + saccade state");
for (let i = from; i <= to; i++) {
  const f = frames[i];
  const mark = f.headLocalDeg > 1.5 ? "  <<<" : "";
  console.log(`  f${i} t=${f.t.toFixed(3)} ${f.gesture ? "G" : "."}${f.settle ? "S" : "."} | obs ${f.headLocalDeg.toFixed(2).padStart(5)} | mix ${f.mixerHead.toFixed(2).padStart(5)} | gaze ${f.gazeHead.toFixed(2).padStart(5)} | eyeYaw ${f.eyeYaw.toFixed(1).padStart(6)} eyePitch ${f.eyePitch.toFixed(1).padStart(6)} | innW ${f.innW.toFixed(3)} outW ${f.outW.toFixed(3)} innT ${f.innT.toFixed(3)} | sac ${f.sac.toFixed(1)} next ${f.sacNext.toFixed(2)} hold ${f.sacHold.toFixed(2)}${mark}`);
}

// hard evidence gate: a "few frames glitch" = head local spike well above the
// local neighborhood. Compare each frame's head motion to its 12-frame median.
const neighbors = (i) => frames.slice(Math.max(from, i - 12), Math.min(to, i + 12) + 1)
  .map((f) => f.headLocalDeg).sort((a, b) => a - b);
let glitch = null;
for (let i = from; i <= to; i++) {
  const med = neighbors(i)[Math.floor(neighbors(i).length / 2)];
  if (frames[i].headLocalDeg > Math.max(1.5, med * 3 + 0.8)) { glitch = i; break; }
}
if (glitch !== null) {
  console.error(`\nHEAD GLITCH REPRODUCED: frame ${glitch} (t=${frames[glitch].t.toFixed(3)}s) — head local ${frames[glitch].headLocalDeg.toFixed(2)} deg/frame vs neighborhood median`);
  process.exit(1);
}
console.log("\nno few-frame head discontinuity detected in the return window");
