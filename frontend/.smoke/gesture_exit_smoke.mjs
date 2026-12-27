/**
 * AVA-21 regression smoke: gesture exits must SETTLE into idle, not snap.
 *
 * Drives the REAL BodyAnimator (bundled from src/avatar/bodyAnimation.ts)
 * against the REAL Matt clips on the fake rig (body_smoke.mjs pattern).
 * A single deterministic gesture (NeckStretch — the worst case measured:
 * exit implied velocity 3.4x its own peak) is forced, driven to natural
 * completion, and the exit window is measured against the AC in AVA-21:
 *
 *   1. settle window >= 0.8 s   (motion above the idle baseline after exit)
 *   2. exit peak <= 2x the gesture clip's own intra-clip peak (deg/frame)
 *   3. seam continuity: no velocity step > 4 deg/frame at either end
 *
 * RED on main (0.4 s constant-velocity blend from a clamped pose):
 * measured ~24 deg/frame constant vs NeckStretch's own ~7.2 deg/frame peak,
 * settle ~0.4 s, and ~23 deg/frame steps at both seams.
 */
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { BodyAnimator, rebindClips } from "./bodyAnimation.bundle.mjs";

const animPath = "public/characters/Matt/MattAnimations.glb";
const charPath = "public/characters/Matt/Matt.glb";
const GESTURE = "NeckStretch";

// --- rig + clips exactly as body_smoke.mjs -----------------------------------
const parseGlbJson = (p) => {
  const buf = readFileSync(p);
  return JSON.parse(buf.slice(20, 20 + buf.readUInt32LE(12)).toString("utf8"));
};
const charNodes = parseGlbJson(charPath).nodes.map((n) => n.name);
const root = new THREE.Group();
root.name = "Scene";
for (const name of charNodes) { const o = new THREE.Bone(); o.name = name; root.add(o); }

const loader = new GLTFLoader();
loader.setDRACOLoader({ preload() {}, decodeGeometry: async (b, cb) => cb({}) });
const clips = await new Promise((res, rej) =>
  loader.parse(readFileSync(animPath).buffer, "", (g) => res(g.animations), rej));
const { clips: rebound } = rebindClips(clips, root);

const animator = new BodyAnimator(root, rebound, {
  animUrl: "/characters/Matt/MattAnimations.glb",
  idle: "Still",
  thinking: "Distracted",
  gestures: [GESTURE], // deterministic: exactly one candidate
});

// --- helpers ------------------------------------------------------------------
const dt = 1 / 60;
const bones = [...root.children];
let prev = bones.map((b) => b.quaternion.clone());
/** One update step; returns total bone motion this frame, deg. */
const stepFrame = () => {
  animator.update(dt);
  let deg = 0;
  bones.forEach((b, i) => {
    deg += THREE.MathUtils.radToDeg(b.quaternion.angleTo(prev[i]));
    prev[i].copy(b.quaternion);
  });
  return deg;
};

/** The gesture clip's own intra-clip peak, deg/frame — sampled off the raw
 *  keyframe tracks (no mixer, no entry blend) so it is implementation-free. */
const gestureClip = rebound.find((c) => c.name === GESTURE);
const interpCache = new Map();
const sampleClipPose = (clip, t) => {
  const pose = new Map();
  for (const track of clip.tracks) {
    if (!track.name.endsWith(".quaternion")) continue;
    const node = track.name.slice(0, track.name.lastIndexOf("."));
    let it = interpCache.get(track);
    if (!it) { it = track.createInterpolant(); interpCache.set(track, it); }
    const tt = Math.min(t, track.times[track.times.length - 1]);
    pose.set(node, new THREE.Quaternion().fromArray(it.evaluate(tt)));
  }
  return pose;
};
let clipPeak = 0;
{
  let before = sampleClipPose(gestureClip, 0);
  for (let t = dt; t <= gestureClip.duration + 1e-9; t += dt) {
    const now = sampleClipPose(gestureClip, t);
    let d = 0;
    for (const [n, q] of now) d += THREE.MathUtils.radToDeg(q.angleTo(before.get(n)));
    clipPeak = Math.max(clipPeak, d);
    before = now;
  }
}

// --- 1. idle baseline (warm past the T-pose settle, then 2 s pure idle) ------
for (let i = 0; i < 2 * 60; i++) stepFrame(); // constructor's T-pose -> idle settle
const idleV = [];
for (let i = 0; i < 2 * 60; i++) idleV.push(stepFrame());
idleV.sort((a, b) => a - b);
const baseline = idleV[Math.floor(idleV.length * 0.95)];
console.log(`idle baseline (p95): ${baseline.toFixed(2)} deg/frame | ${GESTURE} clip peak: ${clipPeak.toFixed(2)} deg/frame`);

// --- 2. force the gesture and run it to NATURAL completion -------------------
// (startGesture is TS-private; plain JS at runtime — body_smoke precedent.)
animator.startGesture();
if (!animator.gesture) throw new Error("forced gesture did not start");
const v = [];
const hadGesture = [];
while (v.length < (gestureClip.duration + 4) * 60) {
  hadGesture.push(!!animator.gesture);
  v.push(stepFrame());
  if (v.length > 1 && !hadGesture[v.length - 1] && hadGesture[v.length - 2]) {
    // gesture ended this frame; capture 2.5 s of exit + settle, then stop
    for (let k = 0; k < 2.5 * 60; k++) { hadGesture.push(false); v.push(stepFrame()); }
    break;
  }
}
const gestureEndIdx = hadGesture.lastIndexOf(true);
if (gestureEndIdx < 0) throw new Error("gesture never ran");
const exitStart = gestureEndIdx + 1;
const seriesPeak = Math.max(...v.slice(24, gestureEndIdx - 24)); // intra-clip only (skip entry + end blend)
console.log(`gesture frames: ${gestureEndIdx + 1} (${GESTURE} ${gestureClip.duration.toFixed(2)}s); series peak (intra-clip) ${seriesPeak.toFixed(2)} deg/frame`);

// --- 3. exit metrics -----------------------------------------------------------
const threshold = Math.max(1.0, baseline * 1.5);
const window = v.slice(exitStart, exitStart + Math.floor(2.0 * 60));
const exitPeak = Math.max(...window);
let settleEnd = exitStart; // last frame above threshold in the 2 s window
for (let i = window.length - 1; i >= 0; i--) {
  if (window[i] > threshold) { settleEnd = exitStart + i; break; }
}
const settleDur = (settleEnd - exitStart + 1) / 60;
const seamA = Math.abs((v[exitStart] ?? 0) - v[gestureEndIdx]);
const seamB = Math.abs((v[settleEnd + 1] ?? 0) - v[settleEnd]);

console.log(`EXIT: settle ${(settleDur * 1000).toFixed(0)} ms (>= 800) | peak ${exitPeak.toFixed(2)} deg/frame (<= ${(2 * clipPeak).toFixed(2)}) | seams A ${seamA.toFixed(2)} B ${seamB.toFixed(2)} (<= 4.00)`);

// --- 4. AC assertions (AVA-21) --------------------------------------------------
const failures = [];
if (settleDur < 0.8) failures.push(`settle window ${settleDur.toFixed(2)}s < 0.8s`);
if (exitPeak > 2 * clipPeak) failures.push(`exit peak ${exitPeak.toFixed(2)} > 2x clip peak ${(2 * clipPeak).toFixed(2)} deg/frame`);
if (seamA > 4) failures.push(`seam A step ${seamA.toFixed(2)} > 4 deg/frame`);
if (seamB > 4) failures.push(`seam B step ${seamB.toFixed(2)} > 4 deg/frame`);
if (failures.length) {
  console.error("AVA-21 FAIL: " + failures.join("; "));
  process.exit(1);
}
console.log("AVA-21 PASS: gesture exit settles into idle (window, velocity, seams all within AC)");
