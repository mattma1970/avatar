/**
 * AVA-21 regression smoke: gesture exits must SETTLE into idle, not snap.
 *
 * Drives the REAL BodyAnimator (bundled from src/avatar/bodyAnimation.ts)
 * against the REAL Matt clips on the fake rig (body_smoke.mjs pattern).
 * A single deterministic gesture (NeckStretch — the worst case measured:
 * exit implied velocity 3.4x its own peak) is forced, driven to natural
 * completion, and the exit window is measured against the AVA-21 AC:
 *
 *   1. settle window >= 0.8 s   (motion above the idle baseline after exit)
 *   2. exit peak <= 2x the gesture clip's own intra-clip peak (deg/frame)
 *   3. seam continuity: no velocity step > 4 deg/frame at either end
 *
 * THREE cycles — the action cache reuses clip actions, so a gesture's
 * SECOND+ use must behave like its first. Regression (PR #3 review bug):
 * a settle that left the outgoing action's BASE weight at ~0 made every
 * later use of that clip invisible (fadeIn multiplies the base weight):
 * frozen rest-pose body for the gesture's duration — and in the real
 * scene, where the gaze layer writes the head additively over the
 * mixer's writes, the silent mixer sent the head offset runaway
 * (violent ~2 s spin, Swipe's duration). Cycle 2/3 asserts the gesture
 * body actually animates, which catches the poisoning directly.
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

// --- 2. one forced gesture -> natural completion -> settle, per cycle --------
/** Force the gesture, run it to natural completion, measure body + exit. */
const runGestureCycle = (label) => {
  for (let i = 0; i < 2 * 60; i++) stepFrame(); // let any prior settle finish
  animator.startGesture(); // TS-private; plain JS at runtime (body_smoke precedent)
  if (!animator.gesture) throw new Error(`${label}: forced gesture did not start`);
  const v = [], had = [];
  while (v.length < (gestureClip.duration + 4) * 60) {
    had.push(!!animator.gesture);
    v.push(stepFrame());
    if (v.length > 1 && !had[v.length - 1] && had[v.length - 2]) {
      // gesture ended this frame; capture 2 s of exit + settle, then stop
      for (let k = 0; k < 2.0 * 60; k++) { had.push(false); v.push(stepFrame()); }
      break;
    }
  }
  const end = had.lastIndexOf(true);
  if (end < 0) throw new Error(`${label}: gesture never ran`);
  const exitStart = end + 1;

  // Visibility: the gesture body (past the 0.6 s entry blend) must ANIMATE.
  // An invisible gesture = the frozen rest-pose bug (base-weight poisoning).
  const bodyStart = Math.min(end - 2, Math.floor(0.6 * 60));
  const bodyPeak = end - bodyStart > 12 ? Math.max(...v.slice(bodyStart, end - 1)) : 0;

  const window = v.slice(exitStart, exitStart + Math.floor(2.0 * 60));
  const exitPeak = Math.max(...window);
  const threshold = Math.max(1.0, baseline * 1.5);
  let settleEnd = exitStart;
  for (let i = window.length - 1; i >= 0; i--) {
    if (window[i] > threshold) { settleEnd = exitStart + i; break; }
  }
  const settleDur = (settleEnd - exitStart + 1) / 60;
  const seamA = Math.abs((v[exitStart] ?? 0) - v[end]);
  const seamB = Math.abs((v[settleEnd + 1] ?? 0) - v[settleEnd]);
  console.log(`${label}: bodyPeak ${bodyPeak.toFixed(2)} (visible >= ${Math.max(1.5 * baseline, 3).toFixed(2)}) | settle ${(settleDur * 1000).toFixed(0)} ms | exitPeak ${exitPeak.toFixed(2)} (<= ${(2 * clipPeak).toFixed(2)}) | seams ${seamA.toFixed(2)}/${seamB.toFixed(2)} (<= 4)`);
  return { label, bodyPeak, settleDur, exitPeak, seamA, seamB };
};

// --- 3. three cycles + AC assertions ------------------------------------------
const failures = [];
for (let cycle = 1; cycle <= 3; cycle++) {
  const m = runGestureCycle(`cycle ${cycle}`);
  if (m.bodyPeak < Math.max(1.5 * baseline, 3.0)) {
    failures.push(`${m.label}: gesture body motion ${m.bodyPeak.toFixed(2)} deg/frame — INVISIBLE gesture (base-weight poisoning: reused clip contributes ~0)`);
  }
  if (m.settleDur < 0.8) failures.push(`${m.label}: settle window ${m.settleDur.toFixed(2)}s < 0.8s`);
  if (m.exitPeak > 2 * clipPeak) failures.push(`${m.label}: exit peak ${m.exitPeak.toFixed(2)} > 2x clip peak ${(2 * clipPeak).toFixed(2)} deg/frame`);
  if (m.seamA > 4 || m.seamB > 4) failures.push(`${m.label}: seam steps ${m.seamA.toFixed(2)}/${m.seamB.toFixed(2)} > 4 deg/frame`);
}

if (failures.length) {
  console.error("AVA-21 FAIL: " + failures.join("; "));
  process.exit(1);
}
console.log("AVA-21 PASS: all 3 gesture cycles visible + settle within AC (window, velocity, seams)");
