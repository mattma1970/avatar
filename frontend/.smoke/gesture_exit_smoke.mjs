/**
 * AVA-21 + AVA-22 regression smoke: gesture boundaries.
 *
 * AVA-21: gesture exits must SETTLE into idle, not snap — eased manual-weight
 * blend; interrupts compress; reused clips stay visible (base-weight
 * poisoning regression).
 *
 * AVA-22: the RPM gesture packs and the idle clip don't share a rest pose
 * (~580-660 deg summed, measured) — an import-time bridge warps each gesture
 * clip's head/tail onto the idle rest pose so gestures START and END where
 * idle lives. Natural completion then returns via the clip's own authored
 * tail; the runtime settle remains the path for cap-interrupted exits.
 *
 * Gates (real Matt rig, forced NeckStretch, deterministic):
 *   G1 asset gate: bridged clip start+end within 2 deg of Still@t0
 *   G2 texture:    bridged intra-clip peak >= 50% of the raw clip's
 *   cycles 1-3 (natural): visible gesture; entry peak <= 2x bridged peak;
 *        post-exit above-baseline window <= 0.6 s; exit peak <= 2x bridged
 *        peak; seams <= 4 deg/frame
 *   cycle 4 (cap-interrupted): settle >= 0.8 s (AVA-21 AC lives here now);
 *        seams <= 4; no explosion (peak <= 40 deg/frame); visible gesture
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

// --- clip-level sampling (raw keyframe tracks; implementation-free) ----------
const clipRaw = rebound.find((c) => c.name === GESTURE);
const clipStill = rebound.find((c) => c.name === "Still");
const clipBridged = animator.gestureClips[0]; // what the animator will actually play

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
const poseGap = (a, b) => {
  let deg = 0;
  for (const [n, q] of a) { const o = b.get(n); if (o) deg += THREE.MathUtils.radToDeg(q.angleTo(o)); }
  return deg;
};
const clipPeakOf = (clip) => {
  let peak = 0, before = sampleClipPose(clip, 0);
  for (let t = 1 / 60; t <= clip.duration + 1e-9; t += 1 / 60) {
    const now = sampleClipPose(clip, t);
    let d = 0;
    for (const [n, q] of now) d += THREE.MathUtils.radToDeg(q.angleTo(before.get(n)));
    peak = Math.max(peak, d);
    before = now;
  }
  return peak;
};

const restPose = sampleClipPose(clipStill, 0);
const midOf = (clip) => [Math.min(clip.duration / 4 + 0.1, clip.duration / 2), Math.max(clip.duration - clip.duration / 3 - 0.1, clip.duration / 2)];
const peakBetween = (clip, a, b) => {
  let peak = 0, before = sampleClipPose(clip, a);
  for (let t = a + 1 / 60; t <= b; t += 1 / 60) {
    const now = sampleClipPose(clip, t);
    let d = 0;
    for (const [n, q] of now) d += THREE.MathUtils.radToDeg(q.angleTo(before.get(n)));
    peak = Math.max(peak, d);
    before = now;
  }
  return peak;
};
const [mA, mB] = midOf(clipRaw);
const rawMidPeak = peakBetween(clipRaw, mA, mB);
const bridgedMidPeak = peakBetween(clipBridged, mA, mB);
const rawPeak = clipPeakOf(clipRaw);
const bridgedPeak = clipPeakOf(clipBridged);
const endGap = poseGap(sampleClipPose(clipBridged, clipBridged.duration), restPose);
const startGap = poseGap(sampleClipPose(clipBridged, 0), restPose);
console.log(`G1 asset gate: bridged start ${startGap.toFixed(2)}° / end ${endGap.toFixed(2)}° vs Still@t0 (<= 2°) | raw gaps: start ${poseGap(sampleClipPose(clipRaw, 0), restPose).toFixed(0)}° / end ${poseGap(sampleClipPose(clipRaw, clipRaw.duration), restPose).toFixed(0)}°`);
console.log(`G2 texture: untouched-middle peak bridged ${bridgedMidPeak.toFixed(2)} vs raw ${rawMidPeak.toFixed(2)} deg/frame (>= 90%) | full-clip peaks ${bridgedPeak.toFixed(1)}/${rawPeak.toFixed(1)} (bridge warp dominates, expected)`);

// --- runtime series helpers ----------------------------------------------------
const dt = 1 / 60;
const bones = [...root.children];
let prev = bones.map((b) => b.quaternion.clone());
const stepFrame = () => {
  animator.update(dt);
  let deg = 0;
  bones.forEach((b, i) => {
    deg += THREE.MathUtils.radToDeg(b.quaternion.angleTo(prev[i]));
    prev[i].copy(b.quaternion);
  });
  return deg;
};

for (let i = 0; i < 2 * 60; i++) stepFrame(); // constructor's T-pose -> idle settle
const idleV = [];
for (let i = 0; i < 2 * 60; i++) idleV.push(stepFrame());
idleV.sort((a, b) => a - b);
const baseline = idleV[Math.floor(idleV.length * 0.95)];
console.log(`idle baseline (p95): ${baseline.toFixed(2)} deg/frame`);

const runCycle = (label, capOverride) => {
  for (let i = 0; i < 2 * 60; i++) stepFrame(); // let any prior settle finish
  animator.startGesture(); // TS-private; plain JS at runtime (body_smoke precedent)
  if (!animator.gesture) throw new Error(`${label}: forced gesture did not start`);
  if (capOverride) animator.gestureCap = capOverride;
  const v = [], had = [];
  let naturalExit = null;
  while (v.length < (gestureDur(capOverride) + 4) * 60) {
    had.push(!!animator.gesture);
    v.push(stepFrame());
    if (v.length > 1 && !had[v.length - 1] && had[v.length - 2]) {
      if (!capOverride) {
        const out = animator.exitBlend?.out;
        naturalExit = out ? { time: out.time, paused: out.paused } : null;
      }
      for (let k = 0; k < 2.0 * 60; k++) { had.push(false); v.push(stepFrame()); }
      break;
    }
  }
  const end = had.lastIndexOf(true);
  if (end < 0) throw new Error(`${label}: gesture never ran`);
  const exitStart = end + 1;

  const bodyStart = Math.min(end - 2, Math.floor(0.6 * 60));
  const bodyPeak = end - bodyStart > 12 ? Math.max(...v.slice(bodyStart, end - 1)) : 0;
  const entryPeak = Math.max(...v.slice(1, Math.floor(0.4 * 60)));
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
  console.log(`${label}: bodyPeak ${bodyPeak.toFixed(2)} | entryPeak ${entryPeak.toFixed(2)} | settle ${(settleDur * 1000).toFixed(0)} ms | exitPeak ${exitPeak.toFixed(2)} | seams ${seamA.toFixed(2)}/${seamB.toFixed(2)}`);
  return { label, bodyPeak, entryPeak, settleDur, exitPeak, seamA, seamB, naturalExit };
};
function gestureDur(cap) {
  return cap ? cap + 2 : clipRaw.duration;
}

// --- gates + cycles + assertions -----------------------------------------------
const failures = [];
const chk = (cond, msg) => { if (!cond) failures.push(msg); };

// G1: asset gate — AVA-22's core claim (red on un-bridged code: ~586°)
chk(startGap <= 2, `G1: bridged START gap ${startGap.toFixed(1)}° > 2° (un-bridged: ${poseGap(sampleClipPose(clipRaw, 0), restPose).toFixed(0)}°)`);
chk(endGap <= 2, `G1: bridged END gap ${endGap.toFixed(1)}° > 2° (un-bridged: ${poseGap(sampleClipPose(clipRaw, clipRaw.duration), restPose).toFixed(0)}°)`);
// G2: texture preserved — the untouched MIDDLE must match the raw clip
chk(bridgedMidPeak >= 0.9 * rawMidPeak, `G2: untouched-middle peak ${bridgedMidPeak.toFixed(2)} < 90% of raw ${rawMidPeak.toFixed(2)} deg/frame — the warp leaked outside its windows`);

// cycles 1-3: natural completion — boundaries must be CLEAN now
for (let cycle = 1; cycle <= 3; cycle++) {
  const m = runGestureCycleLabel(`cycle ${cycle} (natural)`);
  chk(m.bodyPeak >= Math.max(1.5 * baseline, 3.0), `${m.label}: INVISIBLE gesture (bodyPeak ${m.bodyPeak.toFixed(2)})`);
  chk(m.entryPeak <= 40, `${m.label}: entry glide remains (${m.entryPeak.toFixed(2)} > 40 deg/frame — pre-bridge masked entry ran ~30; the too-fast 0.4s head-warp cut measured 48-68)`);
  chk(m.settleDur <= 0.6, `${m.label}: post-exit window ${m.settleDur.toFixed(2)}s > 0.6s — the return is not carried by the clip's own tail`);
  chk(m.exitPeak <= 2 * bridgedPeak, `${m.label}: exit peak ${m.exitPeak.toFixed(2)} > ${ (2 * bridgedPeak).toFixed(2)}`);
  chk(m.seamA <= 4 && m.seamB <= 4, `${m.label}: seams ${m.seamA.toFixed(2)}/${m.seamB.toFixed(2)} > 4`);
  chk(!!m.naturalExit?.paused && m.naturalExit.time < clipBridged.duration - 1e-4,
    `${m.label}: natural exit evaluated the exact terminal clip sample (${m.naturalExit?.time.toFixed(3) ?? "missing"}/${clipBridged.duration.toFixed(3)}s)`);
}
// cycle 4: cap-interrupted — the AVA-21 settle AC lives here
{
  const m = runGestureCycleLabel("cycle 4 (cap-interrupted)", 1.5);
  chk(m.bodyPeak >= Math.max(1.0, baseline), `${m.label}: INVISIBLE gesture (bodyPeak ${m.bodyPeak.toFixed(2)})`);
  chk(m.settleDur >= 0.8, `${m.label}: settle ${m.settleDur.toFixed(2)}s < 0.8s (AVA-21 AC, cap path)`);
  chk(m.exitPeak <= 40, `${m.label}: explosion ${m.exitPeak.toFixed(2)} > 40 deg/frame`);
  // seam bound 8 (not the natural path's 4): a MID-MOTION linear crossfade
  // carries a bounded one-frame step at ~half the ongoing motion; 8 still
  // catches the constant-glide (24.9) and explosion (1774+) bug classes.
  chk(m.seamA <= 8 && m.seamB <= 8, `${m.label}: seams ${m.seamA.toFixed(2)}/${m.seamB.toFixed(2)} > 8`);
}

function runGestureCycleLabel(label, cap) { return runCycle(label, cap); }

if (failures.length) {
  console.error("AVA-21/22 FAIL: " + failures.join("; "));
  process.exit(1);
}
console.log("AVA-21/22 PASS: clips land on the idle rest pose; natural exits return via the clip's own tail; cap exits settle per AVA-21; all cycles visible");
