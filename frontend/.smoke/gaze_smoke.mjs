/**
 * Gaze smoke test: REAL Matt rig hierarchy (rebuilt from Matt.glb's node
 * tree with bind quaternions/translations) + REAL Still clip through the
 * BodyAnimator + the REAL GazeController, camera at the app's home pose
 * (0, 1.5, 1.05). Asserts the gaze lands on the camera, manual offsets do
 * what they say, and the morph fallback's sign mapping is right.
 */
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { BodyAnimator, rebindClips } from "./bodyAnimation.bundle.mjs";
import { GazeController, GAZE_SHAPES } from "./gaze.bundle.mjs";

// --- rebuild Matt's rig from the GLB JSON (bind pose, real hierarchy) -----
const charJson = JSON.parse(
  readFileSync("public/characters/Matt/Matt.glb").slice(20, 20 + (() => {
    const b = readFileSync("public/characters/Matt/Matt.glb"); return b.readUInt32LE(12);
  })()).toString("utf8"));
const nodes = charJson.nodes;

const built = new Map(); // gltf node index -> THREE.Object3D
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

// --- real Still clip through the real BodyAnimator -------------------------
const loader = new GLTFLoader();
loader.setDRACOLoader({ preload() {}, decodeGeometry: async (b, cb) => cb({}) });
const clips = await new Promise((res, rej) =>
  loader.parse(readFileSync("public/characters/Matt/MattAnimations.glb").buffer, "",
    (g) => res(g.animations), rej));
const { clips: rebound } = rebindClips(clips, root);
const anim = new BodyAnimator(root, rebound, {
  animUrl: "x", idle: "Still", thinking: "Distracted", gestures: [],
});

// --- camera at the app's home pose ------------------------------------------
const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 50);
camera.position.set(0, 1.5, 1.05); // scene.ts HOME_POS

// Helpers: gaze direction of the right eye + angle error vs a target dir.
const eyeR = byName.get("RightEye"), eyeL = byName.get("LeftEye"), head = byName.get("Head");
const gazeDir = (eye) =>
  new THREE.Vector3(0, 0, 1).applyQuaternion(eye.getWorldQuaternion(new THREE.Quaternion()));
const eyeMid = () => eyeR.getWorldPosition(new THREE.Vector3())
  .add(eyeL.getWorldPosition(new THREE.Vector3())).multiplyScalar(0.5);
const errToCamera = () => {
  const d = gazeDir(eyeR);
  const to = camera.position.clone().sub(eyeMid()).normalize();
  return Math.acos(Math.max(-1, Math.min(1, d.dot(to)))) * 180 / Math.PI;
};

const dt = 1 / 60;
const step = (seconds, gaze) => {
  for (let i = 0; i < seconds * 60; i++) {
    anim.update(dt);
    gaze?.update(dt, 1 + i * dt, "idle");
  }
};

// --- 1. the problem exists: clip gaze misses the camera ---------------------
step(1.2, null); // no gaze controller
const before = errToCamera();
console.log(`clip-only gaze error vs camera: ${before.toFixed(1)}° (expect > 2°)`);
if (before < 2) throw new Error("expected the Still clip to miss the camera");

// --- 2. auto contact: gaze controller ON ------------------------------------
// NB eyeMid here is in rig-local space (model feet at origin); the app frames
// the head at y=1.47. Mimic that: lift the whole rig so the eyes sit at the
// app's eye line (Still drives Hips to ~1.01; eyes ~1.71 in model space).
root.position.y += (1.47 - 1.71);

const gaze = new GazeController(root, []);
if (gaze.mode !== "bones") throw new Error(`mode ${gaze.mode}, expected bones`);
gaze.setCamera(camera);
gaze.setConfig({ auto: true, headYaw: 0, headPitch: 0, eyeYaw: 0, eyePitch: 0 });

step(0.2, gaze); // settle
// sample 2s: micro-life (wander ±2°, saccades ±4°) rides on top, so judge
// the average, and the worst case with headroom.
let sum = 0, max = 0, n = 0;
for (let i = 0; i < 120; i++) {
  anim.update(dt); gaze.update(dt, 1.2 + i * dt, "idle");
  if (i % 4 === 0) { const e = errToCamera(); sum += e; max = Math.max(max, e); n++; }
}
const avg = sum / n;
console.log(`auto-contact gaze error: avg ${avg.toFixed(2)}°, max ${max.toFixed(2)}° over 2 s`);
if (avg > 3) throw new Error("gaze does not track the camera (avg error too high)");
if (max > 9) throw new Error("gaze wanders too far off camera (saccades gone wild?)");

// head should have taken a small share (not zero, not the whole correction)
const HEAD_LIMIT = 25; // generous: clip motion + gaze additive
const headPitch = Math.asin(Math.max(-1, Math.min(1,
  new THREE.Vector3(0, 0, 1).applyQuaternion(head.getWorldQuaternion(new THREE.Quaternion())).y))) * 180 / Math.PI;
console.log(`head forward pitch now: ${headPitch.toFixed(2)}°`);
if (Math.abs(headPitch) > HEAD_LIMIT) throw new Error("head pitch outside clamp");
if (Math.abs(headPitch) < 0.01) throw new Error("head did not move at all");

// --- 3. manual offsets with auto OFF = the whole correction -----------------
gaze.setConfig({ auto: false, headYaw: 0, headPitch: 0, eyeYaw: 0, eyePitch: 0 });
step(0.3, gaze); // settle to pure clip-driven gaze
const gazeAnglesNow = () => {
  const d = gazeDir(eyeR);
  return { yaw: Math.atan2(d.x, d.z) * 180 / Math.PI, pitch: Math.asin(d.y) * 180 / Math.PI };
};
const headAnglesNow = () => {
  const d = new THREE.Vector3(0, 0, 1).applyQuaternion(head.getWorldQuaternion(new THREE.Quaternion()));
  return { yaw: Math.atan2(d.x, d.z) * 180 / Math.PI, pitch: Math.asin(d.y) * 180 / Math.PI };
};
const gBase = gazeAnglesNow();
const hBase = headAnglesNow();
// one frame: the clip advances ~17 ms (negligible), the offsets land once
gaze.setConfig({ auto: false, headYaw: 8, headPitch: -4, eyeYaw: -5, eyePitch: 3 });
anim.update(dt); gaze.update(dt, 99, "idle");
const gAfter = gazeAnglesNow();
const hAfter = headAnglesNow();
const gD = { yaw: gAfter.yaw - gBase.yaw, pitch: gAfter.pitch - gBase.pitch };
const hD = { yaw: hAfter.yaw - hBase.yaw, pitch: hAfter.pitch - hBase.pitch };
console.log(`manual: head Δ yaw ${hD.yaw.toFixed(1)}° pitch ${hD.pitch.toFixed(1)}° (want 8 / -4)`);
console.log(`manual: gaze Δ yaw ${gD.yaw.toFixed(1)}° pitch ${gD.pitch.toFixed(1)}° (want 8-5=3 / -4+3=-1)`);
if (Math.abs(hD.yaw - 8) > 1 || Math.abs(hD.pitch + 4) > 1) throw new Error("manual HEAD offsets wrong");
if (Math.abs(gD.yaw - 3) > 1 || Math.abs(gD.pitch + 1) > 1) throw new Error("manual EYE offsets wrong (or head not carried)");

// --- 4. morph fallback: signs must map world +X to OutLeft + InRight -------
const morphRoot = new THREE.Group();
const anchor = new THREE.Object3D();
anchor.position.set(0, 1.47, 0.2);
morphRoot.add(anchor);
const mg = new GazeController(morphRoot, GAZE_SHAPES);
if (mg.mode !== "morphs") throw new Error(`morph mode expected, got ${mg.mode}`);
mg.setEyeAnchor(anchor);
mg.setCamera(camera);
mg.setConfig({ auto: true, headYaw: 0, headPitch: 0, eyeYaw: 0, eyePitch: 0 });
// center camera: slightly above the anchor, dead ahead. The wander
// micro-life (±2°, random per instance) dithers the weights a little —
// assert they stay SMALL, not exactly zero.
mg.update(dt, 0, "idle");
const upW = Math.max(mg.morphWeight("eyeLookUpLeft"), mg.morphWeight("eyeLookDownLeft"));
const outL = mg.morphWeight("eyeLookOutLeft");
console.log(`morph center-cam: vert ${upW.toFixed(3)} (small), Out/In ${outL.toFixed(3)} (small)`);
if (upW > 0.2) throw new Error("morph pitch weight wrong for a slightly-above camera");
if (outL > 0.15) throw new Error("morph yaw weights should be ~0 dead ahead");
// camera far to +X (the character's LEFT): OutLeft + InRight must engage
camera.position.set(3, 1.47, 0.4);
mg.update(dt, 0, "idle");
const outL2 = mg.morphWeight("eyeLookOutLeft"), inR2 = mg.morphWeight("eyeLookInRight");
const outR2 = mg.morphWeight("eyeLookOutRight");
console.log(`morph +X cam: OutLeft ${outL2.toFixed(3)}, InRight ${inR2.toFixed(3)}, OutRight ${outR2.toFixed(3)} (want both ≈1, last = 0)`);
if (outL2 < 0.95 || inR2 < 0.95) throw new Error("+X camera must engage OutLeft + InRight at full weight");
if (outR2 !== 0) throw new Error("OutRight must stay 0 for a +X camera");
const piv = mg.pivotOffsets;
if (piv.yaw <= 0) throw new Error("pivot yaw should follow a +X camera positively");

console.log("\nSMOKE RESULT: gaze layer OK");
