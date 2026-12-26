/**
 * Glitch hunt: run the FULL per-frame pipeline in the ARKitGLBAvatar.update
 * order (body mixer -> gaze -> sway pivot) for ~30 s and flag every frame
 * where the head's world rotation jumps abnormally. Prints the jump times
 * so the PERIOD of the glitch identifies its source.
 */
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { BodyAnimator, rebindClips } from "./bodyAnimation.bundle.mjs";
import { GazeController } from "./gaze.bundle.mjs";

// --- Matt rig rebuilt from GLB JSON (same as gaze_smoke) -------------------
const raw = readFileSync("public/characters/Matt/Matt.glb");
const json = JSON.parse(raw.slice(20, 20 + raw.readUInt32LE(12)).toString("utf8"));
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
const pivot = new THREE.Group();          // mimics ARKitGLBAvatar.pivot
const holder = new THREE.Group();         // mimics holder (identity scale/pos)
const root = new THREE.Group();
root.name = "Scene";
for (const s of json.scenes[json.scene ?? 0].nodes) root.add(buildNode(s));
holder.add(root);
pivot.add(holder);
const sceneRoot = new THREE.Group();
sceneRoot.add(pivot);
root.position.y += -0.24;

const byName = new Map();
root.traverse((o) => { if (o.name) byName.set(o.name, o); });
const head = byName.get("Head");

// --- real Still clip + gaze --------------------------------------------------
const loader = new GLTFLoader();
loader.setDRACOLoader({ preload() {}, decodeGeometry: async (b, cb) => cb({}) });
const clips = await new Promise((res, rej) =>
  loader.parse(readFileSync("public/characters/Matt/MattAnimations.glb").buffer, "",
    (g) => res(g.animations), rej));
const { clips: rebound } = rebindClips(clips, root);
const anim = new BodyAnimator(root, rebound, {
  animUrl: "x", idle: "Still", thinking: "Distracted", gestures: [],
});
const camera = new THREE.PerspectiveCamera();
camera.position.set(0, 1.5, 1.05);
const gaze = new GazeController(root, []);
gaze.setCamera(camera);
// "gaze adjustments in place": manual head offsets + auto
gaze.setConfig({ auto: true, headYaw: 6, headPitch: -2, eyeYaw: 0, eyePitch: 0 });

// sway state (mimics ARKitGLBAvatar's pivot sway with bodyFactor 0.3)
let elapsed = 0;
const dt = 1 / 60;
const jumps = [];
let prevYaw = null, prevPitch = null;
const q = new THREE.Quaternion();
const v = new THREE.Vector3();

const headAngles = () => {
  head.getWorldQuaternion(q);
  v.set(0, 0, 1).applyQuaternion(q);
  return { yaw: Math.atan2(v.x, v.z) * 180 / Math.PI, pitch: Math.asin(v.y) * 180 / Math.PI };
};

for (let f = 0; f < 1800; f++) {
  elapsed += dt;
  anim.update(dt);                       // 1. mixer writes bone locals
  gaze.update(dt, elapsed, "idle");      // 2. gaze additive
  // 3. sway (amp 0.01*0.3 rad, pivot)
  pivot.rotation.y = Math.sin(elapsed * 0.4) * 0.003;
  pivot.rotation.x = Math.sin(elapsed * 0.63 + 1.3) * 0.0015;

  const a = headAngles();
  if (prevYaw !== null) {
    const dYaw = Math.abs(a.yaw - prevYaw);
    const dPitch = Math.abs(a.pitch - prevPitch);
    // normal per-frame motion is << 0.2°; flag anything above
    if (dYaw > 0.2 || dPitch > 0.2) {
      jumps.push({ f, t: (f * dt).toFixed(2), dYaw, dPitch, yaw: a.yaw, pitch: a.pitch });
    }
  }
  prevYaw = a.yaw; prevPitch = a.pitch;
}

console.log(`frames: 1800 (30 s); discontinuities > 0.2°/frame: ${jumps.length}`);
for (const j of jumps.slice(0, 24)) {
  console.log(`  t=${j.t}s  Δyaw ${j.dYaw.toFixed(2)}°  Δpitch ${j.dPitch.toFixed(2)}°  -> yaw ${j.yaw.toFixed(1)} pitch ${j.pitch.toFixed(1)}`);
}
const gaps = [];
for (let i = 1; i < jumps.length; i++) {
  gaps.push((Number(jumps[i].t) - Number(jumps[i - 1].t)).toFixed(2));
}
if (gaps.length) console.log("intervals between jumps (s):", gaps.join(", "));
if (jumps.length > 0) {
  // Known cause if this fires: a looping clip's end pose doesn't meet its
  // start pose and the wrap blend isn't covering it (LOOP_XFADE / twins).
  throw new Error(`head pose glitched ${jumps.length}x in 30 s (loop-wrap discontinuity)`);
}
console.log("\nSMOKE RESULT: loop-wrap glitch check OK");
