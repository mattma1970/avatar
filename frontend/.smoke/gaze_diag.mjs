#!/usr/bin/env node
/** Gaze diagnosis: where do Matt's eyes actually point at bind vs in the
 *  "Still" clip, compared to the camera at (0, 1.5, 1.05)? Pure GLB JSON+BIN
 *  decoding, no three. Quats are [x,y,z,w]; glTF is Y-up, character faces +Z. */
import { readFileSync } from "node:fs";

const loadGlb = (p) => {
  const b = readFileSync(p);
  const jsonLen = b.readUInt32LE(12);
  const json = JSON.parse(b.slice(20, 20 + jsonLen).toString("utf8"));
  const binStart = 20 + jsonLen + 8;
  return { json, bin: b.subarray(binStart) };
};

const char = loadGlb("public/characters/Matt/Matt.glb");
const anim = loadGlb("public/characters/Matt/MattAnimations.glb");

// ---- tiny quat helpers (x,y,z,w arrays) -----------------------------------
const qMul = (a, b) => ({
  x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
  y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
  z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
  w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
});
const qNorm = (q) => {
  const l = Math.hypot(q.x, q.y, q.z, q.w) || 1;
  return { x: q.x / l, y: q.y / l, z: q.z / l, w: q.w / l };
};
const qRot = (q, v) => { // rotate vector
  const { x, y, z, w } = q;
  // t = 2 * cross(q.xyz, v)
  const tx = 2 * (y * v.z - z * v.y), ty = 2 * (z * v.x - x * v.z), tz = 2 * (x * v.y - y * v.x);
  return {
    x: v.x + w * tx + (y * tz - z * ty),
    y: v.y + w * ty + (z * tx - x * tz),
    z: v.z + w * tz + (x * ty - y * tx),
  };
};
const asQ = (r) => (r ? { x: r[0], y: r[1], z: r[2], w: r[3] } : { x: 0, y: 0, z: 0, w: 1 });

// ---- character: node table + parent links ---------------------------------
const nodes = char.json.nodes;
const parent = new Array(nodes.length).fill(-1);
nodes.forEach((n, i) => (n.children ?? []).forEach((c) => (parent[c] = i)));
const nodeIdx = new Map(nodes.map((n, i) => [n.name, i]));

const worldQuat = (i, override = new Map()) => {
  let q = asQ(override.get(i) ?? nodes[i].rotation);
  for (let p = parent[i]; p !== -1; p = parent[p]) {
    q = qMul(asQ(override.get(p) ?? nodes[p].rotation), q);
  }
  return qNorm(q);
};

const eyes = ["LeftEye", "RightEye"].map((n) => nodeIdx.get(n)).filter((i) => i !== undefined);
const headI = nodeIdx.get("Head");

// Calibrate each eye's forward local axis: the axis whose BIND world
// direction best matches the Head's bind +Z (eyes look where the head looks).
const headBindFwd = qRot(worldQuat(headI), { x: 0, y: 0, z: 1 });
const AXES = [
  ["+X", { x: 1, y: 0, z: 0 }], ["-X", { x: -1, y: 0, z: 0 }],
  ["+Y", { x: 0, y: 1, z: 0 }], ["-Y", { x: 0, y: -1, z: 0 }],
  ["+Z", { x: 0, y: 0, z: 1 }], ["-Z", { x: 0, y: 0, z: -1 }],
];
const eyeFwdAxis = eyes.map((ei) => {
  let best = null;
  for (const [label, v] of AXES) {
    const d = qRot(worldQuat(ei), v);
    const dot = d.x * headBindFwd.x + d.y * headBindFwd.y + d.z * headBindFwd.z;
    if (!best || dot > best.dot) best = { label, v, dot };
  }
  return best;
});

const angles = (d) => ({
  yaw: Math.atan2(d.x, d.z) * 180 / Math.PI,
  pitch: Math.asin(Math.max(-1, Math.min(1, d.y))) * 180 / Math.PI,
});

console.log("== BIND pose (character faces +Z, camera at +Z) ==");
const bindGaze = eyes.map((ei, k) => qRot(worldQuat(ei), eyeFwdAxis[k].v));
eyes.forEach((ei, k) => {
  const name = nodes[ei].name;
  const a = angles(bindGaze[k]);
  console.log(`${name}: fwd local ${eyeFwdAxis[k].label} (dot ${eyeFwdAxis[k].dot.toFixed(3)}), bind gaze yaw ${a.yaw.toFixed(1)}° pitch ${a.pitch.toFixed(1)}°`);
});
const headA = angles(headBindFwd);
console.log(`Head bind forward: yaw ${headA.yaw.toFixed(1)}° pitch ${headA.pitch.toFixed(1)}°`);

// Camera geometry: eyes at ~(0, 1.47, 0.03), camera at (0, 1.5, 1.05).
console.log(`\nTo look AT the camera: gaze needs yaw ~0°, pitch ~+1.7° (up)`);

// ---- Still clip: first + mid keyframe rotations for the gaze chain --------
const A = anim.json;
const anims = A.animations;
const still = anims.find((a) => a.name === "Still");
const acc = A.accessors, bvs = A.bufferViews;
const readVec4 = (accIdx, k) => {
  const a = acc[accIdx];
  if (a.componentType !== 5126) throw new Error("not FLOAT (quantized?)");
  const bv = bvs[a.bufferView];
  const off = (bv.byteOffset ?? 0) + (a.byteOffset ?? 0) + k * 16;
  const f = (o) => anim.bin.readFloatLE(o);
  return { x: f(off), y: f(off + 4), z: f(off + 8), w: f(off + 12) };
};

// map anim node names -> anim node idx (names match the character rig)
const animNodeIdx = new Map(A.nodes.map((n, i) => [n.name, i]));
// chain overrides: for each gaze node, its clip rotation at keyframe k
const overridesAt = (k) => {
  const o = new Map();
  for (const ch of still.channels) {
    if (ch.target.path !== "rotation") continue;
    const nm = A.nodes[ch.target.node]?.name;
    if (!["LeftEye", "RightEye", "Head", "Neck", "Spine", "Spine1", "Spine2", "Hips"].includes(nm)) continue;
    const out = still.samplers[ch.sampler].output;
    const inp = still.samplers[ch.sampler].input;
    const nKeys = acc[inp].count;
    o.set(animNodeIdx.get(nm), qNorm(readVec4(out, Math.min(k, nKeys - 1))));
    o.set("_dur" + nm, acc[inp].max?.[0] ?? 0);
  }
  return o;
};

// Anim rig indices differ from char rig indices — build the anim-rig world
// walker against anim.json nodes for the EYES, but parents below the gaze
// chain use bind rotations (arms etc. don't affect gaze direction).
const animParent = new Array(A.nodes.length).fill(-1);
A.nodes.forEach((n, i) => (n.children ?? []).forEach((c) => (animParent[c] = i)));
const animWorld = (i, o) => {
  let q = o.get(i) ?? asQ(A.nodes[i].rotation);
  for (let p = animParent[i]; p !== -1; p = animParent[p]) q = qMul(o.get(p) ?? asQ(A.nodes[p].rotation), q);
  return qNorm(q);
};

for (const [label, k] of [["first frame", 0], ["mid frame", 40]]) {
  const o = overridesAt(k);
  console.log(`\n== Still clip, ${label} ==`);
  for (const eyeName of ["LeftEye", "RightEye"]) {
    const ai = animNodeIdx.get(eyeName);
    const axis = eyeFwdAxis[eyes.findIndex((e) => nodes[e].name === eyeName)].v;
    const d = qRot(animWorld(ai, o), axis);
    const a = angles(d);
    console.log(`${eyeName} gaze: yaw ${a.yaw.toFixed(1)}° pitch ${a.pitch.toFixed(1)}°`);
  }
  const ah = qRot(animWorld(animNodeIdx.get("Head"), o), { x: 0, y: 0, z: 1 });
  const ha = angles(ah);
  console.log(`Head forward: yaw ${ha.yaw.toFixed(1)}° pitch ${ha.pitch.toFixed(1)}°`);
}
