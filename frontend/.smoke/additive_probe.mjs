/** AfroMale_additive.glb probe (pre-ticket context): what did the external
 *  additive export produce, and does it match three.js's makeClipAdditive
 *  convention (deltas vs Still@t0)?
 *  A. inventory the _Add clips (tracks, props, durations)
 *  B. rest-identity gate: gesture _Add deltas at t=0 / t=duration (the
 *     additive analogue of AVA-22's G1 bridge gate)
 *  C. convention match: makeClipAdditive(clip, 0, Still) vs the external
 *     _Add clip, per shared track
 * Run from frontend/:  node .smoke/additive_probe.mjs */
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
const { makeClipAdditive } = THREE.AnimationUtils; // r169: exported from the main module

const animPath = "public/characters/AfroMale/AfroMale_additive.glb";
const loader = new GLTFLoader();
loader.setDRACOLoader({ preload() {}, decodeGeometry: async (b, cb) => cb({}) });
const clips = await new Promise((res, rej) =>
  loader.parse(readFileSync(animPath).buffer, "", (g) => res(g.animations), rej));

console.log(`parsed ${clips.length} clips from ${animPath}`);
const byName = (n) => clips.find((c) => c.name === n);

// ---- A. inventory -----------------------------------------------------------
console.log("\n== A. _Add clip inventory ==");
for (const c of clips.filter((c) => c.name.endsWith("_Add"))) {
  const props = {};
  const bones = new Set();
  for (const t of c.tracks) {
    const dot = t.name.lastIndexOf(".");
    props[t.name.slice(dot + 1)] = (props[t.name.slice(dot + 1)] ?? 0) + 1;
    bones.add(t.name.slice(0, dot));
  }
  const orig = byName(c.name.replace(/_Add$/, ""));
  console.log(
    `${c.name.padEnd(16)} dur ${c.duration.toFixed(2)}s (orig ${orig ? orig.duration.toFixed(2) : "?"})`,
    `tracks ${c.tracks.length} bones ${bones.size}`,
    Object.entries(props).map(([p, n]) => `${p}x${n}`).join(" "),
  );
}

// ---- helpers ----------------------------------------------------------------
const qa = new THREE.Quaternion();
const angleDeg = (q) => THREE.MathUtils.radToDeg(2 * Math.acos(Math.min(1, Math.abs(q.w))));

/** max delta-from-identity across a clip's tracks at time t. */
function restDelta(clip, t) {
  let maxQ = 0, maxP = 0;
  for (const track of clip.tracks) {
    const dot = track.name.lastIndexOf(".");
    const prop = track.name.slice(dot + 1);
    const it = track.createInterpolant();
    const tt = Math.min(t, track.times[track.times.length - 1]);
    const v = it.evaluate(tt); // internal buffer — copy immediately
    if (prop === "quaternion") {
      qa.set(v[0], v[1], v[2], v[3]);
      maxQ = Math.max(maxQ, angleDeg(qa));
    } else if (prop === "position") {
      maxP = Math.max(maxP, Math.hypot(v[0], v[1], v[2]) * 100); // cm
    }
  }
  return { maxQ, maxP };
}

// ---- B. rest-identity gate --------------------------------------------------
console.log("\n== B. rest-identity gate (delta from identity at clip endpoints) ==");
for (const name of ["HeadNod_Add", "ArmStretch_Add", "NailIdle_Add", "Still_Add", "StillMirror_Add"]) {
  const c = byName(name);
  if (!c) continue;
  const a = restDelta(c, 0), b = restDelta(c, c.duration);
  console.log(`${name.padEnd(16)} t=0: ${a.maxQ.toFixed(2)}° / ${a.maxP.toFixed(2)}cm   t=end: ${b.maxQ.toFixed(2)}° / ${b.maxP.toFixed(2)}cm`);
}

// ---- C. convention match ----------------------------------------------------
console.log("\n== C. makeClipAdditive(clip, 0, ref) vs external _Add ==");
const ref = byName("Still");
for (const [label, reference] of [["Still@0", ref], ["self@0", null]]) {
  console.log(`-- reference ${label} --`);
  for (const name of ["HeadNod", "ArmStretch", "NailIdle", "DwarfIdle"]) {
    const orig = byName(name);
    const theirs = byName(name + "_Add");
    if (!orig) { console.log(`${name}: no original clip`); continue; }
    // makeClipAdditive MUTATES its target and sets blendMode — clone first.
    const mine = makeClipAdditive(orig.clone(), 0, reference ?? orig, 30);
    if (!theirs) {
      // what WOULD the generated additive look like (coverage for the missing DwarfIdle)?
      const a = restDelta(mine, 0), b = restDelta(mine, mine.duration);
      console.log(`${name}: NO external _Add; generated one would be ${mine.tracks.length} tracks, rest deltas ${a.maxQ.toFixed(1)}°/${b.maxQ.toFixed(1)}°`);
      continue;
    }
    let maxQA = 0, maxP = 0, shared = 0, mineOnly = 0;
    const theirsByName = new Map(theirs.tracks.map((t) => [t.name, t]));
    for (const mt of mine.tracks) {
      const tt = theirsByName.get(mt.name);
      if (!tt) { mineOnly++; continue; }
      shared++;
      const dot = mt.name.lastIndexOf(".");
      const prop = mt.name.slice(dot + 1);
      const iA = mt.createInterpolant(), iB = tt.createInterpolant();
      const tEnd = Math.min(mt.times[mt.times.length - 1], tt.times[tt.times.length - 1]);
      for (let t = 0; t <= tEnd + 1e-9; t += tEnd / 12) {
        const va = iA.evaluate(Math.min(t, mt.times[mt.times.length - 1]));
        const vb = iB.evaluate(Math.min(t, tt.times[tt.times.length - 1]));
        if (prop === "quaternion") {
          qa.set(va[0], va[1], va[2], va[3]);
          const qb = new THREE.Quaternion().fromArray(vb);
          maxQA = Math.max(maxQA, THREE.MathUtils.radToDeg(qa.angleTo(qb)));
        } else if (prop === "position") {
          maxP = Math.max(maxP, Math.hypot(va[0] - vb[0], va[1] - vb[1], va[2] - vb[2]) * 100);
        }
      }
    }
    console.log(
      `${name.padEnd(12)} shared ${shared} tracks (mine-only ${mineOnly}, mine ${mine.tracks.length} vs theirs ${theirs.tracks.length})`,
      `max q-diff ${maxQA.toFixed(3)}° max p-diff ${maxP.toFixed(2)}cm`,
    );
  }
}
