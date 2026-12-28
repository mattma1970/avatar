/**
 * Headless smoke test for the body-animation layer: the REAL BodyAnimator
 * (bundled from src/avatar/bodyAnimation.ts) against the REAL Matt
 * Animations.glb, retargeted onto a fake rig built from Matt.glb's actual
 * bone names. Verifies: track rebinding counts, zero unbound-track warnings,
 * the state machine runs, gestures fire, thinking pose actually moves bones.
 */
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import {
  BodyAnimator, rebindClips, resolveBodyClips, conventionFallbackUrl,
} from "./bodyAnimation.bundle.mjs";

const animPath = "public/characters/Matt/MattAnimations.glb";
const charPath = "public/characters/Matt/Matt.glb";

// --- Matt.glb's real node names (rig to retarget onto) --------------------
const parseGlbJson = (p) => {
  const buf = readFileSync(p);
  return JSON.parse(buf.slice(20, 20 + buf.readUInt32LE(12)).toString("utf8"));
};
const charNodes = parseGlbJson(charPath).nodes.map((n) => n.name);

const root = new THREE.Group();
root.name = "Scene";
for (const name of charNodes) {
  const o = new THREE.Bone(); // bones are plain Object3Ds to the mixer
  o.name = name;
  root.add(o);
}
const byName = new Map(root.children.map((o) => [o.name, o]));

// --- load the real clips ---------------------------------------------------
// (RPM anim exports declare Draco REQUIRED even with zero meshes; a bare
// stub satisfies the parse-time check and nothing ever decodes.)
const loader = new GLTFLoader();
loader.setDRACOLoader({ preload() {}, decodeGeometry: async (b, cb) => cb({}) });
const clips = await new Promise((res, rej) =>
  loader.parse(readFileSync(animPath).buffer, "", (g) => res(g.animations), rej));
console.log(`clips loaded: ${clips.length} (${clips.map((c) => c.name).join(", ")})`);

// --- rebind: every track must target a bone that exists in the character ---
const { clips: rebound, bound, total } = rebindClips(clips, root);
console.log(`rebound: ${bound}/${total} tracks (expect 1836/2241 = 9 clips x 204/249)`);
if (total !== 2241 || bound !== 1836) throw new Error("unexpected rebind counts");

// PropertyBinding must NOT warn about unfindable nodes — capture the console.
const warnings = [];
const origWarn = console.warn;
console.warn = (...a) => { warnings.push(a.join(" ")); origWarn(...a); };

// --- drive the state machine -----------------------------------------------
const mapping = {
  animUrl: "/characters/Matt/MattAnimations.glb",
  idle: "Still",
  thinking: "Distracted",
  gestures: ["ArmStretch", "NeckStretch", "Swipe", "Texting"],
};
const animator = new BodyAnimator(root, rebound, mapping);

const dt = 1 / 60;
const step = (seconds) => {
  for (let i = 0; i < seconds * 60; i++) animator.update(dt);
};

const headBefore = byName.get("Head").quaternion.clone();
const hipsYBefore = byName.get("Hips").position.y;

// idle for up to 90s — a gesture must fire (idle delay is 15s flat)
let gestureFired = false;
let i = 0;
for (; i < 90 * 60 && !gestureFired; i++) {
  animator.update(dt);
  gestureFired = !!animator.gesture; // TS-private, plain JS at runtime
}
if (!gestureFired) throw new Error("no gesture fired within 90s of idle");
console.log(`gesture fired (~${(i / 60).toFixed(1)}s in), running it out...`);
for (let i = 0; i < 12 * 60 && animator.gesture; i++) animator.update(dt);
if (animator.gesture) throw new Error("gesture never ended (cap 10s broken?)");
console.log("gesture ended cleanly, back on the idle clip");

// thinking -> Distracted should visibly move the head
animator.setState("thinking");
step(2.5);
const headDuring = byName.get("Head").quaternion.clone();
const headTurn = headDuring.angleTo(headBefore);
console.log(`thinking head deviation from T-pose-rest: ${headTurn.toFixed(3)} rad`);
if (headTurn < 0.02) throw new Error("thinking clip did not move the Head bone");

// speaking interrupts and returns to the idle clip
animator.setState("speaking");
step(1.5);
animator.setState("listening");
step(1.0);
animator.setState("idle");
step(1.0);

const hipsYAfter = byName.get("Hips").position.y;
console.log(`Hips Y: rest ${hipsYBefore.toFixed(3)} -> now ${hipsYAfter.toFixed(3)}`);
if (Math.abs(hipsYAfter - hipsYBefore) < 1e-4) throw new Error("no body motion reached Hips");

// --- convention fallback (pure function) -----------------------------------
const conv = resolveBodyClips("/characters/SomeoneElse/SomeoneElse.glb");
// AVA-29: the convention probe prefers the additive sibling; the plain
// Animations GLB is createBodyAnimator's fallback when it does not exist.
if (!conv || conv.animUrl !== "/characters/SomeoneElse/SomeoneElse_additive.glb") {
  throw new Error("convention mapping broken");
}
if (conventionFallbackUrl(conv.animUrl) !== "/characters/SomeoneElse/SomeoneElseAnimations.glb") {
  throw new Error("additive-sibling fallback URL broken");
}
if (resolveBodyClips("/characters/arkit52.glb") !== null) throw new Error("head-only must be null");

console.warn = origWarn;
const unbound = warnings.filter((w) => /wasn't found|trying to update/i.test(w));
if (unbound.length > 0) throw new Error(`unbound-track warnings: ${unbound[0]}`);
if (warnings.length > 0) console.log("(other warnings during run:)", warnings.slice(0, 3));

console.log("\nSMOKE RESULT: body animation layer OK");
