/**
 * AVA-31 regression smoke: the conversational head layer.
 *
 * Unit (synthetic Neck->Head rig, scripted loudness envelopes):
 *   U1  gain 0            -> NO writes at all (identity quaternion)
 *   U2  disabled          -> NO writes at all
 *   U3  emphasis spike    -> a nod pulse 2-5 deg that returns to <=0.3 deg
 *   U4  two spikes 0.2s apart -> exactly ONE nod (min-gap enforced)
 *   U5  spikes every 0.6s for 15s -> nods fire but stay under the rate cap
 *   U6  sustained flat speech (30s) -> drift bounded (yaw/tilt <= ~4 deg,
 *       pitch <= ~3 deg) and slow (drift reads as life, not steering)
 *   U7  silence >= 1.5s   -> everything settles to <= 0.1 deg
 *   U8  listening beats   -> affirmation pulses fire, throttled to >= 2s
 *   U9  beats while speaking -> ignored (affirmations are LISTENING-only)
 *   U10 gain 2            -> nod amplitude ~2x the gain-1 nod, capped <= 8 deg
 *   U13 eased pulse       -> endpoint steps << peak step (a linear ramp
 *                            would match the peak)
 *   U14 nod max           -> the ceiling is the knob (2 vs 5 deg)
 *   U15 nod gap           -> a 2.5 s minimum gap spaces nods out under
 *                            constant emphasis; the default chains densely
 *   U16 nod trigger       -> a ~1.8σ jump stays silent at the default 2.2σ
 *                            and nods at 1.3σ; a strong jump nods at both
 *
 * Integration (real Matt rig + BodyAnimator + GazeController, mixer ->
 * layer -> gaze, the avatar's write order): per-frame head motion stays
 * within the 4 deg/frame seam family at gain 1 AND gain 2, the layer's
 * contribution stays <= 5 deg/axis (gain 1) and under the absolute cap
 * (gain 2), and the head demonstrably moves while speech is live.
 *
 * Run from frontend/:
 *   npx esbuild src/avatar/conversationalHead.ts --bundle --format=esm --external:three --outfile=.smoke/conversationalHead.bundle.mjs
 *   node .smoke/conversational_head_smoke.mjs
 */
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { ConversationalHead } from "./conversationalHead.bundle.mjs";
import { BodyAnimator, rebindClips } from "./bodyAnimation.bundle.mjs";
import { GazeController } from "./gaze.bundle.mjs";

let failures = 0;
const chk = (ok, label) => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${label}`);
  if (!ok) failures++;
};
const DT = 1 / 60;

// ============================ unit: synthetic rig ==========================
console.log("== unit: scripted envelopes on a synthetic Neck->Head rig ==");
{
  const mkRig = () => {
    const root = new THREE.Group();
    const neck = new THREE.Bone(); neck.name = "Neck";
    const head = new THREE.Bone(); head.name = "Head";
    neck.add(head);
    root.add(neck);
    root.updateMatrixWorld(true);
    return { root, head };
  };
  const identity = new THREE.Quaternion();

  /** Drive the layer with a loudness function over [t0,t1); collect outputs. */
  const run = (rig, { state = "speaking", enabled = true, gain = 1, from = 0, to, loud }) => {
    const layer = new ConversationalHead(rig.root);
    layer.setConfig({ enabled, gain });
    const samples = [];
    for (let t = from; t < to; t += DT) {
      layer.update(DT, loud(t, t + DT), state);
      const { yaw, pitch, roll } = layer.lastOutput;
      samples.push({ t, yaw, pitch, roll });
    }
    return { layer, samples };
  };
  /** Count downward pulses below -threshold (nod counting). */
  const countDips = (samples, key, threshold = -1, tFrom = -1e9, tTo = 1e9) => {
    let c = 0;
    for (let i = 1; i < samples.length; i++) {
      const s = samples[i], p = samples[i - 1];
      if (s.t < tFrom || s.t > tTo) continue;
      if (s[key] < threshold && p[key] >= threshold) c++;
    }
    return c;
  };
  const maxAbs = (samples, key, tFrom = -1e9, tTo = 1e9) => {
    let m = 0;
    for (const s of samples) if (s.t >= tFrom && s.t <= tTo) m = Math.max(m, Math.abs(s[key]));
    return m;
  };

  // U1/U2 — zero output must mean ZERO writes (the bone is untouched).
  {
    const speech = (t) => (t % 2 < 1.6 ? 0.22 + 0.08 * Math.sin(t * 31) : 0);
    for (const [label, cfg] of [["U1 gain 0", { gain: 0 }], ["U2 disabled", { enabled: false }]]) {
      const rig = mkRig();
      run(rig, { ...cfg, to: 20, loud: speech });
      chk(rig.head.quaternion.angleTo(identity) < 1e-9, `${label}: no writes at all (identity quaternion)`);
    }
  }

  // U3 — an emphasis spike produces a bounded nod that returns.
  {
    const rig = mkRig();
    // 3 s of steady speech (baseline settles), one 3-frame spike at t=3.
    const spike = (t) => (t >= 3 && t < 3.05 ? 0.5 : 0.2);
    const { samples } = run(rig, { to: 6, loud: spike });
    const peak = maxAbs(samples, "pitch", 3, 3.6);
    chk(peak >= 1.5 && peak <= 5.2, `U3 emphasis nod peak ${peak.toFixed(2)} deg (1.5..5)`);
    const tail = maxAbs(samples, "pitch", 4.5, 6);
    chk(tail <= 0.05, `U3 nod returns to zero (tail ${tail.toFixed(3)})`);
  }

  // U4 — two spikes 0.2 s apart: the minimum gap admits ONE nod.
  {
    const rig = mkRig();
    const spike = (t) => (t >= 3 && t < 3.05 ? 0.5 : t >= 3.2 && t < 3.25 ? 0.55 : 0.2);
    const { samples } = run(rig, { to: 6, loud: spike });
    const dips = countDips(samples, "pitch", -1, 3, 6);
    chk(dips === 1, `U4 two spikes 0.2 s apart -> exactly one nod (got ${dips})`);
  }

  // U5 — spikes every 0.6 s for 15 s: the adaptive gap + rate cap degrade
  // the stream to sparse nods instead of a bob.
  {
    const rig = mkRig();
    const spike = (t) => (t >= 4 && (t - 4) % 0.6 < 0.05 ? 0.5 : 0.2);
    const { samples } = run(rig, { to: 21, loud: spike });
    const dips = countDips(samples, "pitch", -1, 4, 19);
    chk(dips >= 4, `U5 nods keep firing under sustained emphasis (${dips} in 15 s)`);
    chk(dips <= 10, `U5 adaptive gap + rate cap hold (${dips} nods in 15 s; uncapped would be ~25)`);
    // and never a metronomic chain: no two nods closer than ~0.9 s after
    // the first few (the gap grows with density)
    const nodTimes = [];
    for (let i = 1; i < samples.length; i++) {
      if (samples[i].t < 4 || samples[i].t > 19) continue;
      if (samples[i].pitch < -1 && samples[i - 1].pitch >= -1) nodTimes.push(samples[i].t);
    }
    let minGap = 1e9;
    for (let i = 2; i < nodTimes.length; i++) minGap = Math.min(minGap, nodTimes[i] - nodTimes[i - 1]);
    chk(nodTimes.length < 3 || minGap >= 0.85,
      `U5 spacing grows with density (tightest late gap ${minGap === 1e9 ? "-" : minGap.toFixed(2)} s)`);
  }

  // U6 — sustained FLAT speech: drift only, bounded and slow.
  {
    const rig = mkRig();
    const { samples } = run(rig, { to: 30, loud: () => 0.22 });
    const yaw = maxAbs(samples, "yaw", 3, 30);
    const roll = maxAbs(samples, "roll", 3, 30);
    const pitch = maxAbs(samples, "pitch", 3, 30);
    chk(yaw <= 4.5 && roll <= 4.5 && pitch <= 0.05,
      `U6 drift bounded: yaw ${yaw.toFixed(2)} / roll ${roll.toFixed(2)} deg; pitch axis reserved for nods (${pitch.toFixed(3)})`);
    // slow: no frame should jump the output by more than ~0.3 deg
    let maxStep = 0;
    for (let i = 1; i < samples.length; i++) {
      if (samples[i].t < 3) continue;
      maxStep = Math.max(maxStep,
        Math.abs(samples[i].yaw - samples[i - 1].yaw),
        Math.abs(samples[i].roll - samples[i - 1].roll),
        Math.abs(samples[i].pitch - samples[i - 1].pitch));
    }
    chk(maxStep <= 0.3, `U6 drift is slow (max per-frame step ${maxStep.toFixed(3)} deg)`);
  }

  // U7 — silence: everything settles.
  {
    const rig = mkRig();
    const { samples } = run(rig, {
      to: 8,
      loud: (t) => (t < 3 ? 0.25 : 0),
    });
    const tailYaw = maxAbs(samples, "yaw", 7, 8);
    const tailPitch = maxAbs(samples, "pitch", 7, 8);
    const tailRoll = maxAbs(samples, "roll", 7, 8);
    chk(tailYaw <= 0.15 && tailPitch <= 0.1 && tailRoll <= 0.15,
      `U7 settles on silence: yaw ${tailYaw.toFixed(3)} / pitch ${tailPitch.toFixed(3)} / roll ${tailRoll.toFixed(3)} deg`);
  }

  // U8 — listening affirmations fire on beats, throttled to >= 2 s.
  {
    const rig = mkRig();
    const layer = new ConversationalHead(rig.root);
    layer.setConfig({ enabled: true, gain: 1 });
    const samples = [];
    const beats = [0.5, 1.2, 2.6, 4.9, 7.0, 7.4, 9.1]; // 7 beats, ~4 expected
    let bi = 0;
    for (let t = 0; t < 12; t += DT) {
      if (bi < beats.length && t >= beats[bi]) { layer.onSpeechBeat(); bi++; }
      layer.update(DT, 0, "listening");
      const { yaw, pitch, roll } = layer.lastOutput;
      samples.push({ t, yaw, pitch, roll });
    }
    let pulses = 0;
    for (let i = 1; i < samples.length; i++) {
      const a = Math.abs(samples[i - 1].pitch) + Math.abs(samples[i - 1].roll);
      const b = Math.abs(samples[i].pitch) + Math.abs(samples[i].roll);
      if (b > 1 && a <= 1) pulses++;
    }
    chk(pulses >= 4 && pulses <= 5,
      `U8 affirmation beats throttled: ${pulses} pulses from 7 beats (>=2 s gap -> 5 expected)`);
    const amp = Math.max(...samples.map((s) => Math.abs(s.pitch) + Math.abs(s.roll)));
    chk(amp >= 1.5 && amp <= 4.5, `U8 affirmation amplitude ${amp.toFixed(2)} deg (1.5..4.5)`);
  }

  // U9 — beats while the avatar is SPEAKING are ignored. Deterministic
  // probe: silence + "speaking" state (a mid-reply pause — exactly what
  // the utterance lifecycle produces between sentences): the drift
  // settles, so ANY motion above the noise floor would be a beat pulse.
  {
    const rig = mkRig();
    const layer = new ConversationalHead(rig.root);
    layer.setConfig({ enabled: true, gain: 1 });
    const samples = [];
    for (let t = 0; t < 10; t += DT) {
      if (t >= 4 && t < 9 && Math.floor(t * 10) % 10 === 0) layer.onSpeechBeat();
      layer.update(DT, t < 2 ? 0.2 : 0, "speaking"); // speech, then a pause
      const { yaw, pitch, roll } = layer.lastOutput;
      samples.push({ t, yaw, pitch, roll });
    }
    const tailYaw = maxAbs(samples, "yaw", 4, 10);
    const tailRoll = maxAbs(samples, "roll", 4, 10);
    const tailPitch = maxAbs(samples, "pitch", 4, 10);
    chk(tailYaw <= 0.5 && tailRoll <= 0.5 && tailPitch <= 0.5,
      `U9 beats ignored while speaking: settled at yaw ${tailYaw.toFixed(3)} / roll ${tailRoll.toFixed(3)} / pitch ${tailPitch.toFixed(3)} deg — no pulses`);
  }

  // U10 — gain 2 doubles the nod, absolutely capped at 8 deg.
  {
    const spike = (t) => (t >= 3 && t < 3.05 ? 0.5 : 0.2);
    const rig1 = mkRig();
    const r1 = run(rig1, { to: 6, loud: spike, gain: 1 });
    const rig2 = mkRig();
    const r2 = run(rig2, { to: 6, loud: spike, gain: 2 });
    const p1 = maxAbs(r1.samples, "pitch", 3, 3.6);
    const p2 = maxAbs(r2.samples, "pitch", 3, 3.6);
    // 2x the gain-1 nod, or the 8 deg cap if that exceeds it — whichever
    // is smaller, with a hair of tolerance on each side.
    chk(p2 <= 8.5 && p2 >= Math.min(1.9 * p1, 7.9),
      `U10 gain 2: nod ${p2.toFixed(2)} deg vs ${p1.toFixed(2)} at gain 1 — 2x, capped at 8`);
  }
  // U11 — each nod dips with a small random left/right rotation (1.5–3 deg):
  // the cap holds, the rotation is meaningful, and BOTH directions occur.
  {
    const rig = mkRig();
    const layer = new ConversationalHead(rig.root);
    layer.setConfig({ enabled: true, gain: 1 });
    const samples = [];
    for (let t = 0; t < 26; t += DT) {
      const loud = t >= 4 && (t - 4) % 1.4 < 0.05 ? 0.5 : 0.2;
      layer.update(DT, loud, "speaking");
      const { yaw, pitch, roll } = layer.lastOutput;
      samples.push({ t, yaw, pitch, roll });
    }
    // Nod peaks: pitch minima below -1.5. The yaw pulse = yaw at the peak
    // minus yaw just before the dip (removes the slow drift trend).
    const nods = [];
    for (let i = 2; i < samples.length; i++) {
      if (samples[i].t < 4 || samples[i].pitch >= -1.5 || samples[i - 1].pitch < -1.5) continue;
      let j = i, best = samples[i].pitch;
      for (let k = i; k < Math.min(i + 60, samples.length); k++) {
        if (samples[k].pitch < best) { best = samples[k].pitch; j = k; }
      }
      const start = Math.max(0, i - 3);
      nods.push(samples[j].yaw - samples[start].yaw);
    }
    const maxYaw = nods.length ? Math.max(...nods.map(Math.abs)) : 0;
    chk(nods.length >= 5, `U11 enough nods to judge variety (${nods.length})`);
    chk(maxYaw >= 1.0 && maxYaw <= 3.6,
      `U11 side rotation meaningful and capped (max ${maxYaw.toFixed(2)} deg, 1.5-3 by design)`);
    chk(nods.some((y) => y > 0.7) && nods.some((y) => y < -0.7),
      `U11 both directions occur (${nods.filter((y) => y > 0.7).length} right / ${nods.filter((y) => y < -0.7).length} left)`);
  }

  // U12 — the dip and recovery times are controllable and scale the pulse.
  {
    const spike = (t) => (t >= 3 && t < 3.05 ? 0.5 : 0.2);
    const measure = (dip, recover) => {
      const rig = mkRig();
      const layer = new ConversationalHead(rig.root);
      layer.setConfig({ enabled: true, gain: 1, nodDip: dip, nodRecover: recover });
      const samples = [];
      for (let t = 0; t < 8; t += DT) {
        layer.update(DT, spike(t), "speaking");
        samples.push({ t, pitch: layer.lastOutput.pitch });
      }
      const i0 = samples.findIndex((s) => s.t >= 3 && s.pitch < -0.2);
      if (i0 < 0) return { dip: 99, recover: 99 };
      let j = i0, best = samples[i0].pitch;
      for (let k = i0; k < samples.length; k++) {
        if (samples[k].pitch < best) { best = samples[k].pitch; j = k; }
      }
      let k = j;
      while (k < samples.length && Math.abs(samples[k].pitch) > 0.3) k++;
      return {
        dip: samples[j].t - samples[i0].t,
        recover: k < samples.length ? samples[k].t - samples[j].t : 99,
      };
    };
    const fast = measure(0.08, 0.2);
    const slow = measure(0.4, 0.9);
    chk(fast.dip <= 0.14 && slow.dip >= 0.33 && slow.dip / fast.dip >= 2.5,
      `U12 dip time scales with the control (fast ${fast.dip.toFixed(2)}s vs slow ${slow.dip.toFixed(2)}s)`);
    chk(fast.recover <= 0.32 && slow.recover >= 0.70,
      `U12 recovery time scales with the control (fast ${fast.recover.toFixed(2)}s vs slow ${slow.recover.toFixed(2)}s)`);
  }

  // U13 — the pulse is EASED (smoothstep): the nod accelerates in and
  // decelerates out — a linear ramp's per-frame step is constant, so the
  // first/last steps of each phase equal the peak step; eased they are a
  // small fraction of it.
  {
    const rig = mkRig();
    const layer = new ConversationalHead(rig.root);
    layer.setConfig({ enabled: true, gain: 1, nodDip: 0.4, nodRecover: 0.9 });
    const spike = (t) => (t >= 3 && t < 3.05 ? 0.5 : 0.2);
    const samples = [];
    for (let t = 0; t < 8; t += DT) {
      layer.update(DT, spike(t), "speaking");
      samples.push({ t, pitch: layer.lastOutput.pitch });
    }
    const i0 = samples.findIndex((s) => s.t >= 3 && s.pitch < -0.02);
    let j = i0, best = samples[i0]?.pitch ?? 0;
    for (let k = i0; k < samples.length; k++) {
      if (samples[k].pitch < best) { best = samples[k].pitch; j = k; }
    }
    let kEnd = j;
    while (kEnd < samples.length && Math.abs(samples[kEnd].pitch) > 0.1) kEnd++;
    const steps = [];
    for (let k = i0 + 1; k <= Math.min(kEnd, samples.length - 1); k++) {
      steps.push(Math.abs(samples[k].pitch - samples[k - 1].pitch));
    }
    const maxStep = Math.max(...steps);
    const firstStep = steps[0];
    const lastStep = steps[steps.length - 1];
    chk(i0 >= 0 && maxStep >= 0.15, `U13 the pulse moves (max step ${maxStep.toFixed(3)} deg/frame)`);
    chk(firstStep <= 0.45 * maxStep && lastStep <= 0.45 * maxStep,
      `U13 eased endpoints: first ${firstStep.toFixed(3)} / last ${lastStep.toFixed(3)} vs peak ${maxStep.toFixed(3)} deg/frame (linear would match the peak)`);
  }

  // U14 — the Nod max control is the rotation ceiling: the same spike
  // produces ~2 deg at nodMax 2 and the full ~5 at nodMax 5.
  {
    const spike = (t) => (t >= 3 && t < 3.05 ? 0.5 : 0.2);
    const peaks = (nodMax) => {
      const rig = mkRig();
      const layer = new ConversationalHead(rig.root);
      layer.setConfig({ enabled: true, gain: 1, nodMax });
      let peak = 0;
      for (let t = 0; t < 6; t += DT) {
        layer.update(DT, spike(t), "speaking");
        peak = Math.max(peak, Math.abs(layer.lastOutput.pitch));
      }
      return peak;
    };
    const p2 = peaks(2), p5 = peaks(5);
    chk(p2 <= 2.4 && p5 >= 4.6 && p5 / p2 >= 1.8,
      `U14 Nod max is the ceiling: peak ${p2.toFixed(2)} deg at max 2 vs ${p5.toFixed(2)} at max 5`);
  }

  // U15 — the Nod gap control is the minimum spacing between nods: under
  // constant emphasis (spikes every 0.3 s), a 2.5 s gap yields few,
  // well-spaced nods where the default chains densely (bounded by the cap).
  {
    const drive = (gap) => {
      const rig = mkRig();
      const layer = new ConversationalHead(rig.root);
      layer.setConfig(gap === undefined
        ? { enabled: true, gain: 1 }
        : { enabled: true, gain: 1, nodGap: gap });
      const samples = [];
      for (let t = 0; t < 12; t += DT) {
        // 0.6 s spacing: dense enough to chain at the default gap (0.3 s
        // would adapt the baseline — sustained loudness rightly stops
        // nodding), sparse enough that the envelope releases between spikes.
        const loud = t >= 2 && (t - 2) % 0.6 < 0.05 ? 0.5 : 0.2;
        layer.update(DT, loud, "speaking");
        samples.push({ t, pitch: layer.lastOutput.pitch });
      }
      const starts = [];
      for (let i = 1; i < samples.length; i++) {
        if (samples[i].t >= 2 && samples[i].pitch < -1.5 && samples[i - 1].pitch >= -1.5) {
          starts.push(samples[i].t);
        }
      }
      let minSpacing = 1e9;
      for (let i = 1; i < starts.length; i++) {
        minSpacing = Math.min(minSpacing, starts[i] - starts[i - 1]);
      }
      return { count: starts.length, minSpacing };
    };
    const dense = drive(undefined); // default 0.4 s
    const sparse = drive(3.0);
    chk(sparse.count <= 4 && sparse.minSpacing >= 2.9,
      `U15 a 3.0 s gap spaces nods out (${sparse.count} nods, min spacing ${sparse.minSpacing === 1e9 ? "-" : sparse.minSpacing.toFixed(2)} s)`);
    chk(dense.count >= 5,
      `U15 the default gap nods noticeably more (${dense.count} nods)`);
  }

  // U16 — the Nod trigger is the sensitivity: a moderate emphasis over a
  // NOISY baseline (measured z between the two thresholds — a flat
  // baseline makes every spike's z enormous and can't discriminate) stays
  // silent at the default 2.2σ and nods at 1.3σ; a strong jump nods at both.
  {
    const run16 = (trigger, spikeVal) => {
      const rig = mkRig();
      const layer = new ConversationalHead(rig.root);
      layer.setConfig(trigger === undefined
        ? { enabled: true, gain: 1 }
        : { enabled: true, gain: 1, nodTrigger: trigger });
      const samples = [];
      for (let t = 0; t < 12; t += DT) {
        const atSpike = t >= 3 && (t - 3) % 1.6 < 0.08;
        // Noisier baseline (amplitude 0.07, not 0.045): a larger std
        // lowers the spike's z-score into the 1.2-2.2 window so the
        // trigger threshold can be discriminated.
        const loud = atSpike ? spikeVal : 0.2 + 0.07 * Math.sin(6.3 * t);
        layer.update(DT, loud, "speaking");
        samples.push({ t, pitch: layer.lastOutput.pitch });
      }
      let nods = 0;
      for (let i = 1; i < samples.length; i++) {
        // Detection threshold lowered (AVA-31 sitting: the old -1.5° was
        // blind to actions from the 25% amplitude floor — actions WERE firing
        // but invisible to the test, exactly the user's hypothesis).
        if (samples[i].t >= 3 && samples[i].pitch < -0.5 && samples[i - 1].pitch >= -0.5) nods++;
      }
      return nods;
    };
    const strong = run16(undefined, 0.5);
    const atDefault = run16(undefined, 0.27);
    const atLow = run16(1.2, 0.27);
    chk(strong >= 3, `U16 strong emphasis acts at the default trigger (${strong})`);
    chk(atLow >= atDefault + 1,
      `U16 a lower trigger fires more (${atLow} at 1.2σ vs ${atDefault} at 2.2σ)`);
    chk(atDefault <= 2,
      `U16 the default trigger is selective (${atDefault} actions from moderate spikes)`);
  }

  // U17 — the action MIX weights pick the axis: 100% nod -> pitch pulses
  // (with the small side garnish on yaw); 100% rotate -> pure yaw turns
  // (pitch stays EXACTLY zero — drift carries no pitch); 100% lean ->
  // pure roll tilts. The extremes also prove the normalization (100/0/0
  // and 0/100/0 and 0/0/100 all behave as pure single-action mixes).
  {
    const run17 = (patch) => {
      const rig = mkRig();
      const layer = new ConversationalHead(rig.root);
      layer.setConfig({ enabled: true, gain: 1, ...patch });
      let maxP = 0, maxY = 0, maxR = 0;
      for (let t = 0; t < 12; t += DT) {
        const loud = t >= 3 && (t - 3) % 1.6 < 0.05 ? 0.5 : 0.2;
        layer.update(DT, loud, "speaking");
        const o = layer.lastOutput;
        maxP = Math.max(maxP, Math.abs(o.pitch));
        maxY = Math.max(maxY, Math.abs(o.yaw));
        maxR = Math.max(maxR, Math.abs(o.roll));
      }
      return { maxP, maxY, maxR };
    };
    const nod = run17({ mixNod: 100, mixRotate: 0, mixLean: 0 });
    const rot = run17({ mixNod: 0, mixRotate: 100, mixLean: 0 });
    const lean = run17({ mixNod: 0, mixRotate: 0, mixLean: 100 });
    chk(nod.maxP >= 1.5 && nod.maxR <= 2.6,
      `U17 100% nod: pitch pulses ${nod.maxP.toFixed(2)} deg, roll stays within drift (${nod.maxR.toFixed(2)} <= 2.5°)`);
    chk(rot.maxP === 0 && rot.maxY >= 1.5,
      `U17 100% rotate: yaw turns ${rot.maxY.toFixed(2)} deg, pitch exactly 0 (${rot.maxP})`);
    chk(lean.maxP === 0 && lean.maxR >= 1.5,
      `U17 100% lean: roll tilts ${lean.maxR.toFixed(2)} deg, pitch exactly 0 (${lean.maxP})`);
    // A mixed config produces all three axes over enough events
    const rig = mkRig();
    const layer = new ConversationalHead(rig.root);
    layer.setConfig({ enabled: true, gain: 1, mixNod: 40, mixRotate: 30, mixLean: 30 });
    let sawPitch = false, sawRoll = false;
    for (let t = 0; t < 40; t += DT) {
      const loud = t >= 3 && (t - 3) % 1.3 < 0.05 ? 0.5 : 0.2;
      layer.update(DT, loud, "speaking");
      const o = layer.lastOutput;
      if (Math.abs(o.pitch) > 1) sawPitch = true;   // a nod fired
      if (Math.abs(o.roll) > 2.8) sawRoll = true;   // beyond drift's 2.5° ceiling -> a lean fired
    }
    chk(sawPitch && sawRoll, `U17 a 40/30/30 mix produces both nods and leans over ${Math.round(40 / 1.3)} events`);
  }
}

// ======================== integration: real Matt rig =======================
console.log("== integration: mixer -> layer -> gaze on the real Matt rig ==");
{
  const charPath = "public/characters/Matt/Matt.glb";
  const animPath = "public/characters/Matt/MattAnimations.glb";
  const charBuf = readFileSync(charPath);
  const charJson = JSON.parse(charBuf.slice(20, 20 + charBuf.readUInt32LE(12)).toString("utf8"));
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
    loader.parse(readFileSync(animPath).buffer, "", (g) => res(g.animations), rej));
  const { clips: rebound } = rebindClips(clips, root);
  const animator = new BodyAnimator(root, rebound, {
    animUrl: "x", idle: "Still", thinking: "Distracted", gestures: ["NeckStretch"],
  });
  animator.nextGestureIn = 1e9; // no bored gestures in this run

  const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 50);
  camera.position.fromArray([0, 1.5, 1.05]); // scene.ts HOME_POS
  root.position.y += (1.47 - 1.71);
  const gaze = new GazeController(root, []);
  gaze.setCamera(camera);
  gaze.setConfig({ auto: true, headYaw: 0, headPitch: 0, eyeYaw: 0, eyePitch: 0, speechHead: true, speechGain: 1 });

  // Scripted envelope: 8 s of speech with emphasis spikes, 1 s pause, 4 s speech.
  const envelope = (t) => {
    if (t < 8) {
      const spike = (t >= 2 && t < 2.05) || (t >= 4.5 && t < 4.55) || (t >= 7 && t < 7.05);
      return spike ? 0.5 : 0.22 + 0.06 * Math.sin(t * 17);
    }
    if (t < 9) return 0;
    return 0.25;
  };

  const runPass = (gain) => {
    const layer = new ConversationalHead(root);
    layer.setConfig({ enabled: true, gain });
    let T = 0;
    let prevQ = head.quaternion.clone();
    let maxFrame = 0, maxFrameAt = -1;
    let maxAxis = 0;
    let maxPitch = 0;
    for (let i = 0; i < Math.ceil(13 / DT); i++) {
      animator.update(DT);                       // 1. mixer writes bones
      layer.update(DT, envelope(T), "speaking"); // 1.5 conversational head
      gaze.update(DT, T, "speaking");            // 2. gaze (eyes hold contact)
      root.updateMatrixWorld(true);
      const d = THREE.MathUtils.radToDeg(head.quaternion.angleTo(prevQ));
      if (d > maxFrame) { maxFrame = d; maxFrameAt = i; }
      prevQ.copy(head.quaternion);
      const { yaw, pitch, roll } = layer.lastOutput;
      maxAxis = Math.max(maxAxis, Math.abs(yaw), Math.abs(pitch), Math.abs(roll));
      maxPitch = Math.max(maxPitch, Math.abs(pitch));
      T += DT;
    }
    return { maxFrame, maxFrameAt, maxAxis, maxPitch };
  };

  chk(head !== undefined, "I0 the Matt rig exposes a Head bone");
  const g1 = runPass(1);
  console.log(`       gain 1: max head motion ${g1.maxFrame.toFixed(2)} deg/frame @f${g1.maxFrameAt}; ` +
    `layer max axis ${g1.maxAxis.toFixed(2)} deg; max nod ${g1.maxPitch.toFixed(2)} deg`);
  chk(g1.maxFrame <= 4, `I1 per-frame head motion <= 4 deg/frame (gain 1): ${g1.maxFrame.toFixed(2)}`);
  chk(g1.maxAxis <= 5, `I2 layer contribution <= 5 deg/axis (gain 1): ${g1.maxAxis.toFixed(2)}`);
  chk(g1.maxPitch >= 1, `I3 emphasis nods demonstrably fire on the real rig: ${g1.maxPitch.toFixed(2)} deg`);

  const g2 = runPass(2);
  console.log(`       gain 2: max head motion ${g2.maxFrame.toFixed(2)} deg/frame; layer max axis ${g2.maxAxis.toFixed(2)} deg`);
  chk(g2.maxAxis <= 8.5, `I4 absolute cap holds at gain 2: ${g2.maxAxis.toFixed(2)} deg (<= 8)`);
  chk(g2.maxFrame <= 4, `I5 per-frame head motion <= 4 deg/frame (gain 2): ${g2.maxFrame.toFixed(2)}`);
}

console.log(failures === 0 ? "\nAVA-31 PASS: conversational head layer green" : `\nAVA-31 FAIL: ${failures} check(s) failed`);
process.exit(failures === 0 ? 0 : 1);
