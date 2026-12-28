# Character assets

Drop ARKit-rigged GLB files here (e.g. `my-avatar.glb`). They are served at
`/characters/<name>.glb` — pick "ARKit GLB" in the UI and enter that path, or
set `VITE_CHARACTER_GLB=/characters/my-avatar.glb` at build time.

Requirements:
- GLB with **ARKit morph targets** (52 canonical names, or close variants —
  the loader matches case-insensitively and ignores non-alphanumerics).
- Sources: Avaturn, Avatar SDK (free tier), TurboSquid/Sketchfab ("ARKit
  blendshapes"), or self-hosted Ready Player Me exports.

Keep files small for the browser: < 10 MB, Draco-compressed if possible.

## Optional body-animation clips

Full-body characters can ship a sibling animation file named
`<Character>Animations.glb`. Add its idle/thinking/gesture clip names to the
explicit mapping in `src/avatar/bodyAnimation.ts` (`KNOWN_CHARACTERS`); gesture
names there are the allowlist the scheduler can play.

## Additive gesture siblings (AVA-29)

A character whose animation source also carries `<clip>_Add` variants plays
its gestures as **additive layers** over the uninterrupted base loop — no
rest-pose bridge, no exit crossfade; entry/exit are weight fades. Ship them
as `<Character>_additive.glb` next to the character GLB (see
`AfroMale/AfroMale_additive.glb` — the originals plus the `_Add` variants in
one file). Asset contract, enforced by `.smoke/additive_gesture_smoke.mjs`:

- `_Add` clips are **quaternion-only deltas** relative to their own clip's
  first frame (`self@t0` — equivalent to three.js
  `AnimationUtils.makeClipAdditive(clip, 0, clip)`), and **exactly identity
  at both endpoints** (gate: ≤ 2°).
- Roles come from the mapping alone: base clips (idle/thinking) are **never**
  additive — `DwarfIdle` is AfroMale's base loop, not a gesture. Wiring a
  base clip as a gesture is rejected with a warning.
- A wired gesture without an `_Add` variant is warned and skipped — it does
  **not** silently fall back to the bridge.
- Characters without `_Add` variants keep the bridge path unchanged.

**Keep both gesture-boundary safeguards for every new gesture:**

- On the bridge path, `BodyAnimator` bridges each gesture's first and last
  segment to the idle rest pose. Do not treat a small sampled endpoint gap
  as proof that the runtime action's exact terminal sample is safe.
- Natural completion must pause on the last pre-terminal sample and start the
  normal `GESTURE_EXIT` crossfade *before* the mixer evaluates the exact clip
  duration — **for additive gestures too**: their terminal delta is identity
  by the asset gate, but the same runtime-sample protection stays. A runtime
  terminal sample produced an ~11° Head-bone jump on
  AfroMale despite the bridge's sampled tail being smooth. Do not move this
  transition back to the post-mixer `isRunning()` completion check.

The cap/interrupt exit is a separate path and should retain its settle behavior.
When adding or changing clips, run the standard gesture-exit smoke and exercise
multiple reused cycles on the real character rig:

```sh
cd frontend
npx esbuild src/avatar/bodyAnimation.ts --bundle --format=esm --external:three --outfile=.smoke/bodyAnimation.bundle.mjs
npx esbuild src/avatar/gaze.ts --bundle --format=esm --external:three --outfile=.smoke/gaze.bundle.mjs
npx esbuild src/avatar/conversationalHead.ts --bundle --format=esm --external:three --outfile=.smoke/conversationalHead.bundle.mjs
node .smoke/additive_gesture_smoke.mjs
node .smoke/gesture_exit_smoke.mjs
node .smoke/conversational_head_smoke.mjs
node .smoke/head_glitch_hunt.mjs NeckStretch home matt auto 0.016667 3
node .smoke/head_glitch_hunt.mjs ArmStretch home afromale auto 0.016667 3
```

In `head_glitch_hunt.mjs`, replace the gesture name with the clip under test
(`ArmStretch`/`NailIdle` for afromale's additive bored gestures; `NeckStretch`
etc. for matt's bridge path) and use `matt` or `afromale` for the character
argument. The final arguments set
gaze mode, frame delta (seconds), and repeated cycle count.
