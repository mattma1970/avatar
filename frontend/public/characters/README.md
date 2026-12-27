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

**Keep both gesture-boundary safeguards for every new gesture:**

- `BodyAnimator` bridges each gesture's first and last segment to the idle
  rest pose. Do not treat a small sampled endpoint gap as proof that the
  runtime action's exact terminal sample is safe.
- Natural completion must pause on the last pre-terminal sample and start the
  normal `GESTURE_EXIT` crossfade *before* the mixer evaluates the exact clip
  duration. A runtime terminal sample produced an ~11° Head-bone jump on
  AfroMale despite the bridge's sampled tail being smooth. Do not move this
  transition back to the post-mixer `isRunning()` completion check.

The cap/interrupt exit is a separate path and should retain its settle behavior.
When adding or changing clips, run the standard gesture-exit smoke and exercise
multiple reused cycles on the real character rig:

```sh
cd frontend
npx esbuild src/avatar/bodyAnimation.ts --bundle --format=esm --external:three --outfile=.smoke/bodyAnimation.bundle.mjs
npx esbuild src/avatar/gaze.ts --bundle --format=esm --external:three --outfile=.smoke/gaze.bundle.mjs
node .smoke/gesture_exit_smoke.mjs
node .smoke/head_glitch_hunt.mjs DwarfIdle home afromale auto 0.016667 3
```

In `head_glitch_hunt.mjs`, replace `DwarfIdle` with the gesture under test and
use `matt` or `afromale` for the character argument. The final arguments set
gaze mode, frame delta (seconds), and repeated cycle count.
