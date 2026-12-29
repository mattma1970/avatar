# HANDOFF NOTES - next agent (opencode + third-party coding model)
Date: 2026-12-26 (session 3, mid-session update). Supersedes the 2026-12-24 draft.
Session 3 so far: restored the full stack after a machine shutdown (NIM gotcha:
compose up WITHOUT A2F_3D_MODEL_NAME recreates the containers with an EMPTY
model name and init dies on `_stylization_config.yaml` — always pass
A2F_3D_MODEL_NAME=claire; engines are cached in the named volume so init is
fast), committed the session-2 straggler (viewport drag/zoom view controls,
built+verified live), SHIPPED whole-body RPM animations (open item 3b):
state-driven clip crossfades + occasional gestures via THREE.AnimationMixer,
ground disc follows full-body feet, agent state finally wired to
avatar.setState, Draco decoder vendored (RPM anim GLBs declare it REQUIRED
even with zero meshes — a bare GLTFLoader throws; this WOULD have broken the
browser). THEN SHIPPED A GAZE LAYER (user report: "character looks at a
distant point above my head"): measured the Still clip's baked gaze (16.5°
off camera at live loop positions), built avatar/gaze.ts — eyes lead to the
camera (clamped ±28° yaw /±22° pitch), head trails 35%, wander/saccades/
glance-aways for life, steady look-away while thinking, manual resting
head/eye offsets (GazePanel topbar toggle, per-character localStorage,
auto on/off), eyeLook-morph + sway-pivot fallback for head-only assets.
Two bugs caught headlessly BEFORE shipping: scratch-quaternion aliasing in
the conjugation (0.3° command → 37.7° rotation, divergence to the clamps)
and an inverted pitch sign in the Euler convention. All committed (HEAD
4240562), images rebuilt, live on :8080. Headless smoke tests verify both
layers against the real Matt rig + clips: frontend/.smoke/body_smoke.mjs +
gaze_smoke.mjs (node + esbuild bundles; regen via .gitignore comment).
NOT yet judged in a browser by the user.
AVA-29 (2026-12-28) re-based the gesture layer: characters whose animation
source carries `<clip>_Add` variants (AfroMale_additive.glb — quaternion
deltas, identity at both endpoints, self@t0 convention) play gestures as
ADDITIVE layers over an uninterrupted base loop (AfroMale's base is now
DwarfIdle) — no rest-pose bridge, no exit crossfade; Matt keeps the
AVA-21/22 bridge path until it ships its own additive sibling (AVA-30).
REVIEW follow-up same day: NailIdle is a BORED GESTURE (like ArmStretch,
50/50 after GESTURE_IDLE_DELAY=15s of TRUE idle — speaking/listening/
thinking pause AND reset the clock), NOT AfroMale's thinking clip (no
thinking clip: the idle loop continues, gaze carries the look-away); and
App.tsx now gates the return to "idle" on BOTH the server finishing the
utterance AND the audio queue draining — the player's onEnded fires on
every queue drain (between sentences too) and used to flip the avatar to
"idle" mid-reply, where bored gestures fired while it talked.
Gate: .smoke/additive_gesture_smoke.mjs; convention + guards documented in
frontend/public/characters/README.md.
AVA-31 (2026-12-29, same session): CONVERSATIONAL HEAD MOTION — a
procedural layer (avatar/conversationalHead.ts) writing the Head/Neck
bones additively between the mixer and gaze: while speaking, slow
yaw/tilt drift + emphasis NODS (2–5°) fired by RMS z-score over a
rolling ~1.6 s baseline read from an AnalyserNode in the player's audio
graph (pauses ≥ 0.3 s settle; the nod gap GROWS with recent density +
a 6/12 s cap, so constant emphasis never bobs); while listening,
affirmation nods (2–4°) on interim STT results, throttled ≥ 2 s. The
pitch axis belongs to nods only (drift = turns/tilts), so nothing
stacks past the 8° absolute cap. Settings (on/off, 0–2x gain, nod max
angle, dip/recovery times, min nod gap) ride GazeConfig — per-character
localStorage, GazePanel; the nod pulse is EASED (smoothstep). Gate:
.smoke/conversational_head_smoke.mjs. Same sitting: the utterance
lifecycle was HARDENED — idle retirements only from speaking/thinking
(never clobber a pending request's thinking or a mic hold), onBegin
re-asserts thinking (a stale drain could leave idle through the next
request's wait), barge-in detaches the utterance id (the server checks
cancel BETWEEN sentences — one in flight could still play over the
hold), the player's first-play latch re-arms on true drain, and a bored
gesture still fading when activity starts is compressed to the 0.25 s
snap (its 1.2 s natural fade used to bleed into a reply's first
sentence — the "gesture plays while speaking" report). Status
transitions log as [status] ... for sittings.
Session 2 delivered, in order: RPM character support (multi-morph-mesh
driving + head framing, Matt + AfroMale), Kokoro voice selector (28 packs),
A2F expressiveness (actor presets + tuning panel + saved custom actors),
the james-not-claire serving discovery, and the full agent loop
(browser STT -> local llama.cpp LLM on the same GPU -> streaming avatar
replies, ~500 ms to first audio). All shipped, verified, committed and
pushed (HEAD 53ca534).

## Mission
Improve the avatar's lip-sync quality. Established by audit: the head model
(arkit52.glb, 52 morphs) is GOOD - all morphs wired, correctly placed, full-weight
jawOpen moves verts ~13% of head height. The weakness is the CPU-side driver: a
hand-written phoneme->ARKit table with small amplitudes (vowel jawOpen <=0.55)
plus 90ms smoothing = subtle mouths. Fix path = drive the same morphs with
NVIDIA Audio2Face-3D NIM on the GPU (Option A, containerized). That client code
is COMPLETE but has NEVER BEEN RUN.

## GPU policy (changed 2026-12-23)
The 24GB GPU is DEDICATED to Audio2Face-3D NIM. The local coding model no longer
runs on this box at all (coding happens via third-party API). Consequences:
- scripts/gpu-to-a2f.sh, gpu-to-agent.sh, gpu-status.sh are DEPRECATED (kept for
  reference only). There is no model-swap dance anymore.
- To run NIM: just start it. No unload step.

## Current state
- backend/app/facesource/__init__.py factory order: A2FNimSource (if A2F_NIM_URL)
  -> A2FBridgeSource (if A2F_BRIDGE_PATH; Option B, binary never built) ->
  PhonemeFaceSource (default fallback, keep it alive, do not delete).
- backend/app/facesource/a2f_nim.py: full streaming gRPC client. Request:
  AudioStreamHeader{PCM,mono,sr,16-bit} -> 100ms AudioWithEmotion chunks ->
  EndOfAudio on A2FControllerService.ProcessAudioStream. Response: one-time
  blendshape-names header + FloatArrayWithTimeCode weights, resampled to
  FACE_FPS into dense 52-vectors. Failures raise FaceSourceUnavailable.
- Deps: requirements.txt has grpcio + ./proto/wheels/nvidia_ace-1.2.0-*.whl
  (compiled protos, upstream Apache-2.0). Dockerfile COPYs proto/wheels/.
- NIM deployment: ~/a2f-samples/quick-start docker compose, tag
  nvcr.io/nim/nvidia/audio2face-3d:1.3 (35.9 GB), TWO services: one-shot TRT
  model-gen then serving. Needs NGC_API_KEY exported by the user.
- SWITCHOVER COMPLETE (2026-12-23, this session) - the NIM client code ran
  for the first time and WORKED with no schema drift (wheel 1.2.0 vs image
  1.3 was fine for ProcessAudioStream).
  - Serving endpoint: host network, bidirectional gRPC on 0.0.0.0:52000
    (configs/deployment_config.yaml). Serving container name:
    quick-start-a2f-3d-service-1.
  - Backend container (bridge network) reaches it via
    grpc://host.docker.internal:52000 (extra_hosts host-gateway mapping in
    docker-compose.yml). Repo .env now pins FACE_SOURCE=a2f +
    A2F_NIM_URL durably (any bare `docker compose up -d` keeps them).
  - GOTCHA fixed: quick-start/a2f-3d-init-data bind dir must be
    world-writable (chmod 777) - the NIM image runs as uid 1000 (nvs) and
    TRT engine saving fails silently otherwise (init exits 1).
  - GOTCHA learned: the 35.9GB image pull shows long silent phases (disk
    extraction/checksum), which look like stalls. Disk IO (/proc/diskstats
    deltas) is the reliable liveness signal, not RX counters or log lines.
- QUALITY DEBUG TOOLING BUILT + verified: per-utterance dumps
  (backend/app/facedump.py, FACE_DUMP_DIR=/dumps -> repo ./dumps/),
  offline capture (backend/scripts/dump_utterance.py, --reuse replays a
  dump's exact audio through another source for apples-to-apples A/B),
  offline report (backend/scripts/face_report.py), frontend HUD
  (frontend/src/debug/hud.ts, topbar checkbox; playhead + top-5 weights).
  Both docker images rebuilt with all of it.
- A/B RESULT (same sentence, same Kokoro audio, first NIM run):
  phoneme baseline dumps/20261223T074947_phoneme-baseline-19c73f.json
  vs NIM dumps/20261223T105742_nim-5009f2.json:
    shapes active 8 -> 35 (of 52)
    jawOpen peak 0.43 -> 0.56;  motion 0.68 -> 1.22 /s
    jawOpen corr(audio env) +0.27 -> +0.43
    mouth energy 2.16 -> 4.99 /s
  I.e. the NIM more than doubles mouth motion, uses 4x more of the face,
  and tracks the audio envelope better - quantified confirmation of the
  audit's diagnosis (phoneme table amplitudes too small).
- SUBJECTIVE JUDGMENT (2026-12-23 evening, user verdict): NIM CLEARS THE
  BAR. "Really impressive"; the only visible flaw was first-utterance
  desync (audio started ~0.3-1.1 s before the mouth moved, then snapped
  into sync) - diagnosed and fixed the same evening (next bullet).
- LEVEL 1 STREAMING SHIPPED (2026-12-23 evening): face frames now relay to
  the client INCREMENTALLY while the NIM processes (it runs ~8x real time),
  instead of one whole-sentence batch after EndOfAudio.
  - Root cause of the desync: orchestrator sent audio, then awaited the
    full NIM batch; client decays to neutral while faceBuffer is empty
    (App.tsx render loop), then snaps to the audio-clock position when the
    batch lands. Window = NIM round trip + 0.15 s player lead; scales with
    sentence length (worst on the long standard sentence = first test of a
    sitting). NOT NIM cold-start: 0.5 s batch latency even after 11 h idle
    (TRT engines stay resident, 5.5 GB VRAM); not the frames themselves
    (mouth moves 60-200 ms BEFORE speech onset in every dump).
  - Changes: a2f_nim.py generate_stream() - incremental causal resampler
    (identical semantics to the old batch loop incl. the 1e-6 row/frame
    tolerance); generate() is now a collector over it. orchestrator.py
    _face_frames() - producer thread -> asyncio.Queue -> each batch relayed
    as its own face message; non-streaming sources keep the single-batch
    path; FaceSourceUnavailable still degrades to audio-only. Frontend
    UNCHANGED: it already samples partial buffers (sampleFrames) and holds
    the last pose when the playhead runs past the arrived wavefront.
  - Verified: (1) regression - dump_utterance --reuse on the baseline audio
    through the new code is BYTE-IDENTICAL to the batch-mode recheck dump
    (126/126 frames, 0 mismatches); (2) live - new scripts/ws_stream_probe.py
    (times every WS message): first face batch 34 ms after the sentence
    message (player lead is 150 ms, so frames arrive before audio is
    audible), 125 batches for the 4.15 s sentence, NIM pass done ~0.5 s in;
    (3) A/B report unchanged vs the batch-mode run. Backend image rebuilt;
    both changes are backend-only.
  - Note: TTFA unchanged (audio still goes first, whole-sentence WAV).
    ~125 tiny face messages per sentence is fine on localhost; coalescing
    (flush every ~100 ms) is a micro-optimization if ever needed.
- Live stack: docker compose ps shows backend (face source
  audio2face-3d-nim) + frontend (HUD build). UI at http://localhost:8080.
  Default character is now the ARKit GLB head (/characters/arkit52.glb,
  2026-12-23 evening) instead of the procedural placeholder - matches the
  test protocol (judge the NIM on the real 52-morph head).
- USER'S OWN AVATAR ADDED + MADE WORKING (2026-12-24 session): the user
  dropped in a Ready Player Me full-body export
  frontend/public/characters/Matt/{Matt.glb, MattAnimations.glb} (untracked).
  Matt.glb: 67 morphs per mesh, ALL 52 ARKit shapes incl. tongueOut; morphs
  live on EyeLeft/EyeRight/Wolf3D_Head/Wolf3D_Teeth/Wolf3D_Beard (beard only
  32/52 - no eye/brow shapes, fine). MattAnimations.glb = RPM skeletal
  animation export (idle/walk clips, zero morphs) - unused for lip-sync,
  kept for possible idle body animation later.
  Two frontend changes were needed (both shipped + image rebuilt):
  1. ARKitGLBAvatar now drives EVERY morph-carrying mesh, each with its own
     shape->index map (old code drove only the FIRST morph mesh, which for
     Matt is EyeLeft -> mouth would have been frozen; README's "drop in a
     GLB, no code changes" promise now actually holds for RPM assets).
  2. Auto-frame now frames the UNION of morph meshes (the animated head
     region) instead of the whole scene: head-only assets (arkit52.glb)
     behave identically (single morph mesh = whole asset); full-body
     characters get a head-filling frame with the body hanging below
     (Matt: scale 2.30x, eye anchor y=1.708 vs real eyes 1.71-1.74).
  Also: character picker choice persists (localStorage character.kind /
  character.glb, saved on blur - judging sessions involve reloads), and the
  frontend image was rebuilt so /characters/Matt/Matt.glb actually serves
  (before: built pre-drop, nginx served the SPA fallback instead).
  Browser console on Matt load should say: "matched 52/52 ARKit shapes
  across 5 mesh(es): EyeLeft 52, EyeRight 52, Wolf3D_Head 52,
  Wolf3D_Teeth 52, Wolf3D_Beard 32".
  SECOND RPM CHARACTER ADDED (2026-12-24): frontend/public/characters/AfroMale/
  (AfroMale.glb + AfroMaleAnimationsv3.glb, user-dropped). Same RPM layout
  (67 morphs on EyeLeft/EyeRight/Wolf3D_Head/Wolf3D_Teeth, all 52 ARKit, no
  beard mesh); head region y 1.52-1.83 identical to Matt -> same framing
  (scale 2.30x, eye anchor 1.708). Animationsv3 = pure animation export, no
  meshes, unused. Frontend rebuilt + verified serving (200, full bytes).
  Console on load: "matched 52/52 across 4 mesh(es)".
  Character swap is CLIENT-side only: same NIM face stream, same dumps - no
  re-dumping needed; judging Matt vs arkit52 is purely visual. NOT yet
  judged in a browser as of handoff write.
- VOICE SELECTOR SHIPPED (2026-12-24 session, same day): Matt needed a male
  voice; KokoroTTS was hardcoded af_heart (American female).
  - Catalog: backend/app/tts/voices.py - the 28 ENGLISH Kokoro packs
    (am_*/af_*/bm_*/bf_*; other languages need their own KPipeline G2P).
    NO Australian voices exist in Kokoro-82M (English = US/UK only);
    closest male read: bm_george/bm_daniel/bm_fable/bm_lewis. Told the user.
  - Protocol: speak message takes optional "voice" (validated against the
    catalog in orchestrator; unknown -> warning + engine default, never
    reaches Kokoro's loader); TTSEngine.synthesize(sentence, voice=None);
    KPipeline takes voice per call and caches packs (verified end-to-end:
    af_heart vs am_michael vs bm_george all synthesized distinct WAVs).
    am_michael + bm_george packs are now pre-cached in the models volume.
  - GET /voices -> {engine, default, voices:[{id,name,accent,gender,label}]}
    (empty list for the stub engine; UI hides the dropdown). nginx already
    proxied /api/* -> backend, so the UI fetches /api/voices; vite dev
    proxy gained /api too.
  - UI: "Voice:" dropdown in the bottom bar next to the character picker,
    labels like "George · UK male"; persisted in localStorage
    (character.voice) like the character choice; sent with every speak.
  - Backend + frontend images rebuilt, live, verified: /voices via nginx
    (28 voices), WS speak with voice=am_michael streams fine, xx_bogus
    falls back to af_heart with a warning.
  - A/B NOTE: voice changes the audio -> changes NIM input. For FACE A/B
    comparisons keep the voice fixed (ground rule: same sentence AND same
    voice). Voice A/B (which voice suits Matt) is a separate, subjective
    test.
- A2F EXPRESSIVENESS LAYERS mapped (2026-12-24): five knobs exist.
  (1) actor presets claire/mark/james = different motion param sets (mark:
  input_strength 1.3, lower_face_strength 1.4, lower_face_smoothing 0.0023
  vs claire 0.006, heavy lids, lips apart) - per-request via gRPC header;
  (2) regression vs diffusion inference (server YAML, restart);
  (3) A2E emotion engine (already ON; emotion_strength 0.6, 10 emotions,
  forceable via AudioWithEmotion preferred emotions - we send none);
  (4) FaceParameters.float_params per request (the expressiveness dials);
  (5) BlendShapeParameters per-shape gain/offset (the quirk layer;
  proto notes JawOpen/MouthSmile have strongest visual impact).
  KEY ARCHITECTURE FACT: layers 3-5 ride on the AudioStreamHeader of EVERY
  ProcessAudioStream call -> per-utterance switching with NO NIM restart.
  Only model identity + regression/diffusion need a restart. Caveat:
  input_strength exists only in the server YAML (not per-request).
- EXPERIMENT 1 DONE + ACTOR SELECTOR SHIPPED (2026-12-24):  - backend/app/facesource/a2f_styles.py: presets (verbatim from the
    quick-start YAMLs, snake->camel key translation) + resolve_style() +
    STYLE_META labels. A2F_STYLE / A2F_FACE_PARAMS env (compose passes
    them); unknown names/keys fail LOUDLY at startup.
  - a2f_nim.py: style params attach to the AudioStreamHeader per stream;
    set_style(preset) switches at runtime (orchestrator forwards the speak
    message's "style" field; unknown -> warning + keep current);
    self.name tracks the active style so DUMPS + /health record it
    (e.g. source: "audio2face-3d-nim[mark]") - A/B bookkeeping for free.
  - GET /styles (nginx /api/styles): presets + default; empty list when
    the NIM is not the active source (UI hides the dropdown).
  - UI: "Actor:" dropdown next to Voice (labels like "Mark · expressive"),
    localStorage character.actor, sent on every speak. Backend default
    comes from A2F_STYLE; .env pins A2F_STYLE=mark (durable across bare
    `docker compose up -d`).
  - VERIFIED: (a) no-style path regression - dump_utterance --reuse on the
    baseline audio is BYTE-IDENTICAL to the 20261223T222407 recheck
    (126/126 frames, 0 mismatches); (b) header params are HONORED by the
    server (mark-style run differs from no-style in 126/126 frames);
    (c) A/B same audio, claire defaults vs mark params:
      jawOpen peak 0.56 -> 0.68, motion 1.22 -> 1.46/s,
      mouth energy 4.99 -> 6.37/s, shapes 35 -> 37,
      jawOpen corr(env) +0.43 -> +0.43 (sync fidelity preserved!)
    (d) live switching james/bogus/mark through the WS: dumps label each,
    bogus warns + keeps current, /health follows.
- TUNING PANEL SHIPPED (2026-12-24, "sliders for actor parameters"):
  hybrid design — blendshape multipliers ALONE would be insufficient (the
  presets differ only via face params; smoothing/strength aren't per-shape;
  blink is blinkStrength) so the panel has both layers, overlaid on the
  selected actor preset:
  - 9 face-param dials (a2f_styles.FACE_CONTROLS): lower/upperFaceStrength,
    lower/upperFaceSmoothing, skinStrength, faceMaskLevel, blinkStrength,
    eyelidOpenOffset, lipOpenOffset (ranges/labels/steps in the catalog).
  - 11 curated bs multipliers (BS_CONTROLS, PascalCase NIM names):
    JawOpen, MouthClose, MouthFunnel, MouthPucker, MouthSmile L/R (separate
    for asymmetry), BrowInnerUp, BrowDown L/R, EyeWide L/R.
  - Flow: GET /styles now carries styles[].params (panel init) + controls
    catalog -> UI sliders (src/ui/ActorPanel.tsx, right side below the HUD,
    "Tune" topbar toggle, localStorage character.panel keyed to the actor)
    -> speak message face_params/bs_multipliers (sent only when dirty;
    absent CLEARS the overlay) -> orchestrator validate_controls (clamp to
    catalog ranges, drop unknown keys with warnings - keys are
    case-sensitive PascalCase) -> A2FNimSource.set_controls() overlay
    merged over the preset in every stream header; blendshape multipliers
    go as BlendShapeParameters.bs_weight_multipliers (offsets NOT exposed
    yet - the resting-pose quirk layer is a future addition).
  - Dumps self-label tuned runs "audio2face-3d-nim[mark+tuned]".
  - VERIFIED same sentence, mark vs mark+tuned (lowerFaceStrength 2.0,
    smoothing 0.001, JawOpen x1.5): jawOpen peak 0.67 -> 0.99 (+48%),
    motion 1.47 -> 2.30/s, mouth energy 6.37 -> 8.24/s, corr(env)
    +0.44 -> +0.42 (sync essentially preserved at extreme settings).
    Bogus/wrong-case keys dropped with warnings; plain speak clears the
    overlay. Images rebuilt, live.
- BILABIAL OVERLAP DIAGNOSED + LIP TOOLKIT ADDED (2026-12-24): user report
  - on m/b/p the lower lip covered the upper lip (unnatural). Dump
  diagnosis (per-word phoneme timestamps -> closure-instant weights, mark
  style): the NIM's closure recipe is mouthClose 0.27-0.63 +
  mouthRollUpper up to 0.60 with ~ZERO mouthUpperUp counterweight; on RPM
  rigs the rolled upper lip retracts visually -> lower lip overshoots.
  (mouthShrugLower also spikes 0.95 elsewhere - a secondary suspect.)
  Fix = blendshape multiplier layer; BS_CONTROLS expanded 11 -> 19 with
  the complete lip-closure balance set grouped under "lips": JawOpen,
  MouthClose, Roll L/U, Shrug L/U, LowerDown L/R, UpperUp L/R, Funnel,
  Pucker (+ smile/brows/eyes groups; ActorPanel renders bs subgroups).
  VERIFIED recipe (same sentence, closure instants): RollUpper 0.4 +
  Close 0.8 + UpperUp 1.4 + ShrugLower 0.5 -> roll 0.62->0.24, close
  0.67->0.50, seal still complete (0.32-0.50), no overlap overshoot.
  NOTE: this balance is per-RIG aesthetics (NVIDIA template head is
  authored for it; arkit52.glb may not need the fix). Possible follow-up:
  per-character default overlays instead of one global panel state.
- CUSTOM ACTORS (save-your-tuning) SHIPPED (2026-12-24): the tuning panel
  has "Save as actor" - POST /api/styles {name, base, face_params,
  bs_multipliers} -> backend validates (slug from name, builtin names
  reserved, keys/limits via validate_controls, unknown keys REJECTED)
  and writes ./custom-styles/<slug>.json (bind-mounted, committable,
  survives rebuilds; atomic tmp+rename write). Saved actors then:
  - appear in the Actor dropdown (GET /styles marks them custom:true with
    base + merged params + their bs_params);
  - select cleanly: speak "style": <slug> -> resolve_actor() -> full
    header (base preset's NON-slider params inherited + saved face params
    + saved bs multipliers as the style-level bs layer);
  - are valid as A2F_STYLE in .env (resolve_actor covers env too);
  - load back into the sliders on selection (initPanel uses bs_params;
    further tweaks are the usual overlay on top -> "[slug+tuned]" dumps);
  - chain: saving while editing a custom actor uses its builtin base.
  VERIFIED: file lands in ./custom-styles; dropdown lists it; WS speak
  with the slug produced [matt-tuned] dumps with the saved multipliers
  measurably applied (roll cut ~40% at closures; jawOpen peak exactly
  x1.2); reserved name/unknown key/bad payload -> 400; overwrite works;
  unknown style in speak -> warning listing available actors.
  Test actor deleted - the user saves their own liked config via the UI.
- AGENT LOOP SHIPPED (2026-12-24 late): STT -> LLM -> avatar, end to end.
  - GPU POLICY REVISED (user decision): the 24GB GPU is no longer
    NIM-exclusive — an ~8B LLM brain runs alongside it (NIM ~5.5GB +
    LFM2-8B-A1B Q4_K_M ~5GB + KV -> ~12GB of 24GB, comfortable).
  - llm compose service: ghcr.io/ggml-org/llama.cpp:server-cuda,
    ENTRYPOINT is already llama-server (command = ARGS ONLY - first
    attempt passed the binary name and errored "invalid argument"),
    -hf ${LLM_HF_REPO:-LiquidAI/LFM2-8B-A1B-GGUF:Q4_K_M} -ngl 999
    -c 8192 --jinja; first up downloads ~5GB into the llm_models volume
    (several quiet minutes - watch `docker exec avatar-llm-1 du -sh
    /root/.cache`); OpenAI-compatible API, host debug port
    127.0.0.1:8001. LFM2-8B-A1B chosen: MoE 8B/1.5B-active -> fast token
    streaming -> low TTFA; official GGUF. Swap models via LLM_HF_REPO
    (Qwen3.6-35B-A3B etc. need ~20GB VRAM - does NOT fit alongside NIM).
  - backend/app/agent/llm_client.py: httpx SSE streaming chat-completions
    client (OpenAI-compatible - works against llama.cpp or any provider;
    LLM_BASE_URL/LLM_API_KEY/LLM_MODEL env) + sentences_from_deltas()
    chunker (terminal punctuation + whitespace -> sentence; 140-char
    word-boundary flush for unpunctuated runs; tail flush at stream end;
    unit-tested against token-boundary splits).
  - orchestrator: "chat" message (same voice/style/tuning overrides as
    speak via shared _apply_overrides); _speak refactored to
    _run_utterance(utt_id, async sentence source, ...) - speak feeds a
    list, chat feeds the LLM stream; each completed sentence goes to the
    transcript (agent_text msg) AND the existing TTS+NIM+relay path, so
    the avatar speaks from sentence 1 while the LLM still generates.
    History per session (system persona + bounded turns; failed/empty
    turns are not kept). LLM failure -> clean error mid-utterance.
    GOTCHA: `async for i, x in enumerate(agen)` does NOT work - explicit
    counter (the enumerate error surfaced as 'async_generator' object is
    not iterable).
  - frontend: Chat/Say mode select (localStorage composer.mode; Say =
    verbatim speak for testing/A-B), transcript panel (left, above the
    bottom bar; user bubbles + assistant replies grouped per utterance;
    interim STT text shown italic), push-to-talk mic (Web Speech API,
    Chrome/Edge only; holding it CANCELS the avatar first = barge-in;
    release sends the final transcript as chat; NO echo cancellation -
    headphones or talk-between-pauses).
  - VERIFIED: speak regression unchanged; chat with LLM down -> clean
    error + end; full e2e pending LLM download completion.
  - FIXED (2026-12-26, session 3): push-to-talk now HOLD-TO-CAPTURE. User
    report: the avatar replied before they finished talking. Root cause:
    Chrome's Web Speech recognizer finalizes a result on any mid-sentence
    PAUSE, and the old onresult sent chat the moment a final landed (plus
    continuous=false let the session die on pause, and trailing interim
    was dropped at release). New semantics in App.tsx: while the mic
    button is held, finals accumulate in a ref and NOTHING is sent;
    continuous=true + a fresh recognizer is spawned in onend whenever the
    session dies mid-hold (Chrome kills it on pause timeouts / network
    blips even in continuous mode); unrecoverable onerror (not-allowed /
    audio-capture / service-not-allowed) ends the hold; on release,
    stop() lets Chrome finalize pending speech, then onend sends the ONE
    accumulated transcript (trailing interim appended as a safety net,
    whitespace-collapsed), with a 600 ms fallback timer if onend never
    fires. Double-release/late-onend races are guarded by recogRef
    identity checks + idempotent send (refs cleared on send). Bonus: the
    avatar now shows the LISTENING state while the mic is held (body clip
    layer finally gets a listening signal; it was never set anywhere).
    Barge-in at button-down is unchanged.
  - STILL MISSING vs a real agent: end-of-speech detection (the mic is
    explicit-release only — Linear AVA-9/10/11), streaming STT (Web Speech
    is one-shot final transcripts, no partial audio to the server), AEC,
    tools/RAG, streaming TTS (Level 2).
  - FIXED (found live in chat): misaki leaves SOME tokens' start/end_ts
    None (quotes/numbers/ITN text, common in LLM output) -> kokoro_tts
    float(None) killed an utterance mid-reply ("synthesis failed: float()
    argument must be... NoneType"). Word timing is best-effort metadata
    (NIM path ignores it): None-timestamp tokens are now skipped and the
    whole per-chunk token loop is guarded so timing can NEVER fail
    synthesis. Verified on gnarly quote/number/dash/ellipsis sentences.
  - PROJECT TRACKING MOVED TO LINEAR (2026-12-26): one team AVA; three
    stage PROJECTS (NIM quality auditions / Level 2 streaming /
    Continuous voice input) + labeled backlog issues AVA-2..18; ground
    rules pinned as a team doc. The Open items section below is now a
    pointer + preserved facts. OpenCode reaches Linear via the official
    MCP server (OAuth, connected 2026-12-26; remote-box sign-in needed
    the API-driven attempt + serving the auth URL through the frontend
    container — one-time).

## Open items -> TRACKED IN LINEAR (AVA team) since 2026-12-26

Structure: finishable STAGES are Linear PROJECTS — "NIM quality
auditions" (AVA-2 mark/james stylization + AVA-3 diffusion), "Level 2 —
true end-to-end streaming" (AVA-4..8 under 4 milestones; design in the
Roadmap section below), "Continuous voice input" (AVA-9 VAD
end-of-speech, AVA-10 server-side STT, AVA-11 AEC; parked). Ongoing
THREADS are labeled backlog issues (labels frontend/backend/nim/
judgment): AVA-12 judgment sitting — HIGH, the session-3 verification
(merges old items 3 / 3b-a / 3c-a); AVA-13 AfroMale sit/stand toggle;
AVA-14 gesture pacing + per-character default view; AVA-15 gaze tuning
pass; AVA-16 ToonGirl decision; AVA-17/18 parked contingencies (proto
recompile / phoneme fallback retune). Ground rules + serving gotchas
are pinned as the team doc "Avatar project — ground rules & runbook
pointers". Session workflow: pull AVA Todo/in-progress at session
start; close work as Linear status changes + comments. THIS file keeps
the technical narrative (Current state + Roadmap below); Linear owns
what's-open-and-prioritized.

Preserved load-bearing facts from the old numbered list (full text now
in the linked Linear issues):
- The NIM has served JAMES_v2.3 all along, not claire: image 1.3's
  parsers read the FLAT a2f.inference_model_id, which the 2.0-schema
  quick-start configs never set, so the mounted config deep-merges over
  the image default (james_v2.3 + james_topo2 blendshapes). PROOF:
  service log "Will use A2F stylization ids: inference_model_id=
  james_v2.3"; init generated /tmp/a2x/james_v2.3.trt.
  A2F_3D_MODEL_NAME=claire never took effect. All "claire defaults"
  baselines in the dump history are actually james-with-claire-YAML-
  params — the param A/B deltas remain VALID (fixed model, params
  varied). Model switching on 1.3 = flat schema (AVA-2); the only
  bundled diffusion net is james-diffusion_v0.1 (AVA-3); multi_v3.2
  needs a NIM 2.x upgrade.
- The old "STILL MISSING vs a real agent" list (streaming STT, AEC,
  end-of-speech detection) is the Continuous-voice-input project;
  push-to-talk hold-to-capture shipped 2026-12-26 (see Current state).
- Wheel 1.2.0 vs image 1.3 proto status: no drift on ProcessAudioStream
  (AVA-17). Phoneme source stays alive as the control group (AVA-18).

## Roadmap: Level 2 — true end-to-end streaming (design recorded 2026-12-23)

Level 1 (shipped, see Current state) streams the FACE side only: audio is
still one WAV per sentence, and TTS still synthesizes the whole sentence
before anything is sent. Level 2 interleaves everything as it is produced.
Motivation: TTFA drops from full-sentence TTS (~1 s for the standard
sentence; measured 0.67 s via ws_stream_probe) to first-chunk latency
(~0.2-0.3 s), the NIM processes while Kokoro is still speaking (pipeline
latency hides entirely), and mid-sentence cancel becomes meaningful.

Design pieces — the building blocks all exist, none are wired together:

1. TTS chunking: kokoro_tts.py already iterates KPipeline, which yields
   audio chunk-by-chunk WITH per-word timestamps (misaki join_timestamps);
   the code currently flattens the chunks into one WAV (kokoro_tts.py:46-67).
   Need: a chunked synthesize API — generator of (pcm_chunk, word_spans,
   final_flag) — plus partial SentenceAudio bookkeeping. Mind the word
   timestamp offset arithmetic (misaki timestamps are chunk-relative; the
   flattening code already shows the offset accumulation).
2. Wire protocol: either reuse `sentence` messages as chunks (add a `final`
   flag; duration_ms becomes per-chunk) or add an `audio_chunk` type. The
   player chains slots seamlessly already (enqueueOne schedules each buffer
   after the previous ends), so chunked audio needs NO client redesign.
   Keep face frames utterance-absolute (offset_ms) exactly as now.
3. NIM feeding: pace the AudioWithEmotion chunks as TTS produces them
   (~real time) instead of dumping the whole PCM at full gRPC speed.
   RISK to validate: the NIM has only been exercised at full-speed feeding;
   confirm output rows still track input time under real-time pacing, and
   that the ~8x processing headroom keeps the frame wavefront ahead of the
   playhead (it should — the margin is large). If the NIM needs a fuller
   window to emit rows, a small TTS-side lead (buffer the first ~2 chunks
   before starting playback) restores slack.
4. Cancel: barge-in -> stop TTS iteration between chunks, cancel the gRPC
   stream (drop the response iterator; the RPC cancels server-side), reset
   player + faceBuffer (the client already resets both on `begin`).
5. Dump tooling: dump_utterance --reuse replays a dump's sentence audio;
   chunked sessions should still record a JOINED WAV per sentence (current
   dump shape) so face_report.py and the A/B ground rules keep working
   unchanged.

Non-goals: emotion payloads (AudioWithEmotion carries emotions; we send
none), streaming for the phoneme/rule sources (they stay batch; only the
NIM path benefits), and browser-side rendering changes (hold-last-pose
already handles sparse frame arrival).

## Ground rules
- Same test sentence for every A/B comparison; keep the first recording as baseline.
- Never commit NGC keys or paste them into logs.
- FACE_SOURCE=a2f with fallback disabled must fail LOUDLY; preserve that behavior.
- Repo: /home/mattma/repos/avatar. Companion docs: scripts/SWITCHOVER.md (runbook),
  backend/proto/NOTES.md (schema details + session history).

## Your first moves
1. Read VISION.md (the product vision & roadmap) + SPEC.md (the technical
   contract: architecture, the Avatar Client Protocol, the swappable
   seams), then this file, scripts/SWITCHOVER.md (runbook),
   backend/proto/NOTES.md. Ticket work flows through AGENTS.md (the
   Linear control-plane workflow: select → context → branch → implement →
   verify → PR → review → close).
   Project tracking lives in LINEAR (AVA team) — pull Todo/in-progress
   issues at session start (the "linear" MCP server is connected to
   OpenCode; ground rules + serving gotchas: the pinned team doc).
2. Verify the stack: `docker compose ps` + `curl localhost:8000/health` ->
   face_source should be audio2face-3d-nim (repo .env pins it); if the NIM
   containers are down: `cd ~/a2f-samples/quick-start && NGC_API_KEY exported
   && A2F_3D_MODEL_NAME=claire docker compose up -d` (init needs the chmod
   777 on a2f-3d-init-data, already applied). GOTCHA (session 3): compose up
   WITHOUT A2F_3D_MODEL_NAME recreates the NIM containers with an EMPTY
   model name and init dies hunting `_stylization_config.yaml` — always pass
   A2F_3D_MODEL_NAME (claire = the serving state every dump baseline was
   recorded against; it actually serves james_v2.3, see open item 0).
3. Judge quality in the browser (http://localhost:8080, HUD on) with the
   standard sentence; dumps land in ./dumps automatically - use
   scripts/face_report.py on any pair for numbers. For the body layer: pick
   Matt, watch idle -> thinking (Distracted) -> speaking crossfades, wait
   15-35 s for a gesture, zoom out (feet land on the ground disc now).
   AfroMale (AVA-29): the base loop is DwarfIdle and the bored gestures
   (ArmStretch, NailIdle — 50/50) fire as additive layers over it after
   15 s of true idle — watch for pops at gesture start/end (there should
   be none; the judgment sitting is AVA-29's). Speaking or holding the mic
   resets the idle clock. During multi-sentence replies watch the HEAD:
   emphasis nods + slow drift while it talks (AVA-31), affirmation nods
   while you hold the mic; the toggle + "Motion amount" live in the Gaze
   panel (per-character, persisted).
4. Immediate queue: tracked in Linear — AVA-12 judgment sitting first
   (Matt vs arkit52, body + gaze in play), then the NIM auditions
   project (AVA-2/3 — restarts the NIM), then Level 2 streaming
   (AVA-4..8, design in Roadmap below). ToonGirl character drop:
   SCANNED (session 3) — 470-joint rig, ZERO morph targets, cannot
   lip-sync on this pipeline; tracked as AVA-16 (ARKit-52 shape keys
   or accept a static face; the 348 MB raw drop + 87 MB GLB stay out
   of git; the .blend source is in the drop).
