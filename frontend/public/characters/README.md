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
