import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/examples/jsm/loaders/DRACOLoader.js";
import { ARKIT_SHAPES, shapeIndex } from "./arkitShapes";
import { BlinkScheduler } from "./blink";
import { createBodyAnimator, type BodyAnimator } from "./bodyAnimation";
import { DEFAULT_GAZE, GazeController, type GazeConfig, type GazeMode } from "./gaze";
import { alignWeights, type AvatarRenderer, type AvatarState, type FaceFrame } from "./types";

/**
 * Photoreal avatar: a GLB with ARKit morph targets, driven by Three.js
 * morphTargetInfluences. This is the primary renderer for the Audio2Face path.
 *
 * Character-specific knowledge lives HERE and nowhere else: morph name ->
 * index mapping, weight smoothing, procedural blinks, idle head motion.
 */
export class ARKitGLBAvatar implements AvatarRenderer {
  readonly object3D = new THREE.Group();

  /** Every mesh that carries ARKit morphs, each with its own shape->index map.
   * Single-mesh assets (arkit52.glb) yield one entry; Ready Player Me-style
   * assets spread the shapes across head/teeth/eye/beard meshes, and each
   * mesh only deforms for its own shapes — so ALL of them must be driven. */
  private targets: Array<{ mesh: THREE.Mesh | THREE.SkinnedMesh; map: Map<string, number> }> = [];
  private pivot: THREE.Group | null = null; // sits at the head centre; idle rotation happens here
  private current: number[];
  private target: number[];
  private state: AvatarState = "idle";
  private blink = new BlinkScheduler();
  /** Whole-body clip layer (state crossfades + gestures), when the character
   *  ships a sibling Animations GLB. Owns bone motion; morphs are unaffected. */
  private body: BodyAnimator | null = null;
  /** Gaze layer: eye contact with the camera + manual resting offsets. */
  private gaze: GazeController | null = null;
  private gazeCfg: GazeConfig = { ...DEFAULT_GAZE };
  private camera: THREE.Camera | null = null;
  // Framing facts for the ground-disc placement of full-body characters:
  // model-space eye line, framing scale, and whole-scene lowest point (null
  // for head-only assets whose body doesn't extend below the head region).
  private eyeY = 0;
  private frameScale = 1;
  private bodyMinY: number | null = null;

  constructor(private url: string) {
    this.current = new Array(ARKIT_SHAPES.length).fill(0);
    this.target = new Array(ARKIT_SHAPES.length).fill(0);
  }

  async load(): Promise<void> {
    // Draco decoder for compressed GLBs (RPM exports commonly declare it);
    // served locally from /draco/ — no CDN dependency.
    const draco = new DRACOLoader();
    draco.setDecoderPath("/draco/");
    const loader = new GLTFLoader();
    loader.setDRACOLoader(draco);
    const gltf = await loader.loadAsync(this.url);
    draco.dispose(); // decoder workers (if any spun up) are done

    // Collect EVERY mesh that carries morph targets. Assets like Ready
    // Player Me put the ARKit shapes on several meshes (head, teeth, eyes,
    // beard) and each mesh only deforms for its own shapes — driving just
    // the first one would leave the mouth frozen.
    const morphMeshes: Array<THREE.Mesh | THREE.SkinnedMesh> = [];
    gltf.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh && mesh.morphTargetDictionary && Object.keys(mesh.morphTargetDictionary).length > 0) {
        morphMeshes.push(mesh as THREE.Mesh | THREE.SkinnedMesh);
      }
    });

    if (morphMeshes.length === 0) {
      console.warn("[ARKitGLBAvatar] No morph targets found in", this.url,
        "— is this an ARKit-rigged GLB?");
      return;
    }

    // Map canonical ARKit names onto each mesh's morph indices.
    // Models name morphs inconsistently, so match case-insensitively and
    // tolerate common prefixes/suffixes (e.g. "ARKit/jawOpen", "jawOpen ").
    const norm = (s: string) => s.toLowerCase().replace(/[^a-z]/g, "");
    const buildMap = (dict: { [name: string]: number }): Map<string, number> => {
      const byNorm = new Map<string, number>();
      for (const [name, idx] of Object.entries(dict)) byNorm.set(norm(name), idx);
      // Exact normalized match first; if absent, accept a unique morph whose
      // normalized name ENDS WITH the shape name (tolerates prefixes like
      // "blendShape1.", "ARKit/", "Shape_" etc. that normalization keeps).
      const suffixes = [...byNorm.keys()];
      const findBySuffix = (n: string): number | undefined => {
        const hits = suffixes.filter((k) => k.endsWith(n) && k !== n);
        // Prefer the shortest candidate; only accept if unambiguous at that length.
        hits.sort((a, b) => a.length - b.length);
        if (hits.length === 0) return undefined;
        if (hits.length > 1 && hits[0].length !== hits[1].length) return undefined;
        return byNorm.get(hits[0]);
      };
      const map = new Map<string, number>();
      ARKIT_SHAPES.forEach((shape) => {
        const n = norm(shape);
        const idx = byNorm.get(n) ?? findBySuffix(n);
        if (idx !== undefined) map.set(shape, idx);
      });
      return map;
    };

    const union = new Set<string>();
    for (const mesh of morphMeshes) {
      const map = buildMap(mesh.morphTargetDictionary ?? {});
      if (map.size === 0) continue; // has morphs, but none of them are ARKit
      this.targets.push({ mesh, map });
      for (const shape of map.keys()) union.add(shape);
    }
    const perMesh = this.targets.map((t) => `${t.mesh.name || "(unnamed)"} ${t.map.size}`).join(", ");
    console.info(`[ARKitGLBAvatar] matched ${union.size}/${ARKIT_SHAPES.length} ARKit shapes ` +
      `across ${this.targets.length} mesh(es): ${perMesh}`);

    // Auto-frame: scale the asset to fill the camera's frame and place the
    // estimated eye line at the camera's focus point (scene.ts lookAt is
    // (0, 1.47, 0)). The framed volume is the ANIMATED REGION — the union of
    // the morph meshes. For head-only assets that's the whole asset (previous
    // behaviour, unchanged); for full-body characters (Ready Player Me) it is
    // the head, so the head fills the frame with the body hanging below
    // instead of the whole body shrinking to head-size. Eyes sit ~60% up
    // that box. Idle rotation pivots around the head (this.pivot), never the
    // world origin — otherwise the sway would orbit an off-centre model out
    // of view.
    const TARGET_HEIGHT = 0.72; // head+hair sized to sit clear of the chat overlay
    const EYE_FRACTION = 0.6;
    gltf.scene.updateMatrixWorld(true);
    const box = new THREE.Box3();
    for (const t of this.targets) box.expandByObject(t.mesh);
    if (box.isEmpty()) box.setFromObject(gltf.scene); // defensive fallback
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const s = TARGET_HEIGHT / Math.max(size.y, 1e-6);
    const eyeY = box.min.y + size.y * EYE_FRACTION;
    this.eyeY = eyeY; // framing facts, model space (for groundY below)
    this.frameScale = s;

    // Whole-scene bounds, same MODEL space as the head box (gltf.scene has
    // no parent yet). If the body extends well below the head region this is
    // a full-body character: remember the lowest point for ground placement.
    const all = new THREE.Box3().setFromObject(gltf.scene);
    this.bodyMinY = all.min.y < box.min.y - 0.3 ? all.min.y : null;

    const holder = new THREE.Group();
    holder.add(gltf.scene);
    holder.scale.setScalar(s);
    holder.position.set(-s * center.x, -s * eyeY, -s * center.z);

    this.pivot = new THREE.Group();
    this.pivot.position.set(0, 1.47, 0);
    this.pivot.add(holder);
    this.object3D.add(this.pivot);

    // Whole-body animation (handoff 3b): sibling Animations GLB with skeletal
    // clips on the same bone names. Failures only log — the head must render.
    this.body = await createBodyAnimator(this.url, gltf.scene);

    // Gaze layer (constructed BEFORE the first mixer update: bind-pose axis
    // calibration). Rig support is probed: RPM eye bones win; head-only
    // assets fall back to the ARKit eyeLook morphs + the sway pivot.
    const shapes = new Set<string>();
    for (const t of this.targets) for (const s of t.map.keys()) shapes.add(s);
    this.gaze = new GazeController(gltf.scene, shapes);
    this.gaze.setConfig(this.gazeCfg);
    this.gaze.setEyeAnchor(this.pivot);
    if (this.camera) this.gaze.setCamera(this.camera);
  }

  get gazeMode(): GazeMode | null { return this.gaze?.mode ?? null; }

  setCamera(camera: THREE.Camera): void {
    this.camera = camera;
    this.gaze?.setCamera(camera);
  }

  setGazeConfig(cfg: GazeConfig): void {
    this.gazeCfg = { ...cfg };
    this.gaze?.setConfig(this.gazeCfg);
  }

  applyFrame(frame: FaceFrame | null): void {
    this.target = frame ? alignWeights(frame.weights) : new Array(ARKIT_SHAPES.length).fill(0);
  }

  setState(state: AvatarState): void {
    this.state = state;
    this.body?.setState(state);
  }

  /** Where the scene's ground disc belongs under this character (world
   *  units, current framing AND UI scale), or null to keep the default.
   *  Full-body characters are framed on the head, so their feet land well
   *  below the default disc; the disc follows them so zoomed-out views
   *  (view controls) read as standing, not sinking. */
  get groundY(): { y: number; scale: number } | null {
    if (this.bodyMinY === null || !this.pivot) return null;
    const ps = this.pivot.scale.y;
    return {
      y: 1.47 + ps * this.frameScale * (this.bodyMinY - this.eyeY),
      scale: ps * this.frameScale,
    };
  }

  setScale(scale: number): void {
    // Scale the pivot, whose origin IS the eye anchor — the head shrinks
    // toward the eyes and stays centred in the camera frame.
    if (this.pivot) this.pivot.scale.setScalar(scale);
  }

  update(dt: number, elapsed: number): void {
    if (this.targets.length === 0) return;

    // Exponential smoothing toward target (frame-rate independent).
    const k = 1 - Math.exp(-dt * 12);
    for (let i = 0; i < this.current.length; i++) {
      this.current[i] += (this.target[i] - this.current[i]) * k;
    }

    // Procedural blink overrides/adds to eyelid weights.
    const blinkW = this.blink.update(dt);

    // 1. Body clips write bone locals (absolute, per frame).
    this.body?.update(dt);
    if (this.teleHead) this.teleMixerFrame.copy(this.teleHead.quaternion);

    // 2. Gaze solves ON TOP of the fresh clip values (additive, world-space):
    //    eye contact with the camera + manual resting offsets. In morph
    //    fallback mode it instead computes eyeLook weights + pivot offsets.
    this.gaze?.update(dt, elapsed, this.state);

    // 3. Morph writes. Gaze weights blend like blinks (max): head-only rigs
    //    drive eye contact through the ARKit eyeLook shapes; on rigged
    //    characters morphWeight is always 0 (bones carry the gaze).
    for (const { mesh, map } of this.targets) {
      const influences = (mesh as THREE.Mesh).morphTargetInfluences;
      if (!influences) continue;
      for (const [shape, idx] of map) {
        let w = this.current[shapeIndex(shape)];
        if (shape === "eyeBlinkLeft" || shape === "eyeBlinkRight") {
          w = Math.max(w, blinkW * 0.95);
        }
        if (this.gaze) w = Math.max(w, this.gaze.morphWeight(shape));
        influences[idx] = w;
      }
    }

    // Idle head motion — amplitude varies by state. A perfectly still realistic
    // head reads as unsettling, so this is mandatory, not decoration.
    // Rotates the pivot (head centre), not the world origin.
    // When body clips are active they animate the Head bone themselves —
    // dial the procedural sway down to a whisper or the two would fight.
    const rot = this.pivot ?? this.object3D;
    const bodyFactor = this.body?.active ? 0.3 : 1;
    const amp = (this.state === "speaking" ? 0.03 : this.state === "listening" ? 0.018 : 0.01) * bodyFactor;
    rot.rotation.y = Math.sin(elapsed * 0.4) * amp;
    rot.rotation.x = Math.sin(elapsed * 0.63 + 1.3) * amp * 0.5;
    rot.rotation.z = this.state === "listening" ? Math.sin(elapsed * 0.3) * 0.02 * bodyFactor : 0;

    // Gaze pivot offsets (morph/pivot rigs without a head bone): yaw around
    // +Y turns +Z toward +X; pitch-up is a NEGATIVE X rotation.
    const piv = this.gaze?.pivotOffsets;
    if (piv) {
      rot.rotation.y += piv.yaw;
      rot.rotation.x -= piv.pitch;
    }

    // AVA-22 head telemetry: per-frame world-rotation delta of the Head
    // bone, ring-buffered; anomalous frames (> 0.5 deg, ~10x idle baseline)
    // log to the console with named phase, frame dt + recent context, so
    // browser-only gesture-return artifacts can be captured exactly. Phase
    // transitions also log by name so spikes self-identify their gesture.
    // Remove once the gesture-return quality is signed off.
    const phaseLabel = this.body?.phaseLabel ?? "no-body";
    if (phaseLabel !== this.teleLastPhase) {
      console.log(`[body] ${phaseLabel}`);
      this.teleLastPhase = phaseLabel;
    }
    if (this.teleHead) {
      const q = this.teleHead.getWorldQuaternion(this.teleQ);
      const deg = THREE.MathUtils.radToDeg(q.angleTo(this.telePrev));
      this.teleRing.push(deg);
      if (this.teleRing.length > 180) this.teleRing.shift();
      const localDeltas = this.teleChain.map(({ node, previous }) => {
        const localDeg = THREE.MathUtils.radToDeg(node.quaternion.angleTo(previous));
        previous.copy(node.quaternion);
        return `${node.name || "unnamed"}:${localDeg.toFixed(2)}°`;
      });
      if (deg > 0.5) {
        const tail = this.teleRing.slice(-12).map((d) => d.toFixed(2)).join(", ");
        const degPerSecond = dt > 0 ? deg / dt : 0;
        const mixerLocalDeg = this.teleMixerReady
          ? THREE.MathUtils.radToDeg(this.teleMixerPrev.angleTo(this.teleMixerFrame))
          : 0;
        const gazeWriteDeg = THREE.MathUtils.radToDeg(
          this.teleMixerFrame.angleTo(this.teleHead.quaternion));
        console.log(
          `[head-telemetry] ${deg.toFixed(2)}°/f ` +
          `(${degPerSecond.toFixed(1)}°/s; dt=${(dt * 1000).toFixed(1)}ms) ` +
          `@ ${elapsed.toFixed(2)}s (${phaseLabel}) ` +
          `mixer-head-local: ${mixerLocalDeg.toFixed(2)}°; ` +
          `gaze-write: ${gazeWriteDeg.toFixed(2)}°; ` +
          `chain-local: [${localDeltas.join(", ")}] ` +
          `actions: ${this.body?.diagnosticState ?? "no-body"} ` +
          `recent: [${tail}]`,
        );
      }
      this.telePrev.copy(q);
      this.teleMixerPrev.copy(this.teleMixerFrame);
      this.teleMixerReady = true;
    } else {
      this.teleHead = this.object3D.getObjectByName("Head") ?? null;
      if (this.teleHead) {
        this.telePrev.copy(this.teleHead.getWorldQuaternion(this.teleQ));
        this.teleMixerFrame.copy(this.teleHead.quaternion);
        this.teleMixerPrev.copy(this.teleMixerFrame);
        this.teleMixerReady = true;
        for (let node: THREE.Object3D | null = this.teleHead;
             node && node !== this.object3D;
             node = node.parent) {
          this.teleChain.push({ node, previous: node.quaternion.clone() });
        }
      }
    }
  }

  // Telemetry state (see the update-tail block above).
  private teleHead: THREE.Object3D | null = null;
  private teleChain: Array<{ node: THREE.Object3D; previous: THREE.Quaternion }> = [];
  private teleMixerFrame = new THREE.Quaternion();
  private teleMixerPrev = new THREE.Quaternion();
  private teleMixerReady = false;
  private telePrev = new THREE.Quaternion();
  private teleRing: number[] = [];
  private teleQ = new THREE.Quaternion();
  private teleLastPhase = "";

  /** HUD diagnostic: the named body-animation phase. */
  get bodyPhaseLabel(): string { return this.body?.phaseLabel ?? "no-body"; }

  dispose(): void {
    this.body?.dispose();
    this.object3D.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.geometry) mesh.geometry.dispose();
      const mat = mesh.material as THREE.Material | THREE.Material[] | undefined;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else if (mat) mat.dispose();
    });
  }
}
