import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { ARKIT_SHAPES, shapeIndex } from "./arkitShapes";
import { BlinkScheduler } from "./blink";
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

  private morphMesh: THREE.Mesh | THREE.SkinnedMesh | null = null;
  private pivot: THREE.Group | null = null; // sits at the head centre; idle rotation happens here
  private shapeToIndex = new Map<string, number>(); // ARKit shape -> morphTargetInfluences idx
  private current: number[];
  private target: number[];
  private state: AvatarState = "idle";
  private blink = new BlinkScheduler();

  constructor(private url: string) {
    this.current = new Array(ARKIT_SHAPES.length).fill(0);
    this.target = new Array(ARKIT_SHAPES.length).fill(0);
  }

  async load(): Promise<void> {
    const loader = new GLTFLoader();
    const gltf = await loader.loadAsync(this.url);

    // Find the mesh that carries ARKit morph targets.
    gltf.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh && mesh.morphTargetDictionary && Object.keys(mesh.morphTargetDictionary).length > 0) {
        if (!this.morphMesh) this.morphMesh = mesh as THREE.Mesh | THREE.SkinnedMesh;
      }
    });

    if (!this.morphMesh) {
      console.warn("[ARKitGLBAvatar] No morph targets found in", this.url,
        "— is this an ARKit-rigged GLB?");
      return;
    }

    // Map canonical ARKit names onto the model's morph indices.
    // Models name morphs inconsistently, so match case-insensitively and
    // tolerate common prefixes/suffixes (e.g. "ARKit/jawOpen", "jawOpen ").
    const dict = (this.morphMesh as THREE.Mesh).morphTargetDictionary ?? {};
    const norm = (s: string) => s.toLowerCase().replace(/[^a-z]/g, "");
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

    let matched = 0;
    ARKIT_SHAPES.forEach((shape) => {
      const n = norm(shape);
      const idx = byNorm.get(n) ?? findBySuffix(n);
      if (idx !== undefined) {
        this.shapeToIndex.set(shape, idx);
        matched++;
      }
    });
    console.info(`[ARKitGLBAvatar] matched ${matched}/${ARKIT_SHAPES.length} ARKit shapes`);

    // Auto-frame: scale the asset to fill the camera's frame and place the
    // estimated eye line at the camera's focus point (scene.ts lookAt is
    // (0, 1.47, 0)). Head-only assets put the eyes ~60% up their bounding
    // box. Idle rotation pivots around the head (this.pivot), never the world
    // origin — otherwise the sway would orbit an off-centre model out of view.
    const TARGET_HEIGHT = 0.72; // head+hair sized to sit clear of the chat overlay
    const EYE_FRACTION = 0.6;
    const box = new THREE.Box3().setFromObject(gltf.scene);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const s = TARGET_HEIGHT / Math.max(size.y, 1e-6);
    const eyeY = box.min.y + size.y * EYE_FRACTION;

    const holder = new THREE.Group();
    holder.add(gltf.scene);
    holder.scale.setScalar(s);
    holder.position.set(-s * center.x, -s * eyeY, -s * center.z);

    this.pivot = new THREE.Group();
    this.pivot.position.set(0, 1.47, 0);
    this.pivot.add(holder);
    this.object3D.add(this.pivot);
  }

  applyFrame(frame: FaceFrame | null): void {
    this.target = frame ? alignWeights(frame.weights) : new Array(ARKIT_SHAPES.length).fill(0);
  }

  setState(state: AvatarState): void {
    this.state = state;
  }

  setScale(scale: number): void {
    // Scale the pivot, whose origin IS the eye anchor — the head shrinks
    // toward the eyes and stays centred in the camera frame.
    if (this.pivot) this.pivot.scale.setScalar(scale);
  }

  update(dt: number, elapsed: number): void {
    if (!this.morphMesh) return;

    // Exponential smoothing toward target (frame-rate independent).
    const k = 1 - Math.exp(-dt * 12);
    for (let i = 0; i < this.current.length; i++) {
      this.current[i] += (this.target[i] - this.current[i]) * k;
    }

    // Procedural blink overrides/adds to eyelid weights.
    const blinkW = this.blink.update(dt);
    const blinkL = shapeIndex("eyeBlinkLeft");
    const blinkR = shapeIndex("eyeBlinkRight");

    const influences = (this.morphMesh as THREE.Mesh).morphTargetInfluences;
    if (influences) {
      for (const [shape, idx] of this.shapeToIndex) {
        let w = this.current[shapeIndex(shape)];
        if (shape === "eyeBlinkLeft" || shape === "eyeBlinkRight") {
          w = Math.max(w, blinkW * 0.95);
        }
        influences[idx] = w;
      }
    }
    void blinkL; void blinkR; // (kept for clarity; handled inline above)

    // Idle head motion — amplitude varies by state. A perfectly still realistic
    // head reads as unsettling, so this is mandatory, not decoration.
    // Rotates the pivot (head centre), not the world origin.
    const rot = this.pivot ?? this.object3D;
    const amp = this.state === "speaking" ? 0.03 : this.state === "listening" ? 0.018 : 0.01;
    rot.rotation.y = Math.sin(elapsed * 0.4) * amp;
    rot.rotation.x = Math.sin(elapsed * 0.63 + 1.3) * amp * 0.5;
    rot.rotation.z = this.state === "listening" ? Math.sin(elapsed * 0.3) * 0.02 : 0;
  }

  dispose(): void {
    this.object3D.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.geometry) mesh.geometry.dispose();
      const mat = mesh.material as THREE.Material | THREE.Material[] | undefined;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else if (mat) mat.dispose();
    });
  }
}
