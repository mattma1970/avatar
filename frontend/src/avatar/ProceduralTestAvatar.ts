import * as THREE from "three";
import { BlinkScheduler } from "./blink";
import { shapeIndex } from "./arkitShapes";
import type { AvatarRenderer, AvatarState, FaceFrame } from "./types";

/**
 * Zero-asset placeholder avatar built from primitives, so the pipeline is
 * testable before any character GLB exists. Deliberately simple — it validates
 * the morph pipeline, not the uncanny valley. Replace with ARKitGLBAvatar + a
 * real GLB for quality tests.
 *
 * jawOpen drives a mouth cavity + jaw drop; smile/pucker/press move mouth
 * corners; blinks scale the eyes; brows track browInnerUp.
 */
export class ProceduralTestAvatar implements AvatarRenderer {
  readonly object3D = new THREE.Group();

  private head!: THREE.Mesh;
  private jaw!: THREE.Mesh;
  private mouth!: THREE.Mesh;
  private eyeL!: THREE.Mesh;
  private eyeR!: THREE.Mesh;
  private browL!: THREE.Mesh;
  private browR!: THREE.Mesh;
  private cornerL!: THREE.Mesh;
  private cornerR!: THREE.Mesh;

  private current = new Array(52).fill(0);
  private target = new Array(52).fill(0);
  private state: AvatarState = "idle";
  private blink = new BlinkScheduler();

  constructor() {
    this.build();
  }

  private build(): void {
    const skin = new THREE.MeshStandardMaterial({ color: 0xd9a67e, roughness: 0.7, metalness: 0.0 });
    const dark = new THREE.MeshStandardMaterial({ color: 0x6b2f2f, roughness: 0.9 });
    const white = new THREE.MeshStandardMaterial({ color: 0xf5f5f5, roughness: 0.4 });
    const black = new THREE.MeshStandardMaterial({ color: 0x222222, roughness: 0.3 });

    // Head + jaw (jaw is a separate mesh so jawOpen can drop it).
    this.head = new THREE.Mesh(new THREE.SphereGeometry(0.11, 32, 24), skin);
    this.head.position.y = 1.5;
    this.jaw = new THREE.Mesh(new THREE.SphereGeometry(0.085, 24, 16, 0, Math.PI * 2, Math.PI * 0.5, Math.PI * 0.5), skin);
    this.jaw.position.set(0, 1.46, 0.01);
    this.mouth = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.012, 0.02), dark);
    this.mouth.position.set(0, 1.455, 0.095);

    // Eyes + pupils.
    const mkEye = (x: number) => {
      const eye = new THREE.Mesh(new THREE.SphereGeometry(0.018, 16, 16), white);
      eye.position.set(x, 1.53, 0.088);
      const pupil = new THREE.Mesh(new THREE.SphereGeometry(0.008, 12, 12), black);
      pupil.position.set(0, 0, 0.012);
      eye.add(pupil);
      return eye;
    };
    this.eyeL = mkEye(-0.038);
    this.eyeR = mkEye(0.038);

    // Brows.
    const browGeo = new THREE.BoxGeometry(0.032, 0.005, 0.008);
    this.browL = new THREE.Mesh(browGeo, black);
    this.browL.position.set(-0.038, 1.565, 0.095);
    this.browR = new THREE.Mesh(browGeo, black);
    this.browR.position.set(0.038, 1.565, 0.095);

    // Mouth corners (for smile/pucker).
    const cornerGeo = new THREE.SphereGeometry(0.006, 10, 10);
    this.cornerL = new THREE.Mesh(cornerGeo, dark);
    this.cornerL.position.set(-0.026, 1.455, 0.096);
    this.cornerR = new THREE.Mesh(cornerGeo, dark);
    this.cornerR.position.set(0.026, 1.455, 0.096);

    this.object3D.add(this.head, this.jaw, this.mouth, this.eyeL, this.eyeR, this.browL, this.browR, this.cornerL, this.cornerR);
  }

  async load(): Promise<void> {
    /* nothing to load — built in constructor */
  }

  applyFrame(frame: FaceFrame | null): void {
    this.target = frame ? frame.weights.slice(0, 52).concat(new Array(Math.max(0, 52 - frame.weights.length)).fill(0)) : new Array(52).fill(0);
  }

  setScale(scale: number): void {
    // Keep the head (built at y≈1.5) anchored while scaling around it.
    this.object3D.scale.setScalar(scale);
    this.object3D.position.y = 1.5 * (1 - scale);
  }

  setState(state: AvatarState): void {
    this.state = state;
  }

  update(dt: number, elapsed: number): void {
    const k = 1 - Math.exp(-dt * 12);
    for (let i = 0; i < this.current.length; i++) {
      this.current[i] += (this.target[i] - this.current[i]) * k;
    }
    const g = (name: string) => this.current[shapeIndex(name)];

    const jawOpen = g("jawOpen");
    const smile = (g("mouthSmileLeft") + g("mouthSmileRight")) / 2;
    const pucker = (g("mouthPucker") + g("mouthFunnel")) / 2;
    const press = (g("mouthPressLeft") + g("mouthPressRight")) / 2;

    // Jaw + mouth cavity.
    this.jaw.position.y = 1.46 - jawOpen * 0.02;
    this.mouth.scale.y = 0.4 + jawOpen * 3.2;
    this.mouth.position.y = 1.455 - jawOpen * 0.012;

    // Mouth corners: smile lifts/spreads, pucker narrows/forwards, press pulls in.
    const spread = 1 + smile * 0.2 - pucker * 0.35 - press * 0.1;
    this.cornerL.position.x = -0.026 * spread;
    this.cornerR.position.x = 0.026 * spread;
    this.cornerL.position.y = this.cornerR.position.y = 1.455 + smile * 0.008;
    this.cornerL.position.z = this.cornerR.position.z = 0.096 + pucker * 0.006;
    this.mouth.scale.x = spread;

    // Eyes: blink scales Y toward closed.
    const blinkW = Math.max(this.blink.update(dt), Math.max(g("eyeBlinkLeft"), g("eyeBlinkRight")));
    this.eyeL.scale.y = this.eyeR.scale.y = Math.max(0.05, 1 - blinkW);

    // Brows track browInnerUp / browOuterUp.
    const browUp = g("browInnerUp") * 0.006 + (g("browOuterUpLeft") + g("browOuterUpRight")) / 2 * 0.004;
    this.browL.position.y = this.browR.position.y = 1.565 + browUp;

    // Idle head sway by state.
    const amp = this.state === "speaking" ? 0.03 : this.state === "listening" ? 0.018 : 0.01;
    this.object3D.rotation.y = Math.sin(elapsed * 0.4) * amp;
    this.object3D.rotation.x = Math.sin(elapsed * 0.63 + 1.3) * amp * 0.5;
  }

  dispose(): void {
    this.object3D.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.geometry) mesh.geometry.dispose();
      const mat = mesh.material as THREE.Material | undefined;
      if (mat) mat.dispose();
    });
  }
}
