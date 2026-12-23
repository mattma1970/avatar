import * as THREE from "three";

/**
 * Three.js scene setup with deliberately good lighting.
 *
 * NOTE: for the uncanny-valley evaluation, lighting matters as much as the
 * animation. A realistically-rigged mesh under flat default lighting looks
 * worse than a stylized one and will lead you to wrongly blame Audio2Face.
 * This scene uses ACES tone mapping + a 3-point-ish PBR setup.
 */
export interface SceneHandle {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  start: (update: (dt: number, elapsed: number) => void) => void;
  stop: () => void;
  dispose: () => void;
}

export function createScene(canvas: HTMLCanvasElement): SceneHandle {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x14161a);

  // Camera framed on a standing head (~1.5m).
  const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 50);
  camera.position.set(0, 1.5, 1.05);
  camera.lookAt(0, 1.47, 0);

  // Lighting: hemispheric ambient + key + cool fill.
  const hemi = new THREE.HemisphereLight(0xbfd4ff, 0x3a2f2a, 0.8);
  const key = new THREE.DirectionalLight(0xffffff, 2.2);
  key.position.set(1.5, 2.5, 2.0);
  const fill = new THREE.DirectionalLight(0x88aaff, 0.5);
  fill.position.set(-2.0, 1.0, 1.5);
  scene.add(hemi, key, fill);

  // Subtle ground reference so the avatar isn't floating in a void.
  const ground = new THREE.Mesh(
    new THREE.CircleGeometry(1.2, 48),
    new THREE.MeshStandardMaterial({ color: 0x1c1f26, roughness: 1 })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = 0;
  scene.add(ground);

  const resize = () => {
    const w = canvas.clientWidth || window.innerWidth;
    const h = canvas.clientHeight || window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  resize();
  window.addEventListener("resize", resize);

  const clock = new THREE.Clock();
  let raf = 0;
  let running = false;

  const start = (update: (dt: number, elapsed: number) => void) => {
    if (running) return;
    running = true;
    clock.start();
    const loop = () => {
      if (!running) return;
      const dt = Math.min(clock.getDelta(), 0.1); // clamp after tab-switch
      update(dt, clock.elapsedTime);
      renderer.render(scene, camera);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
  };

  const stop = () => {
    running = false;
    cancelAnimationFrame(raf);
  };

  const dispose = () => {
    stop();
    window.removeEventListener("resize", resize);
    renderer.dispose();
  };

  return { scene, camera, renderer, start, stop, dispose };
}
