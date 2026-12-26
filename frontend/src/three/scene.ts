import * as THREE from "three";

/**
 * Three.js scene setup with deliberately good lighting.
 *
 * NOTE: for the uncanny-valley evaluation, lighting matters as much as the
 * animation. A realistically-rigged mesh under flat default lighting looks
 * worse than a stylized one and will lead you to wrongly blame Audio2Face.
 * This scene uses ACES tone mapping + a 3-point-ish PBR setup.
 *
 * View controls (drag framing, for full-body animation prep): drag the
 * viewport to slide the framing around — the CAMERA translates (with its
 * target), so the character and the ground disc move together and feet stay
 * planted. Scroll dollies in/out along the fixed view axis; double-click or
 * the Recenter button snaps back to the default head framing. The default
 * view is exactly the historical fixed camera, which is what the avatar
 * auto-framing code is written against (eye anchor at HOME_TARGET).
 */
export interface ViewControls {
  /** Camera translation (metres) along its home right/up axes. */
  pan: { x: number; y: number };
  /** Camera-distance multiplier from the home framing. */
  zoom: number;
}
export const DEFAULT_VIEW: ViewControls = { pan: { x: 0, y: 0 }, zoom: 1 };

export interface SceneHandle {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  start: (update: (dt: number, elapsed: number) => void) => void;
  stop: () => void;
  dispose: () => void;
  setView: (v: ViewControls) => void;
  getView: () => ViewControls;
  resetView: () => void;
  /** Fires on drag end / wheel / reset (NOT on setView — restoring is silent). */
  onViewChange: (cb: (v: ViewControls) => void) => () => void;
  /** Move the ground disc under a full-body character's feet (world y +
   *  radius scale), or pass null to restore the default position. */
  setGround: (g: { y: number; scale: number } | null) => void;
}

const PAN_LIMIT = 6; // metres of camera travel — enough to pan a full body into view
const ZOOM_MIN = 0.35;
const ZOOM_MAX = 12; // home distance ~1.05 m → ~12.6 m: the whole body fits
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function createScene(canvas: HTMLCanvasElement): SceneHandle {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x14161a);

  // Camera home pose: framed on a standing head (~1.5m). HOME_TARGET is the
  // focus point the avatar auto-framing places the eye line on.
  const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 50);
  const HOME_POS = new THREE.Vector3(0, 1.5, 1.05);
  const HOME_TARGET = new THREE.Vector3(0, 1.47, 0);
  const HOME_OFFSET = HOME_POS.clone().sub(HOME_TARGET);

  // Orientation basis of the home pose, derived once (the camera never
  // rotates — pan translates it, zoom dollies it — so this stays constant).
  const probe = new THREE.PerspectiveCamera();
  probe.position.copy(HOME_POS);
  probe.lookAt(HOME_TARGET);
  const camRight = new THREE.Vector3(1, 0, 0).applyQuaternion(probe.quaternion);
  const camUp = new THREE.Vector3(0, 1, 0).applyQuaternion(probe.quaternion);

  const view: ViewControls = { pan: { x: DEFAULT_VIEW.pan.x, y: DEFAULT_VIEW.pan.y }, zoom: DEFAULT_VIEW.zoom };
  const _panW = new THREE.Vector3();
  const _target = new THREE.Vector3();
  const applyView = () => {
    _panW.copy(camRight).multiplyScalar(view.pan.x).addScaledVector(camUp, view.pan.y);
    camera.position.copy(HOME_TARGET).add(_panW).addScaledVector(HOME_OFFSET, view.zoom);
    _target.copy(HOME_TARGET).add(_panW);
    camera.lookAt(_target);
  };
  applyView(); // default view == the historical fixed camera, exactly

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

  // ---- drag / wheel / double-click view controls -----------------------------
  const viewListeners = new Set<(v: ViewControls) => void>();
  const notify = () => { for (const cb of viewListeners) cb(getView()); };

  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  let dragMoved = 0; // px accumulated in this drag (dblclick disambiguation)
  let suppressDbl = false; // this pointer sequence was a drag, not a click

  const endDrag = (releaseId: number | null) => {
    dragging = false;
    canvas.classList.remove("dragging");
    if (releaseId !== null) {
      try { canvas.releasePointerCapture(releaseId); } catch { /* already released */ }
    }
    if (dragMoved > 4) { suppressDbl = true; notify(); } // persist on drag end
  };

  const onPointerDown = (e: PointerEvent) => {
    if (e.pointerType === "mouse" && e.button !== 0) return; // left-drag only
    dragging = true;
    dragMoved = 0;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId); // keep the drag across UI overlays
    canvas.classList.add("dragging");
    e.preventDefault(); // no text selection while dragging
  };

  const onPointerMove = (e: PointerEvent) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (dx === 0 && dy === 0) return;
    dragMoved += Math.abs(dx) + Math.abs(dy);
    // World units per screen pixel at the target's depth, so the grabbed
    // point follows the cursor 1:1. Horizontal wpp equals vertical wpp
    // (aspect cancels) as long as the target stays near the view centre.
    const dist = HOME_OFFSET.length() * view.zoom;
    const wpp = (2 * dist * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)))
      / (canvas.clientHeight || 1);
    // Cursor right/down drags the scene content right/down: the camera
    // translates the OPPOSITE way (pan applies to camera AND target).
    view.pan.x = clamp(view.pan.x - dx * wpp, -PAN_LIMIT, PAN_LIMIT);
    view.pan.y = clamp(view.pan.y + dy * wpp, -PAN_LIMIT, PAN_LIMIT);
    applyView();
  };

  const onPointerUp = (e: PointerEvent) => { if (dragging) endDrag(e.pointerId); };
  const onPointerCancel = () => { if (dragging) endDrag(null); };

  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    // exp() smoothing: notches (deltaY ±100) and trackpad pixel deltas both feel right.
    view.zoom = clamp(view.zoom * Math.exp(e.deltaY * 0.0012), ZOOM_MIN, ZOOM_MAX);
    applyView();
    notify();
  };

  const onDblClick = () => {
    if (suppressDbl) { suppressDbl = false; return; } // this was a drag release
    resetView();
  };

  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", onPointerCancel);
  canvas.addEventListener("wheel", onWheel, { passive: false });
  canvas.addEventListener("dblclick", onDblClick);

  const setView = (v: ViewControls) => {
    view.pan.x = clamp(v.pan?.x ?? 0, -PAN_LIMIT, PAN_LIMIT);
    view.pan.y = clamp(v.pan?.y ?? 0, -PAN_LIMIT, PAN_LIMIT);
    view.zoom = clamp(v.zoom ?? 1, ZOOM_MIN, ZOOM_MAX);
    applyView();
  };
  const getView = (): ViewControls => ({ pan: { x: view.pan.x, y: view.pan.y }, zoom: view.zoom });
  const resetView = () => {
    view.pan.x = 0;
    view.pan.y = 0;
    view.zoom = 1;
    applyView();
    notify();
  };
  const onViewChange = (cb: (v: ViewControls) => void) => {
    viewListeners.add(cb);
    return () => { viewListeners.delete(cb); };
  };

  // Full-body characters are framed on the head, so their feet land well
  // below the disc's default height; the avatar reports where its feet are
  // (ARKitGLBAvatar.groundY) and the app parks the disc under them.
  const setGround = (g: { y: number; scale: number } | null) => {
    ground.position.y = g ? g.y : 0;
    ground.scale.setScalar(g ? Math.max(g.scale, 0.2) : 1);
  };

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
    canvas.removeEventListener("pointerdown", onPointerDown);
    canvas.removeEventListener("pointermove", onPointerMove);
    canvas.removeEventListener("pointerup", onPointerUp);
    canvas.removeEventListener("pointercancel", onPointerCancel);
    canvas.removeEventListener("wheel", onWheel);
    canvas.removeEventListener("dblclick", onDblClick);
    viewListeners.clear();
    renderer.dispose();
  };

  return { scene, camera, renderer, start, stop, dispose, setView, getView, resetView, onViewChange, setGround };
}
