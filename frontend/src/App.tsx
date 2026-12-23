import { useEffect, useRef, useState } from "react";
import { createScene, type SceneHandle } from "./three/scene";
import { createAvatar, DEFAULT_CHARACTER_GLB, type AvatarKind } from "./avatar/factory";
import type { AvatarRenderer, FaceFrame } from "./avatar/types";
import { sampleFrames, lerpWeights } from "./avatar/interpolation";
import { UtterancePlayer } from "./audio/player";
import { AvatarSocket, defaultWsUrl } from "./net/ws";
import { STATE_META, type AgentState } from "./state/status";
import { createFaceHud, type FaceHud } from "./debug/hud";
import "./styles.css";

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const sceneRef = useRef<SceneHandle | null>(null);
  const avatarRef = useRef<AvatarRenderer | null>(null);
  const playerRef = useRef<UtterancePlayer | null>(null);
  const socketRef = useRef<AvatarSocket | null>(null);
  const faceBuffer = useRef<FaceFrame[]>([]);
  const sendTimeRef = useRef<number>(0);
  const uttRef = useRef<string | null>(null); // current utterance; stale ones are dropped

  const [status, setStatus] = useState<AgentState>("idle");
  const [connected, setConnected] = useState(false);
  const [ttfaMs, setTtfaMs] = useState<number | null>(null);
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [characterKind, setCharacterKind] = useState<AvatarKind>("glb");
  const [glbUrl, setGlbUrl] = useState(DEFAULT_CHARACTER_GLB);
  const [avatarScale, setAvatarScale] = useState(1);
  const scaleRef = useRef(1);
  // Debug HUD (lip-sync quality judging): playhead + top weights.
  const [showHud, setShowHud] = useState(true);
  const hudRef = useRef<FaceHud | null>(null);
  const hudMountRef = useRef<HTMLDivElement | null>(null);

  // ---- scene + render loop (mount once) ----
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const scene = createScene(canvas);
    sceneRef.current = scene;
    hudRef.current = createFaceHud();

    scene.start((dt, elapsed) => {
      const avatar = avatarRef.current;
      if (!avatar) return;
      // Apply face frames against the audio clock (audio is master).
      const t = playerRef.current?.getUtteranceTimeMs() ?? -1;
      let w: number[] | null = null;
      if (t >= 0 && faceBuffer.current.length > 0) {
        const { a, b, f } = sampleFrames(faceBuffer.current, t);
        w = lerpWeights(a, b, f);
        avatar.applyFrame(w ? { tMs: t, weights: w } : null);
      } else {
        avatar.applyFrame(null); // decay to neutral when idle
      }
      const buf = faceBuffer.current;
      hudRef.current?.update(
        t, buf.length, buf.length ? buf[buf.length - 1].tMs : null, w);
      avatar.update(dt, elapsed);
    });

    return () => {
      scene.dispose();
      avatarRef.current?.dispose();
      playerRef.current?.dispose();
      socketRef.current?.close();
    };
  }, []);

  // ---- character swap ----
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    let cancelled = false;

    const build = async () => {
      const old = avatarRef.current;
      let next: AvatarRenderer;
      try {
        next = createAvatar(characterKind, glbUrl || undefined);
        await next.load();
      } catch (e) {
        setError(`Failed to load character: ${e instanceof Error ? e.message : String(e)}`);
        // Fall back to the procedural placeholder so the UI never breaks.
        next = createAvatar("procedural");
        await next.load();
      }
      if (cancelled) { next.dispose(); return; }
      if (old) { scene.scene.remove(old.object3D); old.dispose(); }
      avatarRef.current = next;
      scene.scene.add(next.object3D);
      next.setScale(scaleRef.current); // carry the slider across character swaps
    };
    void build();
    return () => { cancelled = true; };
  }, [characterKind, glbUrl]);

  // ---- avatar scale (slider) ----
  useEffect(() => {
    scaleRef.current = avatarScale;
    avatarRef.current?.setScale(avatarScale);
  }, [avatarScale]);

  // ---- debug HUD mount (direct DOM, no per-frame React renders) ----
  useEffect(() => {
    const mount = hudMountRef.current;
    const hud = hudRef.current;
    if (mount && hud && showHud) {
      mount.replaceChildren(hud.el);
      return () => mount.replaceChildren();
    }
  }, [showHud]);

  // ---- websocket (mount once) ----
  useEffect(() => {
    const ensurePlayer = () => {
      if (!playerRef.current) {
        const p = new UtterancePlayer();
        p.onFirstPlay = () => {
          setStatus("speaking");
          setTtfaMs(Math.round(performance.now() - sendTimeRef.current));
        };
        p.onEnded = () => setStatus("idle");
        playerRef.current = p;
      }
      return playerRef.current;
    };

    const socket = new AvatarSocket(defaultWsUrl(), {
      onOpen: () => setConnected(true),
      onClose: () => setConnected(false),
      onBegin: (uttId) => {
        uttRef.current = uttId;
        faceBuffer.current = [];
        // Barge-in: a new utterance supersedes whatever is still playing.
        // Without this, the old audio clock keeps running and the new
        // utterance's frames (tMs from 0) get sampled against a stale,
        // already-advanced clock — the mouth freezes on the last frame.
        playerRef.current?.cancel();
      },
      onSentence: (utt, _i, durMs, b64) => {
        if (utt !== uttRef.current) return; // stale utterance
        void ensurePlayer().enqueue(b64, durMs);
      },
      onFace: (utt, tMs, w) => {
        if (utt !== uttRef.current) return; // stale utterance
        faceBuffer.current.push({ tMs, weights: w });
      },
      onState: (s) => { if (s === "thinking") setStatus("thinking"); },
      onEnd: (utt) => { /* player.onEnded drives idle; safety net: */
        console.info(`[avatar] utterance ${utt} complete — ${faceBuffer.current.length} face frames buffered`);
        if ((playerRef.current?.getUtteranceTimeMs() ?? -1) < 0) setStatus("idle");
      },
      onError: (m) => { setError(m); setStatus("idle"); },
    });
    socketRef.current = socket;
    socket.connect();
    return () => socket.close();
  }, []);

  const send = () => {
    const trimmed = text.trim();
    if (!trimmed || !socketRef.current) return;
    const player = playerRef.current ?? new UtterancePlayer();
    playerRef.current = player;
    player.unlock();
    player.onFirstPlay = () => {
      setStatus("speaking");
      setTtfaMs(Math.round(performance.now() - sendTimeRef.current));
    };
    player.onEnded = () => setStatus("idle");
    sendTimeRef.current = performance.now();
    setTtfaMs(null);
    setError(null);
    setStatus("thinking");
    socketRef.current.sendSpeak(trimmed);
    setText("");
  };

  const cancel = () => {
    socketRef.current?.sendCancel();
    playerRef.current?.cancel();
    faceBuffer.current = [];
    setStatus("idle");
  };

  const meta = STATE_META[status];

  return (
    <div className="app">
      <canvas ref={canvasRef} className="viewport" />

      <div className="topbar">
        <span className="pill" style={{ background: meta.color }}>{meta.label}</span>
        <span className={`dot ${connected ? "on" : "off"}`} title={connected ? "connected" : "disconnected"} />
        {ttfaMs !== null && <span className="ttfa">TTFA {ttfaMs} ms</span>}
        <label className="hud-toggle" title="Face debug HUD: playhead + top blendshape weights">
          <input
            type="checkbox"
            checked={showHud}
            onChange={(e) => setShowHud(e.target.checked)}
          />
          HUD
        </label>
      </div>

      {showHud && <div ref={hudMountRef} className="face-hud-mount" />}

      {error && <div className="error" onClick={() => setError(null)}>{error}</div>}

      <div className="bottombar">
        <div className="character-picker">
          <label>
            Character:{" "}
            <select
              value={characterKind}
              onChange={(e) => setCharacterKind(e.target.value as AvatarKind)}
            >
              <option value="procedural">Procedural placeholder</option>
              <option value="glb">ARKit GLB</option>
            </select>
          </label>
          {characterKind === "glb" && (
            <input
              type="text"
              placeholder="/characters/your-model.glb"
              value={glbUrl}
              onChange={(e) => setGlbUrl(e.target.value)}
            />
          )}
          <label className="scale">
            Scale:
            <input
              type="range"
              min={0.3}
              max={2}
              step={0.05}
              value={avatarScale}
              onChange={(e) => setAvatarScale(Number(e.target.value))}
            />
            <span className="scale-val">{avatarScale.toFixed(2)}×</span>
          </label>
        </div>
        <div className="composer">
          <input
            type="text"
            value={text}
            placeholder="Say something to the avatar…"
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") send(); }}
          />
          <button onClick={send} disabled={!connected}>Send</button>
          <button className="secondary" onClick={cancel}>Cancel</button>
        </div>
      </div>
    </div>
  );
}
