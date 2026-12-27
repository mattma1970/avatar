import { useEffect, useRef, useState } from "react";
import { createScene, DEFAULT_VIEW, type SceneHandle, type ViewControls } from "./three/scene";
import { createAvatar, DEFAULT_CHARACTER_GLB, type AvatarKind } from "./avatar/factory";
import type { AvatarRenderer, FaceFrame } from "./avatar/types";
import { sampleFrames, lerpWeights } from "./avatar/interpolation";
import { UtterancePlayer } from "./audio/player";
import { ChatLatencyTracker } from "./chatLatency.mjs";
import {
  safeSearchResultUrl,
  upsertSearchActivity,
  type TranscriptEntry,
} from "./searchActivity.mjs";
import { AvatarSocket, defaultWsUrl } from "./net/ws";
import { STATE_META, type AgentState } from "./state/status";
import { createFaceHud, type FaceHud } from "./debug/hud";
import ActorPanel, { type PanelCatalog } from "./ui/ActorPanel";
import GazePanel from "./ui/GazePanel";
import { DEFAULT_GAZE, type GazeConfig, type GazeMode } from "./avatar/gaze";
import "./styles.css";

// Character selection persists across reloads (judging sessions involve a
// lot of refreshes; re-typing the GLB path each time is friction).
const recall = (key: string): string | null => {
  try { return localStorage.getItem(key); } catch { return null; }
};
const remember = (key: string, value: string) => {
  try { localStorage.setItem(key, value); } catch { /* private mode: skip */ }
};

interface ActorStyle { id: string; label: string; note?: string; base?: string; params?: Record<string, number>; bs_params?: Record<string, number>; custom?: boolean; }
interface StylesResponse { default?: string; styles?: ActorStyle[]; controls?: PanelCatalog; }
interface SavedPanel { actor: string; face: Record<string, number>; bs: Record<string, number>; dirty: boolean; }
/** fetchStyles result: styles guaranteed present. */
type LoadedStyles = { default: string; styles: ActorStyle[]; controls?: PanelCatalog };

// ---- Web Speech API (push-to-talk) ----------------------------------------
// Minimal structural type: we only set well-known fields. Chrome/Edge only;
// the mic button is hidden when the API is absent.
interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  start(): void;
  stop(): void;
  onresult: ((e: { resultIndex: number; results: ArrayLike<{ isFinal: boolean; 0: { transcript: string } }> }) => void) | null;
  onerror: ((e: unknown) => void) | null;
  onend: (() => void) | null;
}
const SpeechRecognitionCtor: (new () => SpeechRecognitionLike) | undefined =
  (window as unknown as { SpeechRecognition?: new () => SpeechRecognitionLike; webkitSpeechRecognition?: new () => SpeechRecognitionLike })
    .SpeechRecognition
  ?? (window as unknown as { webkitSpeechRecognition?: new () => SpeechRecognitionLike })
    .webkitSpeechRecognition;

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const sceneRef = useRef<SceneHandle | null>(null);
  const avatarRef = useRef<AvatarRenderer | null>(null);
  const playerRef = useRef<UtterancePlayer | null>(null);
  const socketRef = useRef<AvatarSocket | null>(null);
  const faceBuffer = useRef<FaceFrame[]>([]);
  const sendTimeRef = useRef<number>(0);
  const uttRef = useRef<string | null>(null); // current utterance; stale ones are dropped
  const chatTimingRef = useRef<ChatLatencyTracker | null>(null);

  const [status, setStatus] = useState<AgentState>("idle");
  const statusRef = useRef<AgentState>("idle");
  const [connected, setConnected] = useState(false);
  const [ttfaMs, setTtfaMs] = useState<number | null>(null);
  const [answerTtfaMs, setAnswerTtfaMs] = useState<number | null>(null);
  const [playbackCompleteMs, setPlaybackCompleteMs] = useState<number | null>(null);
  const [searchDurationMs, setSearchDurationMs] = useState<number | null>(null);
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [characterKind, setCharacterKind] = useState<AvatarKind>(
    () => (recall("character.kind") === "procedural" ? "procedural" : "glb"));
  const [glbUrl, setGlbUrl] = useState(
    () => recall("character.glb") || DEFAULT_CHARACTER_GLB);
  // Voice selection (Kokoro voice packs; list fetched from the backend).
  const [voices, setVoices] = useState<Array<{ id: string; label: string }>>([]);
  const [voice, setVoice] = useState(() => recall("character.voice") || "");
  // Actor selection (A2F motion-style presets; NIM face source only).
  const [actorStyles, setActorStyles] = useState<ActorStyle[]>([]);
  const [actor, setActor] = useState(() => recall("character.actor") || "");
  // Actor tuning panel: slider overlay on top of the selected preset.
  const [panelCatalog, setPanelCatalog] = useState<PanelCatalog | null>(null);
  const [showPanel, setShowPanel] = useState(true);
  const [faceValues, setFaceValues] = useState<Record<string, number>>({});
  const [bsValues, setBsValues] = useState<Record<string, number>>({});
  const [panelDirty, setPanelDirty] = useState(false);
  const [avatarScale, setAvatarScale] = useState(1);
  const scaleRef = useRef(1);
  // Gaze calibration (eye contact + resting offsets), per character: rigs
  // differ, so each character keeps its own. Loaded on character change;
  // persisted only from the change handler (never on load).
  const [gazeCfg, setGazeCfg] = useState<GazeConfig>({ ...DEFAULT_GAZE });
  const gazeCfgRef = useRef(gazeCfg);
  const gazeKeyRef = useRef("");
  const [gazeMode, setGazeMode] = useState<GazeMode | null>(null);
  const [showGaze, setShowGaze] = useState(false);

  const configurePlayer = (player: UtterancePlayer) => {
    player.onFirstPlay = () => {
      setStatus("speaking");
      const timing = chatTimingRef.current;
      const elapsed = timing && timing.uttId === uttRef.current
        ? timing.markFirstAudibleAudio()
        : Math.round(performance.now() - sendTimeRef.current);
      setTtfaMs(elapsed);
    };
    player.onSegmentStart = (segment) => {
      const timing = chatTimingRef.current;
      if (!timing || timing.uttId !== uttRef.current) return;
      const elapsed = timing.markSegmentStart(segment);
      if (elapsed === null) return;
      setAnswerTtfaMs(elapsed);
    };
    player.onEnded = () => {
      setStatus("idle");
      const timing = chatTimingRef.current;
      if (!timing || timing.uttId !== uttRef.current) return;
      const snapshot = timing.markPlaybackComplete();
      if (!snapshot) return;
      setPlaybackCompleteMs(snapshot.playback_complete_ms);
      console.info("[chat-latency]", snapshot);
    };
  };

  useEffect(() => {
    const key = `character.gaze:${characterKind}:${glbUrl || ""}`;
    gazeKeyRef.current = key;
    let cfg = { ...DEFAULT_GAZE };
    try {
      const raw = recall(key);
      if (raw) cfg = { ...DEFAULT_GAZE, ...JSON.parse(raw) as GazeConfig };
    } catch { /* corrupt entry: fall back to defaults */ }
    gazeCfgRef.current = cfg;
    setGazeCfg(cfg);
    avatarRef.current?.setGazeConfig?.(cfg);
  }, [characterKind, glbUrl]);

  const onGazeChange = (cfg: GazeConfig) => {
    gazeCfgRef.current = cfg;
    setGazeCfg(cfg);
    avatarRef.current?.setGazeConfig?.(cfg);
    remember(gazeKeyRef.current, JSON.stringify(cfg));
  };
  const onGazeReset = () => onGazeChange({ ...DEFAULT_GAZE });
  // Debug HUD (lip-sync quality judging): playhead + top weights.
  const [showHud, setShowHud] = useState(true);
  const hudRef = useRef<FaceHud | null>(null);
  const hudMountRef = useRef<HTMLDivElement | null>(null);
  // Agent loop: composer mode (chat = LLM reply, say = verbatim), the
  // running transcript, and push-to-talk state.
  const [mode, setMode] = useState<"chat" | "say">(
    () => (recall("composer.mode") === "say" ? "say" : "chat"));
  const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);
  const transcriptRef = useRef<HTMLDivElement | null>(null);
  const [listening, setListening] = useState(false);
  const [interim, setInterim] = useState("");
  const recogRef = useRef<SpeechRecognitionLike | null>(null);
  // Hold-to-capture push-to-talk: while the button is held we only
  // ACCUMULATE transcript; the chat message is sent once, on release, so
  // the LLM always sees the complete utterance. (Chrome finalizes results
  // on any mid-sentence pause, which used to leak partial sends.)
  const holdingRef = useRef(false);
  const finalRef = useRef("");
  const interimRef = useRef("");
  const stopTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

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
        t, buf.length, buf.length ? buf[buf.length - 1].tMs : null, w,
        avatar.bodyPhaseLabel);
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

    // View framing is a per-character choice (head-only assets vs full-body
    // RPM exports frame very differently): restore this character's saved
    // drag/zoom, else the default head framing. Saved on drag end / wheel /
    // recenter, debounced.
    const viewKey = `character.view:${characterKind}:${glbUrl || ""}`;
    let stored: ViewControls | null = null;
    try {
      const raw = recall(viewKey);
      if (raw) stored = JSON.parse(raw) as ViewControls;
    } catch { stored = null; }
    scene.setView(stored ?? DEFAULT_VIEW);
    let saveTimer = 0;
    const offView = scene.onViewChange((v) => {
      window.clearTimeout(saveTimer);
      saveTimer = window.setTimeout(() => remember(viewKey, JSON.stringify(v)), 300);
    });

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
      next.setState(statusRef.current); // carry the agent-UX state (body clips)
      scene.setGround(next.groundY ?? null); // disc under full-body feet, if any
      next.setCamera?.(scene.camera); // gaze layer: eye contact with the user
      next.setGazeConfig?.(gazeCfgRef.current);
      setGazeMode(next.gazeMode ?? null);
    };
    void build();
    return () => {
      cancelled = true;
      offView();
      window.clearTimeout(saveTimer);
    };
  }, [characterKind, glbUrl]);

  // ---- avatar scale (slider) ----
  useEffect(() => {
    scaleRef.current = avatarScale;
    const avatar = avatarRef.current;
    avatar?.setScale(avatarScale);
    // Feet move with the eye-anchored scale — keep the ground disc under them.
    sceneRef.current?.setGround(avatar?.groundY ?? null);
  }, [avatarScale]);

  // ---- agent-UX state -> avatar -------------------------------------------
  // Drives the whole-body clip layer (idle/thinking crossfades, gesture
  // suppression while speaking) and the procedural sway amplitude. Without
  // this the avatar never leaves its "idle" stance.
  useEffect(() => {
    statusRef.current = status;
    avatarRef.current?.setState(status);
  }, [status]);

  // ---- debug HUD mount (direct DOM, no per-frame React renders) ----
  useEffect(() => {
    const mount = hudMountRef.current;
    const hud = hudRef.current;
    if (mount && hud && showHud) {
      mount.replaceChildren(hud.el);
      return () => mount.replaceChildren();
    }
  }, [showHud]);

  // ---- voice + actor lists (mount once; empty list -> no dropdown) ----
  useEffect(() => {
    let cancelled = false;
    fetch("/api/voices")
      .then((r) => (r.ok ? r.json() : null))
      .then((data: { engine?: string; default?: string; voices?: Array<{ id: string; label: string }> } | null) => {
        if (cancelled || !data?.voices?.length) return;
        const list = data.voices;
        setVoices(list);
        // Keep the remembered selection if it is still offered, else adopt
        // the server default.
        setVoice((v) =>
          v && list.some((x) => x.id === v) ? v : (data.default ?? ""));
      })
      .catch(() => { /* backend unreachable: selector stays hidden */ });

    void (async () => {
      const data = await fetchStyles();
      if (cancelled || !data) return;
      const stored = recall("character.actor") || "";
      const chosen = stored && data.styles.some((s) => s.id === stored)
        ? stored : (data.default ?? "");
      setActor(chosen);
      // Panel: restore a dirty overlay saved for THIS actor, else start
      // clean from the chosen actor's values.
      let saved: SavedPanel | null = null;
      try {
        const raw = recall("character.panel");
        if (raw) saved = JSON.parse(raw) as SavedPanel;
      } catch { saved = null; }
      if (data.controls && saved?.dirty && saved.actor === chosen) {
        setFaceValues(saved.face);
        setBsValues(saved.bs);
        setPanelDirty(true);
      } else {
        initPanel(chosen, data.styles, data.controls ?? null);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  /** Fetch the actor list + control catalog (also used after saving). */
  const fetchStyles = async (): Promise<LoadedStyles | null> => {
    try {
      const r = await fetch("/api/styles");
      if (!r.ok) return null;
      const data = await r.json() as StylesResponse;
      if (!data?.styles?.length) return null;
      setActorStyles(data.styles);
      if (data.controls) setPanelCatalog(data.controls);
      return { default: data.default ?? "", styles: data.styles,
               controls: data.controls };
    } catch { return null; }
  };

  /** Reset the panel sliders to an actor's values (also used on actor swap). */
  const initPanel = (styleId: string, list: ActorStyle[], cat: PanelCatalog | null) => {
    const st = list.find((s) => s.id === styleId);
    if (!st || !cat) return;
    setFaceValues({ ...st.params });
    const savedBs = st.bs_params ?? {};
    setBsValues(Object.fromEntries(
      cat.bs_multipliers.map((c) => [c.key, savedBs[c.key] ?? cat.bs_default])));
    setPanelDirty(false);
  };

  const resetPanel = () => initPanel(actor, actorStyles, panelCatalog);

  /** Persist the current slider state as a named custom actor (server-side). */
  const saveActor = async (name: string) => {
    try {
      const cur = actorStyles.find((s) => s.id === actor);
      const r = await fetch("/api/styles", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          base: cur?.base ?? actor,   // custom actors chain to their builtin base
          face_params: faceValues,
          bs_multipliers: bsValues,
        }),
      });
      if (!r.ok) {
        const e = await r.json().catch(() => null);
        throw new Error(e?.detail ?? `save failed (${r.status})`);
      }
      const { saved } = await r.json() as { saved: { id: string } };
      const data = await fetchStyles();
      if (data) {
        setActor(saved.id);
        remember("character.actor", saved.id);
        initPanel(saved.id, data.styles, data.controls ?? panelCatalog);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const onFace = (key: string, value: number) => {
    setFaceValues((v) => ({ ...v, [key]: value }));
    setPanelDirty(true);
  };
  const onBs = (key: string, value: number) => {
    setBsValues((v) => ({ ...v, [key]: value }));
    setPanelDirty(true);
  };

  // Persist the panel overlay with the actor it belongs to.
  useEffect(() => {
    if (!panelCatalog) return;
    remember("character.panel", JSON.stringify(
      { actor, face: faceValues, bs: bsValues, dirty: panelDirty }));
  }, [actor, faceValues, bsValues, panelDirty, panelCatalog]);

  // ---- websocket (mount once) ----
  useEffect(() => {
    const ensurePlayer = () => {
      if (!playerRef.current) {
        const p = new UtterancePlayer();
        configurePlayer(p);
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
      onSentence: (utt, _i, durMs, b64, segment) => {
        if (utt !== uttRef.current) return; // stale utterance
        void ensurePlayer().enqueue(b64, durMs, segment);
      },
      onFace: (utt, tMs, w) => {
        if (utt !== uttRef.current) return; // stale utterance
        faceBuffer.current.push({ tMs, weights: w });
      },
      onState: (s) => { if (s === "thinking") setStatus("thinking"); },
      onAgentText: (utt, text) => {
        // Group consecutive sentences of one reply into one bubble.
        setTranscript((t) => {
          const last = t[t.length - 1];
          if (last && last.role === "assistant" && last.utt === utt) {
            return [...t.slice(0, -1), { ...last, text: last.text + " " + text }];
          }
          return [...t, { role: "assistant", utt, text }];
        });
      },
      onAgentTiming: (utt, tool, durationMs) => {
        const timing = chatTimingRef.current;
        if (!timing || timing.uttId !== utt) return;
        if (tool === "web_search") {
          timing.markWebSearch(durationMs);
          setSearchDurationMs(timing.webSearchMs);
        }
      },
      onAgentSearch: (activity) => {
        if (activity.uttId !== uttRef.current) return;
        setTranscript((entries) => upsertSearchActivity(entries, activity));
      },
      onEnd: (utt) => {
        console.info(`[avatar] utterance ${utt} complete — ${faceBuffer.current.length} face frames buffered`);
        playerRef.current?.finish();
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
    configurePlayer(player);
    player.unlock();
    const startedAt = performance.now();
    sendTimeRef.current = startedAt;
    setTtfaMs(null);
    setAnswerTtfaMs(null);
    setPlaybackCompleteMs(null);
    setSearchDurationMs(null);
    setError(null);
    setStatus("thinking");
    const opts = {
      voice: voice || undefined,
      style: actor || undefined,
      faceParams: panelDirty ? faceValues : undefined,
      bsMultipliers: panelDirty ? bsValues : undefined,
    };
    if (mode === "chat") {
      const uttId = socketRef.current.sendChat(trimmed, opts);
      chatTimingRef.current = new ChatLatencyTracker(uttId, startedAt);
      setTranscript((t) => [...t, { role: "user", text: trimmed }]);
    } else {
      chatTimingRef.current = null;
      socketRef.current.sendSpeak(trimmed, opts);
    }
    setText("");
  };

  /** Push-to-talk, hold-to-capture: the recognizer runs while the button is
   * held and NOTHING is sent until release — the model always gets the full
   * utterance. Starting the mic still interrupts the avatar (barge-in), and
   * the avatar shows "listening" while you talk. Speech-to-text runs in the
   * browser (Web Speech API; Chrome/Edge; vendor cloud).
   *
   * Chrome quirks this absorbs: it finalizes a result on any mid-sentence
   * PAUSE (which used to send partial input mid-hold), and it can kill the
   * session even in continuous mode — so finals accumulate in a ref and a
   * fresh recognizer spawns whenever the session dies while still held.
   * True END-OF-SPEECH DETECTION (server-side VAD) is the future upgrade
   * for continuous, hands-free input; this is the explicit-release
   * stopgap. */
  const sendHeldUtterance = () => {
    const said = `${finalRef.current} ${interimRef.current}`.replace(/\s+/g, " ").trim();
    finalRef.current = "";
    interimRef.current = "";
    setInterim("");
    setListening(false);
    if (!said) { setStatus("idle"); return; }
    setTranscript((t) => [...t, { role: "user", text: said }]);
    setStatus("thinking");
    const startedAt = performance.now();
    sendTimeRef.current = startedAt;
    setTtfaMs(null);
    setAnswerTtfaMs(null);
    setPlaybackCompleteMs(null);
    setSearchDurationMs(null);
    const uttId = socketRef.current?.sendChat(said, {
      voice: voice || undefined,
      style: actor || undefined,
      faceParams: panelDirty ? faceValues : undefined,
      bsMultipliers: panelDirty ? bsValues : undefined,
    });
    if (uttId) {
      chatTimingRef.current = new ChatLatencyTracker(uttId, startedAt);
    }
  };

  const makeRecognition = (): SpeechRecognitionLike => {
    const r = new SpeechRecognitionCtor!();
    r.lang = "en-US";
    r.continuous = true;
    r.interimResults = true;
    r.onresult = (e) => {
      let interimTxt = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const res = e.results[i];
        if (res.isFinal) finalRef.current += res[0].transcript;
        else interimTxt += res[0].transcript;
      }
      interimRef.current = interimTxt;
      setInterim(interimTxt);
    };
    r.onerror = (e) => {
      // Unrecoverable mic/permission errors end the hold; onend then sends
      // whatever was captured. Transient errors (no-speech etc.) are
      // covered by the restart in onend.
      const err = (e as { error?: string }).error;
      if (err === "not-allowed" || err === "service-not-allowed" || err === "audio-capture") {
        holdingRef.current = false;
      }
    };
    r.onend = () => {
      if (recogRef.current === r && holdingRef.current) {
        // Session died mid-hold (pause timeout, network blip): keep
        // capturing with a fresh recognizer. If the spawn fails, leave the
        // hold alive — release still sends what was captured.
        try {
          const next = makeRecognition();
          recogRef.current = next;
          next.start();
        } catch { /* dead mic: release-time send covers it */ }
        return;
      }
      if (recogRef.current === r) recogRef.current = null;
      if (!holdingRef.current) sendHeldUtterance();
    };
    return r;
  };

  const startListening = () => {
    if (!SpeechRecognitionCtor || !socketRef.current || holdingRef.current) return;
    cancel(); // barge-in: silence the avatar before opening the mic
    if (stopTimerRef.current) { clearTimeout(stopTimerRef.current); stopTimerRef.current = null; }
    holdingRef.current = true;
    finalRef.current = "";
    interimRef.current = "";
    setInterim("");
    setStatus("listening");
    const r = makeRecognition();
    recogRef.current = r;
    try { r.start(); setListening(true); } catch { holdingRef.current = false; setStatus("idle"); }
  };

  const stopListening = () => {
    if (!holdingRef.current) return;
    holdingRef.current = false;
    try { recogRef.current?.stop(); } catch { /* session already dead */ }
    setListening(false);
    // Chrome finalizes pending speech after stop(), then fires onend,
    // which sends. Fallback timer in case onend never fires.
    stopTimerRef.current = setTimeout(() => {
      stopTimerRef.current = null;
      recogRef.current = null;
      sendHeldUtterance();
    }, 600);
  };

  // Keep the transcript scrolled to the newest entry.
  useEffect(() => {
    const el = transcriptRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [transcript, interim]);

  const cancel = () => {
    socketRef.current?.sendCancel();
    playerRef.current?.cancel();
    faceBuffer.current = [];
    setStatus("idle");
  };

  const meta = STATE_META[status];

  return (
    <div className="app">
      <canvas
        ref={canvasRef}
        className="viewport"
        title="Drag to reposition · scroll to zoom · double-click to recenter"
      />

      <div className="topbar">
        <span className="pill" style={{ background: meta.color }}>{meta.label}</span>
        <span className={`dot ${connected ? "on" : "off"}`} title={connected ? "connected" : "disconnected"} />
        {ttfaMs !== null && (
          <span className="ttfa" title="TTFA is first audible audio (including any spoken search acknowledgment). Answer time excludes that acknowledgment.">
            TTFA {ttfaMs} ms
            {answerTtfaMs !== null && ` · answer ${answerTtfaMs} ms`}
            {searchDurationMs !== null && ` · search ${searchDurationMs} ms`}
            {playbackCompleteMs !== null && ` · total ${playbackCompleteMs} ms`}
          </span>
        )}
        <label className="hud-toggle" title="Face debug HUD: playhead + top blendshape weights">
          <input
            type="checkbox"
            checked={showHud}
            onChange={(e) => setShowHud(e.target.checked)}
          />
          HUD
        </label>
        <label className="hud-toggle" title="Actor tuning panel: face-param dials + blendshape multipliers (applies from the next sentence)">
          <input
            type="checkbox"
            checked={showPanel}
            onChange={(e) => setShowPanel(e.target.checked)}
          />
          Tune
        </label>
        <button
          className="recenter"
          title="Reset the view to the default head framing (double-click the viewport does the same)"
          onClick={() => sceneRef.current?.resetView()}
        >
          ⌖ Recenter
        </button>
        <label className="hud-toggle" title="Gaze calibration: eye contact with the camera + resting head/eye offsets">
          <input
            type="checkbox"
            checked={showGaze}
            onChange={(e) => setShowGaze(e.target.checked)}
          />
          Gaze
        </label>
      </div>

      {showHud && <div ref={hudMountRef} className="face-hud-mount" />}

      {showGaze && (
        <GazePanel
          cfg={gazeCfg}
          mode={gazeMode}
          onChange={onGazeChange}
          onReset={onGazeReset}
        />
      )}

      {(transcript.length > 0 || interim) && (
        <div className="transcript" ref={transcriptRef}>
          {transcript.map((e, i) => (
            e.role === "search" ? (
              <details
                key={`search-${e.callId}`}
                className={`t-entry search-activity ${e.status}`}
              >
                <summary>
                  <span className="search-indicator" aria-hidden="true">
                    {e.status === "searching" ? "…" : e.status === "complete" ? "✓" : "!"}
                  </span>
                  {e.status === "searching"
                    ? "Searching the web"
                    : e.status === "complete"
                      ? "Web search results"
                      : "Web search unavailable"}
                </summary>
                <div className="search-query">
                  <span className="search-label">Query</span>
                  <div>{e.query || "No valid query was provided."}</div>
                </div>
                {e.status === "searching" && (
                  <div className="search-wait">Searching public web sources…</div>
                )}
                {e.status === "error" && (
                  <div className="search-wait">Search did not return usable results.</div>
                )}
                {e.results.length > 0 && (
                  <ul className="search-results">
                    {e.results.map((result, resultIndex) => {
                      const href = safeSearchResultUrl(result.url);
                      return (
                        <li key={`${e.callId}-${resultIndex}`}>
                          {href
                            ? <a href={href} target="_blank" rel="noopener noreferrer">
                              {result.title || href}
                            </a>
                            : <span>{result.title || result.url || "Untitled result"}</span>}
                          {result.snippet && <p>{result.snippet}</p>}
                        </li>
                      );
                    })}
                  </ul>
                )}
              </details>
            ) : (
              <div key={`message-${i}`} className={`t-entry ${e.role}`}>
                <span className="t-who">{e.role === "user" ? "You" : "Avatar"}</span>
                {e.text}
              </div>
            )
          ))}
          {interim && (
            <div className="t-entry user interim">
              <span className="t-who">You</span>{interim}…
            </div>
          )}
        </div>
      )}

      {showPanel && panelCatalog && (
        <ActorPanel
          catalog={panelCatalog}
          faceValues={faceValues}
          bsValues={bsValues}
          presetLabel={actor}
          dirty={panelDirty}
          onFace={onFace}
          onBs={onBs}
          onReset={resetPanel}
          onSave={(name) => void saveActor(name)}
        />
      )}

      {error && <div className="error" onClick={() => setError(null)}>{error}</div>}

      <div className="bottombar">
        <div className="character-picker">
          <label>
            Character:{" "}
            <select
              value={characterKind}
              onChange={(e) => {
                const v = e.target.value as AvatarKind;
                setCharacterKind(v);
                remember("character.kind", v);
              }}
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
              onBlur={() => remember("character.glb", glbUrl)}
            />
          )}
          {voices.length > 0 && (
            <label>
              Voice:{" "}
              <select
                value={voice}
                title="Kokoro voice pack (first use of a voice downloads a few MB, then cached)"
                onChange={(e) => {
                  setVoice(e.target.value);
                  remember("character.voice", e.target.value);
                }}
              >
                {voices.map((v) => (
                  <option key={v.id} value={v.id}>{v.label}</option>
                ))}
              </select>
            </label>
          )}
          {actorStyles.length > 0 && (
            <label>
              Actor:{" "}
              <select
                value={actor}
                title="A2F motion style (face params sent per request — no NIM restart)"
                onChange={(e) => {
                  setActor(e.target.value);
                  remember("character.actor", e.target.value);
                  initPanel(e.target.value, actorStyles, panelCatalog);
                }}
              >
                {actorStyles.map((s) => (
                  <option key={s.id} value={s.id}>{s.label}</option>
                ))}
              </select>
            </label>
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
          <select
            value={mode}
            title="Chat = the avatar's LLM replies; Say = speak the text verbatim (testing / A-B)"
            onChange={(e) => {
              const v = e.target.value as "chat" | "say";
              setMode(v);
              remember("composer.mode", v);
            }}
          >
            <option value="chat">Chat</option>
            <option value="say">Say</option>
          </select>
          <input
            type="text"
            value={text}
            placeholder={mode === "chat"
              ? "Talk to the avatar… (hold 🎙 to speak)"
              : "Say this verbatim…"}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") send(); }}
          />
          {SpeechRecognitionCtor && (
            <button
              className={`mic ${listening ? "on" : ""}`}
              title={listening ? "release to send" : "hold to talk — interrupts the avatar"}
              onMouseDown={startListening}
              onMouseUp={stopListening}
              onMouseLeave={stopListening}
              onTouchStart={(e) => { e.preventDefault(); startListening(); }}
              onTouchEnd={stopListening}
            >🎙</button>
          )}
          <button onClick={send} disabled={!connected}>Send</button>
          <button className="secondary" onClick={cancel}>Cancel</button>
        </div>
      </div>
    </div>
  );
}
