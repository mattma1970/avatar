import { useEffect, useRef, useState } from "react";
import { createScene, DEFAULT_VIEW, type SceneHandle, type ViewControls } from "./three/scene";
import { createAvatar, DEFAULT_CHARACTER_GLB, type AvatarKind } from "./avatar/factory";
import type { AvatarRenderer, FaceFrame } from "./avatar/types";
import { sampleFrames, lerpWeights } from "./avatar/interpolation";
import { UtterancePlayer } from "./audio/player";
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

// score: retrieval score for book chunks (AVA-43); absent for web results.
interface SearchResult {
  title: string; url: string; snippet: string; score?: number;
}
// One chronological chat timeline: user/assistant messages and web-search
// entries interleaved in the order they happened. A search starts as the
// transient "searching…" indicator and is updated in place to the permanent
// collapsed result entry, so it stays at its turn's position as later turns
// append below it.
type TranscriptEntry =
  | { role: "user" | "assistant"; utt?: string; text: string }
  | {
      role: "search";
      id: string;
      query: string;
      results: SearchResult[];
      expanded: boolean;
      status: "searching" | "complete";
      // Tool that produced the activity (AVA-38); absent/"" = web_search.
      tool?: string;
    };

/** Drop in-flight search spinners (cancelled turn / new barge-in turn). */
const withoutSearching = (t: TranscriptEntry[]): TranscriptEntry[] =>
  t.some((e) => e.role === "search" && e.status === "searching")
    ? t.filter((e) => !(e.role === "search" && e.status === "searching"))
    : t;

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
  // Utterance lifecycle (AVA-29 review, refined in the AVA-31 sitting): a
  // reply is OVER only when the server has finished the utterance AND the
  // audio has fully drained (every accepted sentence finished, nothing
  // decoding — player.isDrained). Between-sentence gaps keep the avatar
  // "speaking" (audioDone re-arms on every enqueued sentence; the player's
  // drain callback is deferred past its decode chain). Both flags gate the
  // return to idle — a bored gesture can then never fire mid-speech.
  const replyAudioDoneRef = useRef(true);
  const replyServerDoneRef = useRef(true);

  const [status, setStatus] = useState<AgentState>("idle");
  const statusRef = useRef<AgentState>("idle");
  const [connected, setConnected] = useState(false);
  const [ttfaMs, setTtfaMs] = useState<number | null>(null);
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [characterKind, setCharacterKind] = useState<AvatarKind>(
    () => (recall("character.kind") === "procedural" ? "procedural" : "glb"));
  const [glbUrl, setGlbUrl] = useState(
    () => recall("character.glb") || DEFAULT_CHARACTER_GLB);
  // Voice selection (Kokoro voice packs; list fetched from the backend).
  const [voices, setVoices] = useState<Array<{ id: string; label: string }>>([]);
  const [voice, setVoice] = useState(() => recall("character.voice") || "");

  // Knowledge-source selection for chat turns (AVA-47): "web" or an
  // ingested book slug from GET /books. When a book is selected, chat
  // turns serve book_search bound to that book instead of web_search.
  // Empty book list -> no dropdown (unchanged behavior). The selection
  // persists under "knowledge.source"; a legacy "book.slug" value is
  // honored once (migrated on load).
  const [books, setBooks] = useState<Array<{ slug: string; title: string }>>([]);
  const [source, setSource] = useState(() => {
    const current = recall("knowledge.source");
    if (current) return current;
    const legacy = recall("book.slug");
    const migrated = legacy || "web";
    remember("knowledge.source", migrated);
    return migrated;
  });
  // Refs for the mount-once websocket closures (stale-closure avoidance).
  const sourceRef = useRef(source);
  const sourceTitleRef = useRef("");
  // Actor selection (A2F motion-style presets; NIM face source only).
  const [actorStyles, setActorStyles] = useState<ActorStyle[]>([]);
  const [actor, setActor] = useState(() => recall("character.actor") || "");
  // Actor tuning panel: slider overlay on top of the selected preset.
  const [panelCatalog, setPanelCatalog] = useState<PanelCatalog | null>(null);
  /** Which settings panel is open: none / tune (face dials) / head (Head
   *  Control). A radio group — only one can be visible at a time. */
  const [activePanel, setActivePanel] = useState<"none" | "tune" | "head">("none");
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
        avatar.bodyPhaseLabel, avatar.headPhaseLabel);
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
      // AVA-31: the conversational head layer reads the live loudness of
      // what the player is actually emitting (analyser on its graph).
      next.setSpeechLoudnessProvider?.(() => playerRef.current?.getLoudness() ?? 0);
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

    // Book catalog for chat-turn tool routing (AVA-38/47). Empty list ->
    // no dropdown; a remembered book slug is kept only if still offered.
    fetch("/api/books")
      .then((r) => (r.ok ? r.json() : null))
      .then((data: Array<{ slug: string; title: string }> | null) => {
        if (cancelled || !Array.isArray(data) || !data.length) return;
        setBooks(data);
        setSource((s) => (s !== "web" && data.some((x) => x.slug === s)
          ? s : "web"));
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

  // Refs mirroring the knowledge-source selection for the mount-once
  // websocket closures (AVA-47): send paths read sourceRef,
  // search-activity rendering reads sourceTitleRef (the selected
  // book's title; empty on web).
  useEffect(() => { sourceRef.current = source; }, [source]);
  useEffect(() => {
    const entry = books.find((b) => b.slug === source);
    sourceTitleRef.current = entry ? entry.title : "";
  }, [source, books]);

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
  // A reply is OVER: return to idle ONLY from a reply-active status. Never
  // clobber a pending request's "thinking" or an active mic-hold
  // "listening" — a stale drain flipping "idle" mid-wait let the
  // bored-gesture clock run around speech (AVA-31 sitting).
  const retireSpeaking = (why: string) => {
    if (statusRef.current === "speaking" || statusRef.current === "thinking") {
      console.info(`[status] ${statusRef.current} -> idle (${why})`);
      setStatus("idle");
    }
  };

  useEffect(() => {
    const ensurePlayer = () => {
      if (!playerRef.current) {
        const p = new UtterancePlayer();
        p.onFirstPlay = () => {
          setStatus("speaking");
          setTtfaMs(Math.round(performance.now() - sendTimeRef.current));
        };
        p.onEnded = () => {
          // Queue drained — the utterance's END only when the server is
          // done too; between sentences this is just a gap and the avatar
          // stays "speaking" (AVA-29 review: bored gestures must not fire
          // mid-reply).
          replyAudioDoneRef.current = true;
          if (replyServerDoneRef.current) retireSpeaking("audio drained + server done");
        };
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
        replyAudioDoneRef.current = false;
        replyServerDoneRef.current = false;
        // The server's authoritative "utterance started": re-assert
        // "thinking" so a stale drain from the previous reply cannot leave
        // the status at "idle" through this request's wait (the window
        // between a queued send and its dispatch). Never clobbers an
        // active mic-hold.
        if (statusRef.current !== "listening") setStatus("thinking");
        // Barge-in: a new utterance supersedes whatever is still playing.
        // Without this, the old audio clock keeps running and the new
        // utterance's frames (tMs from 0) get sampled against a stale,
        // already-advanced clock — the mouth freezes on the last frame.
        playerRef.current?.cancel();
      },
      onSentence: (utt, _i, durMs, b64) => {
        if (utt !== uttRef.current) return; // stale utterance
        // AVA-23 review fix: an enqueued sentence means audio is pending
        // AGAIN. Without re-arming here, a between-sentences queue drain
        // left replyAudioDoneRef stale-true, and the server's onEnd then
        // flipped the avatar to "idle" while later sentences were still
        // playing — bored gestures fired mid-speech.
        replyAudioDoneRef.current = false;
        // Transition from "thinking" to "speaking" the moment a sentence
        // arrives — don't wait for the player's onFirstPlay (its latch is
        // unreliable across the search-then-answer gap: the progress
        // message drains, re-arms the latch, and the answer's first play
        // fires a redundant no-op while the status never left "thinking"
        // in the push-to-talk path — AVA-23 sitting: eyes stayed in
        // thinking look-away during the entire spoken answer).
        if (statusRef.current === "thinking") {
          console.info("[status] thinking -> speaking (sentence arriving)");
          setStatus("speaking");
        }
        // Safety net: if the status was wrongly retired to "idle", correct
        // it so the gesture clock stops counting during speech.
        if (statusRef.current === "idle") {
          console.info("[status] idle -> speaking (sentence arrived; safety net)");
          setStatus("speaking");
        }
        void ensurePlayer().enqueue(b64, durMs);
      },
      onFace: (utt, tMs, w) => {
        if (utt !== uttRef.current) return; // stale utterance
        faceBuffer.current.push({ tMs, weights: w });
      },
      onState: (s) => {
        if (s === "thinking") setStatus("thinking");
        // The server sends "speaking" after all sentences are sent —
        // catch it as a safety net if onFirstPlay/onSentence didn't
        // transition the status (AVA-23: the eyes stayed in thinking
        // look-away during the entire spoken answer).
        if (s === "speaking" && statusRef.current === "thinking") {
          setStatus("speaking");
        }
      },
      onSearch: (utt, callId, status, query, results, tool) => {
        if (utt && utt !== uttRef.current) return; // stale utterance (barge-in)
        const id = callId || `search-${Date.now()}-${Math.random().toString(36).slice(2)}`;
        if (status === "searching") {
          // Append the transient indicator at its chronological place in
          // the timeline — right after the user's question for this turn.
          setTranscript((t) => {
            if (callId && t.some((e) => e.role === "search" && e.id === id)) return t;
            return [...t, {
              role: "search", id, query, results: [], expanded: false,
              status: "searching", tool: tool || undefined,
            }];
          });
        } else if (status === "complete") {
          // Convert the indicator IN PLACE to the permanent collapsed
          // result entry so it stays at this turn's position.
          setTranscript((t) => {
            let idx = callId
              ? t.findIndex((e) => e.role === "search" && e.id === id)
              : -1;
            if (idx < 0) {
              for (let i = t.length - 1; i >= 0; i--) {
                const e = t[i];
                if (e.role === "search" && e.status === "searching") {
                  idx = i;
                  break;
                }
              }
            }
            if (idx < 0) {
              return [...t, {
                role: "search", id, query, results, expanded: false,
                status: "complete", tool: tool || undefined,
              }];
            }
            return t.map((e, i) => i === idx && e.role === "search"
              ? { ...e, query: query || e.query, results, status: "complete",
                  tool: tool || e.tool }
              : e);
          });
        } else {
          // Search failed: remove only the transient spinner (the assistant
          // follows with the failure notice).
          setTranscript((t) => {
            if (callId) {
              return t.filter((e) =>
                !(e.role === "search" && e.id === id && e.status === "searching"));
            }
            for (let i = t.length - 1; i >= 0; i--) {
              const e = t[i];
              if (e.role === "search" && e.status === "searching") {
                return [...t.slice(0, i), ...t.slice(i + 1)];
              }
            }
            return t;
          });
        }
      },
      onAgentText: (utt, text) => {
        if (utt !== uttRef.current) return; // stale utterance (barge-in)
        // Group consecutive sentences of one reply into one bubble.
        setTranscript((t) => {
          const last = t[t.length - 1];
          if (last && last.role === "assistant" && last.utt === utt) {
            return [...t.slice(0, -1), { ...last, text: last.text + " " + text }];
          }
          return [...t, { role: "assistant", utt, text }];
        });
      },
      onEnd: (utt) => {
        if (utt !== uttRef.current) return; // stale utterance (barge-in)
        console.info(`[avatar] utterance ${utt} complete — ${faceBuffer.current.length} face frames buffered`);
        // Server finished the utterance. Return to idle ONLY when the
        // player's own accounting says everything is done: every accepted
        // sentence finished playing AND nothing is decoding (isDrained).
        // NB: the old !isActive check was WRONG — onBegin's cancel resets
        // utteranceStartCtx to -1, making isActive false during the first
        // sentence's decode window. If end arrived then (which it does
        // right after the last sentence message), the status retired from
        // "thinking" to "idle" while the sentence was still decoding,
        // and the character spoke with the status stuck at "idle" —
        // bored gestures fired mid-speech.
        replyServerDoneRef.current = true;
        if (!playerRef.current || playerRef.current.isDrained) {
          retireSpeaking("server end; audio fully drained");
        }
      },
      onError: (m) => {
        setError(m);
        // No more sentences are coming. Retire only when the player's
        // accounting says everything is done (same fix as onEnd: the
        // isActive check was wrong after onBegin's cancel).
        replyServerDoneRef.current = true;
        if (!playerRef.current || playerRef.current.isDrained) {
          retireSpeaking("error; audio fully drained");
        }
      },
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
    // Same gated drain handler the persistent player uses (ensurePlayer):
    // a queue drain between sentences is a GAP, not the utterance's end.
    player.onEnded = () => {
      replyAudioDoneRef.current = true;
      if (replyServerDoneRef.current) retireSpeaking("audio drained + server done");
    };
    sendTimeRef.current = performance.now();
    setTtfaMs(null);
    setError(null);
    // New reply: neither side is done (onBegin re-arms these too).
    replyAudioDoneRef.current = false;
    replyServerDoneRef.current = false;
    setStatus("thinking");
    const opts = {
      voice: voice || undefined,
      style: actor || undefined,
      faceParams: panelDirty ? faceValues : undefined,
      bsMultipliers: panelDirty ? bsValues : undefined,
    };
    if (mode === "chat") {
      // Knowledge-source selection (AVA-47): chat turns only — the
      // server binds the turn's retrieval tool to this value ("web" or
      // a book slug).
      uttRef.current = socketRef.current.sendChat(trimmed,
        { ...opts, knowledgeSource: sourceRef.current || "web" });
      setTranscript((t) => [
        ...withoutSearching(t),
        { role: "user", text: trimmed },
      ]);
    } else {
      uttRef.current = socketRef.current.sendSpeak(trimmed, opts);
      setTranscript(withoutSearching);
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
    if (!said) {
      // Mic held but nothing captured: nothing was sent, the barge-in
      // cancel already killed the old utterance — no reply is pending.
      replyAudioDoneRef.current = true;
      replyServerDoneRef.current = true;
      setStatus("idle");
      return;
    }
    setTranscript((t) => [
      ...withoutSearching(t),
      { role: "user", text: said },
    ]);
    // New reply: neither side is done (onBegin re-arms these too).
    replyAudioDoneRef.current = false;
    replyServerDoneRef.current = false;
    setStatus("thinking");
    sendTimeRef.current = performance.now();
    uttRef.current = socketRef.current?.sendChat(said, {
      voice: voice || undefined,
      style: actor || undefined,
      faceParams: panelDirty ? faceValues : undefined,
      bsMultipliers: panelDirty ? bsValues : undefined,
      knowledgeSource: sourceRef.current || "web",
    }) ?? null;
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
      // AVA-31: each interim phrase is a "the user just said something"
      // beat — the conversational head layer throttles it (≥2 s) into
      // small affirmation nods while listening.
      if (interimTxt) avatarRef.current?.onSpeechBeat?.();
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
    // Detach the utterance id: the server checks cancel BETWEEN sentences,
    // so one already in flight can still arrive — dropping it here (and
    // every other stale message for that utterance) keeps it from playing
    // over the mic hold. Nothing is pending anymore.
    uttRef.current = null;
    replyAudioDoneRef.current = true;
    replyServerDoneRef.current = true;
    setTranscript(withoutSearching);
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
        {ttfaMs !== null && <span className="ttfa">TTFA {ttfaMs} ms</span>}
        <label className="hud-toggle" title="Face debug HUD: playhead + top blendshape weights + head action">
          <input
            type="checkbox"
            checked={showHud}
            onChange={(e) => setShowHud(e.target.checked)}
          />
          HUD
        </label>
        <div className="panel-group" role="radiogroup" aria-label="Settings panel">
          {(["none", "tune", "head"] as const).map((p) => (
            <button
              key={p}
              role="radio"
              aria-checked={activePanel === p}
              className={`panel-btn ${activePanel === p ? "active" : ""}`}
              title={p === "none"
                ? "Close all settings panels"
                : p === "tune"
                  ? "Actor tuning panel: face-param dials + blendshape multipliers (applies from the next sentence)"
                  : "Head control: eye contact + resting head/eye offsets + conversational head motion (speech-driven nods/drift)"}
              onClick={() => setActivePanel(p)}
            >
              {p === "none" ? "None" : p === "tune" ? "Tune" : "Head Control"}
            </button>
          ))}
        </div>
        <button
          className="recenter"
          title="Reset the view to the default head framing (double-click the viewport does the same)"
          onClick={() => sceneRef.current?.resetView()}
        >
          ⌖ Recenter
        </button>
      </div>

      {showHud && <div ref={hudMountRef} className="face-hud-mount" />}

      {activePanel === "head" && (
        <GazePanel
          cfg={gazeCfg}
          mode={gazeMode}
          onChange={onGazeChange}
          onReset={onGazeReset}
        />
      )}

      {(transcript.length > 0 || interim) && (
        <div className="transcript" ref={transcriptRef}>
          {transcript.map((e, i) => {
            if (e.role === "search") {
              if (e.status === "searching") {
                return (
                  <div key={`search-${e.id}`} className="t-entry search-activity">
                    <span className="search-icon" aria-hidden>🔍</span>
                    <span className="search-text">
                      {e.tool === "book_search"
                        ? `Searching ${sourceTitleRef.current || "the book"} for `
                        : "Searching the web for "}
                      <em>{e.query.slice(0, 60)}</em>…
                    </span>
                    <span className="search-spinner" aria-label="searching" />
                  </div>
                );
              }
              return (
                <div
                  key={`search-${e.id}`}
                  className={`t-entry search-result ${e.expanded ? "expanded" : ""}`}
                  onClick={() => setTranscript((prev) =>
                    prev.map((s) => s.role === "search" && s.id === e.id
                      ? { ...s, expanded: !s.expanded } : s))}
                  role="button"
                  tabIndex={0}
                  aria-expanded={e.expanded}
                  onKeyDown={(ev) => {
                    if (ev.key === "Enter" || ev.key === " ") {
                      ev.preventDefault();
                      setTranscript((prev) =>
                        prev.map((s) => s.role === "search" && s.id === e.id
                          ? { ...s, expanded: !s.expanded } : s));
                    }
                  }}
                >
                  <div className="search-result-header">
                    <span className="search-icon" aria-hidden>🔍</span>
                    <span className="search-text">
                      {e.tool === "book_search"
                        ? `Searched ${sourceTitleRef.current || "the book"} for `
                        : "Searched for "}
                      <em>{e.query.slice(0, 60)}</em>
                      <span className="search-count">
                        {" "}· {e.results.length} result{e.results.length === 1 ? "" : "s"}
                      </span>
                    </span>
                    <span className="search-toggle" aria-hidden>
                      {e.expanded ? "▾" : "▸"}
                    </span>
                  </div>
                  {e.expanded && (
                    <div className="search-result-list">
                      {e.results.map((r, ri) => (
                        <div key={ri} className="search-result-item">
                          {r.url ? (
                            <a
                              href={r.url}
                              target="_blank"
                              rel="noopener noreferrer"
                              onClick={(ev) => ev.stopPropagation()}
                            >
                              {r.title || r.url}
                            </a>
                          ) : (
                            // book_search chunk: heading path, no URL
                            // (AVA-38); the score prefix mirrors the RAG
                            // CLI's "Result i (score X.XXX) | heading"
                            // rows (AVA-43).
                            <span className="result-title">
                              {typeof r.score === "number" && (
                                <span className="result-meta">
                                  Result {ri + 1} (score{" "}
                                  {r.score.toFixed(3)}) ·{" "}
                                </span>
                              )}
                              {r.title}
                            </span>
                          )}
                          {r.snippet && (
                            <p className={r.url ? "" : "chunk-text"}>
                              {r.snippet}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              );
            }
            return (
              <div key={`${e.role}-${i}`} className={`t-entry ${e.role}`}>
                <span className="t-who">{e.role === "user" ? "You" : "Avatar"}</span>
                {e.text}
              </div>
            );
          })}
          {interim && (
            <div className="t-entry user interim">
              <span className="t-who">You</span>{interim}…
            </div>
          )}
        </div>
      )}

      {activePanel === "tune" && panelCatalog && (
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
          {books.length > 0 && (
            <label>
              Knowledge Source:{" "}
              <select
                value={source}
                title="Which source chat answers search: the web (web_search) or a selected ingested book (book_search)"
                onChange={(e) => {
                  setSource(e.target.value);
                  remember("knowledge.source", e.target.value);
                }}
              >
                <optgroup label="Web Knowledge">
                  <option value="web">Web search</option>
                </optgroup>
                <optgroup label="RAG Books">
                  {books.map((b) => (
                    <option key={b.slug} value={b.slug}>{b.title}</option>
                  ))}
                </optgroup>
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
