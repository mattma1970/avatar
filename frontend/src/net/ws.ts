/**
 * AvatarSocket — WebSocket client for the avatar backend.
 *
 * Protocol (JSON text frames):
 *   Client -> Server:  {type:"speak"|"chat", text, utt_id, voice?, style?,
 *                       face_params?, bs_multipliers?, knowledge_source?} | {type:"cancel"} | {type:"ping"}
 *   Server -> Client:  {type:"begin", utt_id, sample_rate, shapes}
 *                      {type:"sentence", utt_id, index, duration_ms, audio_b64}
 *                      {type:"face", utt_id, frames:[[t_ms, w0..w51], ...]}  (batched)
 *                      {type:"state", state} | {type:"agent_text", utt_id, text}
 *                      {type:"end", utt_id} | {type:"error", message}
 *
 * "chat" routes the text through the avatar's LLM: the reply streams back
 * sentence-by-sentence as ordinary utterance messages (the avatar speaks
 * while the LLM is still generating); each completed sentence also arrives
 * as agent_text for the transcript UI. "speak" says the text verbatim.
 * `knowledge_source` (chat only) selects the turn's knowledge source:
 * "web" (default, also when absent) or an ingested book slug from
 * GET /books — the turn's agent serves book_search bound to that book
 * instead of web_search.
 *
 * Face weights `w` are index-aligned to the `shapes` array sent in `begin`
 * (the canonical ARKit 52 list), which keeps frames compact.
 */
export interface ServerEvents {
  onBegin?: (uttId: string, sampleRate: number, shapes: string[]) => void;
  onSentence?: (uttId: string, index: number, durationMs: number, audioB64: string) => void;
  onFace?: (uttId: string, tMs: number, weights: number[]) => void;
  onState?: (state: string) => void;
  onAgentText?: (uttId: string, text: string) => void;
  onSearch?: (uttId: string, callId: string,
              status: "searching" | "complete" | "error", query: string,
              results: Array<{ title: string; url: string; snippet: string;
                               score?: number }>,
              tool?: string) => void;
  onEnd?: (uttId: string) => void;
  onError?: (message: string) => void;
  onOpen?: () => void;
  onClose?: () => void;
}

export class AvatarSocket {
  private ws: WebSocket | null = null;
  private retry = 0;
  private closedByUser = false;

  constructor(private url: string, private handlers: ServerEvents) {}

  connect(): void {
    this.closedByUser = false;
    const ws = new WebSocket(this.url);
    this.ws = ws;

    ws.onopen = () => {
      this.retry = 0;
      this.handlers.onOpen?.();
    };
    ws.onclose = () => {
      this.handlers.onClose?.();
      if (!this.closedByUser) {
        // Simple backoff reconnect.
        const delay = Math.min(5000, 500 * 2 ** this.retry++);
        setTimeout(() => this.connect(), delay);
      }
    };
    ws.onerror = () => ws.close();
    ws.onmessage = (ev) => {
      let msg: any;
      try { msg = JSON.parse(ev.data); } catch { return; }
      switch (msg.type) {
        case "begin": this.handlers.onBegin?.(msg.utt_id, msg.sample_rate, msg.shapes); break;
        case "sentence": this.handlers.onSentence?.(msg.utt_id, msg.index, msg.duration_ms, msg.audio_b64); break;
        case "face":
          // Batched: [{t_ms, dense 52-vector}, ...] — fanned out to onFace per frame.
          for (const [t_ms, w] of msg.frames as [number, number[]][]) {
            this.handlers.onFace?.(msg.utt_id, t_ms, w);
          }
          break;
        case "state": this.handlers.onState?.(msg.state); break;
        case "agent_text": this.handlers.onAgentText?.(msg.utt_id, msg.text); break;
        case "agent_search":
          this.handlers.onSearch?.(
            msg.utt_id ?? "",
            msg.call_id ?? "",
            msg.status ?? "searching",
            msg.query ?? "",
            Array.isArray(msg.results) ? msg.results : [],
            msg.tool ?? "",
          );
          break;
        case "end": this.handlers.onEnd?.(msg.utt_id); break;
        case "error": this.handlers.onError?.(msg.message); break;
      }
    };
  }

  private sendUtterance(type: "speak" | "chat", text: string,
                        opts?: {
                          voice?: string; style?: string;
                          faceParams?: Record<string, number>;
                          bsMultipliers?: Record<string, number>;
                          knowledgeSource?: string;
                        }): string {
    const uttId = (crypto.randomUUID?.() ?? String(Date.now()));
    const payload: Record<string, unknown> = { type, text, utt_id: uttId };
    if (opts?.voice) payload.voice = opts.voice;
    if (opts?.style) payload.style = opts.style;
    // Knowledge-source selection (chat only): "web" or a book slug from
    // GET /books — the server binds the turn's retrieval tool to it
    // (book_search replaces web_search for a book).
    if (opts?.knowledgeSource) payload.knowledge_source = opts.knowledgeSource;
    // Tuning-panel overlay: sent only when the user has customized the
    // sliders (dirty). Absent fields clear the overlay server-side.
    if (opts?.faceParams) payload.face_params = opts.faceParams;
    if (opts?.bsMultipliers) payload.bs_multipliers = opts.bsMultipliers;
    this.ws?.send(JSON.stringify(payload));
    return uttId;
  }

  /** Say the text verbatim (testing / A-B). */
  sendSpeak(text: string, opts?: {
    voice?: string; style?: string;
    faceParams?: Record<string, number>;
    bsMultipliers?: Record<string, number>;
  }): string {
    return this.sendUtterance("speak", text, opts);
  }

  /** Ask the avatar's LLM; the reply streams back as utterance messages. */
  sendChat(text: string, opts?: {
    voice?: string; style?: string;
    faceParams?: Record<string, number>;
    bsMultipliers?: Record<string, number>;
    knowledgeSource?: string;
  }): string {
    return this.sendUtterance("chat", text, opts);
  }

  sendCancel(): void {
    this.ws?.send(JSON.stringify({ type: "cancel" }));
  }

  close(): void {
    this.closedByUser = true;
    this.ws?.close();
  }
}

/** Default WS URL: env override, else same-host /ws (nginx proxy in prod, Vite proxy in dev). */
export function defaultWsUrl(): string {
  const env = import.meta.env.VITE_WS_URL as string | undefined;
  if (env) return env;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${location.host}/ws`;
}
