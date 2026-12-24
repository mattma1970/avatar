/**
 * AvatarSocket — WebSocket client for the avatar backend.
 *
 * Protocol (JSON text frames):
 *   Client -> Server:  {type:"speak", text, utt_id, voice?, style?,
 *                       face_params?, bs_multipliers?} | {type:"cancel"} | {type:"ping"}
 *   Server -> Client:  {type:"begin", utt_id, sample_rate, shapes}
 *                      {type:"sentence", utt_id, index, duration_ms, audio_b64}
 *                      {type:"face", utt_id, frames:[[t_ms, w0..w51], ...]}  (batched)
 *                      {type:"state", state} | {type:"end", utt_id} | {type:"error", message}
 *
 * Face weights `w` are index-aligned to the `shapes` array sent in `begin`
 * (the canonical ARKit 52 list), which keeps frames compact.
 */
export interface ServerEvents {
  onBegin?: (uttId: string, sampleRate: number, shapes: string[]) => void;
  onSentence?: (uttId: string, index: number, durationMs: number, audioB64: string) => void;
  onFace?: (uttId: string, tMs: number, weights: number[]) => void;
  onState?: (state: string) => void;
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
        case "end": this.handlers.onEnd?.(msg.utt_id); break;
        case "error": this.handlers.onError?.(msg.message); break;
      }
    };
  }

  sendSpeak(text: string, opts?: {
    voice?: string; style?: string;
    faceParams?: Record<string, number>;
    bsMultipliers?: Record<string, number>;
  }): string {
    const uttId = (crypto.randomUUID?.() ?? String(Date.now()));
    const payload: Record<string, unknown> = { type: "speak", text, utt_id: uttId };
    if (opts?.voice) payload.voice = opts.voice;
    if (opts?.style) payload.style = opts.style;
    // Tuning-panel overlay: sent only when the user has customized the
    // sliders (dirty). Absent fields clear the overlay server-side.
    if (opts?.faceParams) payload.face_params = opts.faceParams;
    if (opts?.bsMultipliers) payload.bs_multipliers = opts.bsMultipliers;
    this.ws?.send(JSON.stringify(payload));
    return uttId;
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
