/**
 * UtterancePlayer — the audio clock master.
 *
 * Receives base64-encoded WAV sentence chunks, decodes them, and schedules
 * them sequentially on the Web Audio clock. Exposes the utterance clock
 * (ms since the first sentence became audible) so face frames can be applied
 * against the same timeline audio is playing on. This is what keeps lip-sync
 * locked regardless of network jitter.
 */
export class UtterancePlayer {
  private ctx: AudioContext | null = null;
  private sources: AudioBufferSourceNode[] = [];
  private nextSlotMs = 0;
  private utteranceStartCtx = -1;
  private firstPlayFired = false;
  private pending = 0;
  private cancelled = false;
  private streamEnded = false;
  private endFired = false;
  /** Bumped on cancel; enqueues/onended from an older generation are ignored. */
  private gen = 0;
  /** Serializes enqueues so concurrent decodeAudioData calls can't race the slot clock. */
  private chain: Promise<void> = Promise.resolve();

  /** Fired once, when the first sentence actually becomes audible. */
  onFirstPlay: (() => void) | null = null;
  /** Fired when a tagged progress/answer audio segment actually starts. */
  onSegmentStart: ((segment: "progress" | "answer") => void) | null = null;
  /** Fired after the server ended the stream and queued audio has finished. */
  onEnded: (() => void) | null = null;

  private ensureCtx(): AudioContext {
    if (!this.ctx) this.ctx = new AudioContext();
    if (this.ctx.state === "suspended") void this.ctx.resume();
    return this.ctx;
  }

  /** Call from a user gesture (e.g. Send click) to unlock audio. */
  unlock(): void {
    this.ensureCtx();
  }

  get isActive(): boolean {
    return this.utteranceStartCtx >= 0;
  }

  /**
   * Enqueue one sentence. `wavBytes` is a full WAV file (16-bit PCM mono).
   * Scheduling: first sentence starts at ctx.currentTime + LEAD; subsequent
   * sentences start after the previous one ends.
   */
  enqueue(wavBase64: string, _serverDurationMs: number,
          segment: "progress" | "answer" = "answer"): Promise<void> {
    // Serialize: each sentence must finish claiming its slot before the next
    // one computes its start time, or two concurrent decodes both see an
    // empty timeline and overlap.
    this.chain = this.chain
      .then(() => this.enqueueOne(wavBase64, segment))
      .catch(() => {});
    return this.chain;
  }

  private async enqueueOne(wavBase64: string,
                           segment: "progress" | "answer"): Promise<void> {
    const gen = this.gen;
    const ctx = this.ensureCtx();
    const bytes = base64ToArrayBuffer(wavBase64);
    const buffer = await ctx.decodeAudioData(bytes);
    if (gen !== this.gen) return; // cancelled while decoding

    const LEAD = 0.15; // scheduling headroom
    let startCtx: number;
    if (this.utteranceStartCtx < 0) {
      this.utteranceStartCtx = ctx.currentTime + LEAD;
      startCtx = this.utteranceStartCtx;
    } else {
      startCtx = this.utteranceStartCtx + this.nextSlotMs / 1000;
    }
    this.nextSlotMs += buffer.duration * 1000;

    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(ctx.destination);
    this.pending++;
    this.sources.push(src);

    src.onended = () => {
      if (gen !== this.gen) return; // stale source from a cancelled utterance
      this.pending--;
      this.maybeFireEnded();
    };

    // Fire onFirstPlay at the moment audio actually starts.
    if (!this.firstPlayFired) {
      this.firstPlayFired = true;
      const delayMs = Math.max(0, (startCtx - ctx.currentTime) * 1000);
      setTimeout(() => {
        if (gen === this.gen && !this.cancelled && this.onFirstPlay) this.onFirstPlay();
      }, delayMs);
    }
    const segmentDelayMs = Math.max(0, (startCtx - ctx.currentTime) * 1000);
    setTimeout(() => {
      if (gen === this.gen && !this.cancelled) this.onSegmentStart?.(segment);
    }, segmentDelayMs);

    src.start(startCtx);
  }

  /** Mark the server's end event; onEnded then means the final audio finished. */
  finish(): void {
    this.streamEnded = true;
    void this.chain.then(() => this.maybeFireEnded());
  }

  private maybeFireEnded(): void {
    if (!this.streamEnded || this.pending !== 0 || this.endFired || this.cancelled) return;
    this.endFired = true;
    this.onEnded?.();
  }

  /** Ms since the utterance became audible; -1 if nothing is playing. */
  getUtteranceTimeMs(): number {
    if (!this.ctx || this.utteranceStartCtx < 0) return -1;
    return (this.ctx.currentTime - this.utteranceStartCtx) * 1000;
  }

  /** Barge-in: stop everything and reset the clock. */
  cancel(): void {
    this.cancelled = true;
    this.gen++;
    for (const src of this.sources) {
      try { src.stop(); } catch { /* already stopped */ }
      src.disconnect();
    }
    this.sources = [];
    this.pending = 0;
    this.nextSlotMs = 0;
    this.utteranceStartCtx = -1;
    this.firstPlayFired = false;
    this.streamEnded = false;
    this.endFired = false;
    this.cancelled = false; // re-arm for the next utterance
  }

  dispose(): void {
    this.cancel();
    if (this.ctx) void this.ctx.close();
    this.ctx = null;
  }
}

function base64ToArrayBuffer(b64: string): ArrayBuffer {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}
