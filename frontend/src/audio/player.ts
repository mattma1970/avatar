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
  /** Bumped on cancel; enqueues/onended from an older generation are ignored. */
  private gen = 0;
  /** Serializes enqueues so concurrent decodeAudioData calls can't race the slot clock. */
  private chain: Promise<void> = Promise.resolve();
  // AVA-31: every source routes through an analyser so the avatar can read
  // the live loudness of exactly what is audible (the conversational head
  // layer's input). Passthrough — the analyser changes nothing audible.
  private analyser: AnalyserNode | null = null;
  private anBuf: Float32Array<ArrayBuffer> | null = null;

  /** Fired once, when the first sentence actually becomes audible. */
  onFirstPlay: (() => void) | null = null;
  /** Fired when all queued sentences have finished playing. */
  onEnded: (() => void) | null = null;

  private ensureCtx(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext();
      // AVA-31: analyser in the graph before any source connects.
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 1024; // ~21 ms window — right size for syllable RMS
      this.analyser.connect(this.ctx.destination);
      this.anBuf = new Float32Array(this.analyser.fftSize);
    }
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
  enqueue(wavBase64: string, _serverDurationMs: number): Promise<void> {
    // Serialize: each sentence must finish claiming its slot before the next
    // one computes its start time, or two concurrent decodes both see an
    // empty timeline and overlap.
    this.chain = this.chain.then(() => this.enqueueOne(wavBase64)).catch(() => {});
    return this.chain;
  }

  private async enqueueOne(wavBase64: string): Promise<void> {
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
    src.connect(this.analyser ?? ctx.destination); // AVA-31: analyser passthrough
    this.pending++;
    this.sources.push(src);

    src.onended = () => {
      if (gen !== this.gen) return; // stale source from a cancelled utterance
      this.pending--;
      if (this.pending === 0 && !this.cancelled && this.onEnded) this.onEnded();
    };

    // Fire onFirstPlay at the moment audio actually starts.
    if (!this.firstPlayFired) {
      this.firstPlayFired = true;
      const delayMs = Math.max(0, (startCtx - ctx.currentTime) * 1000);
      setTimeout(() => {
        if (!this.cancelled && this.onFirstPlay) this.onFirstPlay();
      }, delayMs);
    }

    src.start(startCtx);
  }

  /** Ms since the utterance became audible; -1 if nothing is playing. */
  getUtteranceTimeMs(): number {
    if (!this.ctx || this.utteranceStartCtx < 0) return -1;
    return (this.ctx.currentTime - this.utteranceStartCtx) * 1000;
  }

  /** AVA-31: RMS loudness (0..~1) of what is audible RIGHT NOW — the
   *  conversational head layer's input. 0 when nothing is playing. */
  getLoudness(): number {
    if (!this.ctx || !this.analyser || !this.anBuf) return 0;
    if (this.ctx.state !== "running") return 0;
    this.analyser.getFloatTimeDomainData(this.anBuf);
    let sum = 0;
    for (let i = 0; i < this.anBuf.length; i++) sum += this.anBuf[i] * this.anBuf[i];
    return Math.sqrt(sum / this.anBuf.length);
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
