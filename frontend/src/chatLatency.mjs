/**
 * Per-chat audible timing accumulator.
 *
 * @typedef {"progress" | "answer"} AudioSegment
 * @typedef {{
 *   utt_id: string,
 *   first_audible_audio_ms: number | null,
 *   first_audible_answer_ms: number | null,
 *   playback_complete_ms: number,
 *   web_search_ms: number | null,
 * }} ChatLatencySnapshot
 */
export class ChatLatencyTracker {
  /**
   * @param {string} uttId
   * @param {number} startedAtMs
   * @param {() => number} now
   */
  constructor(uttId, startedAtMs, now = () => performance.now()) {
    this.uttId = uttId;
    this.startedAtMs = startedAtMs;
    this.now = now;
    this.firstAudibleAudioMs = null;
    this.firstAudibleAnswerMs = null;
    this.playbackCompleteMs = null;
    this.webSearchMs = null;
  }

  /** @returns {number} */
  markFirstAudibleAudio() {
    if (this.firstAudibleAudioMs === null) {
      this.firstAudibleAudioMs = Math.round(this.now() - this.startedAtMs);
    }
    return this.firstAudibleAudioMs;
  }

  /**
   * @param {AudioSegment} segment
   * @returns {number | null}
   */
  markSegmentStart(segment) {
    if (segment !== "answer" || this.firstAudibleAnswerMs !== null) return null;
    this.firstAudibleAnswerMs = Math.round(this.now() - this.startedAtMs);
    return this.firstAudibleAnswerMs;
  }

  /** @param {number} durationMs */
  markWebSearch(durationMs) {
    this.webSearchMs = Math.round(durationMs);
  }

  /** @returns {ChatLatencySnapshot | null} */
  markPlaybackComplete() {
    if (this.playbackCompleteMs !== null || this.firstAudibleAudioMs === null) {
      return null;
    }
    this.playbackCompleteMs = Math.round(this.now() - this.startedAtMs);
    return {
      utt_id: this.uttId,
      first_audible_audio_ms: this.firstAudibleAudioMs,
      first_audible_answer_ms: this.firstAudibleAnswerMs,
      playback_complete_ms: this.playbackCompleteMs,
      web_search_ms: this.webSearchMs,
    };
  }
}
