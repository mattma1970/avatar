export type AudioSegment = "progress" | "answer";

export type ChatLatencySnapshot = {
  utt_id: string;
  first_audible_audio_ms: number | null;
  first_audible_answer_ms: number | null;
  playback_complete_ms: number;
  web_search_ms: number | null;
};

export class ChatLatencyTracker {
  readonly uttId: string;
  readonly webSearchMs: number | null;

  constructor(uttId: string, startedAtMs: number, now?: () => number);
  markFirstAudibleAudio(): number;
  markSegmentStart(segment: AudioSegment): number | null;
  markWebSearch(durationMs: number): void;
  markPlaybackComplete(): ChatLatencySnapshot | null;
}
