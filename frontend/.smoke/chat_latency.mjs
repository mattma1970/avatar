import assert from "node:assert/strict";
import { ChatLatencyTracker } from "../src/chatLatency.mjs";

let now = 100;
const timing = new ChatLatencyTracker("utt-1", now, () => now);

now = 240;
assert.equal(timing.markFirstAudibleAudio(), 140);
assert.equal(timing.markFirstAudibleAudio(), 140, "first-audio time is recorded once");
assert.equal(timing.markSegmentStart("progress"), null, "ack is not answer latency");

now = 510;
assert.equal(timing.markSegmentStart("answer"), 410);
assert.equal(timing.markSegmentStart("answer"), null, "first answer start is recorded once");
timing.markWebSearch(73.6);

now = 1_240;
assert.deepEqual(timing.markPlaybackComplete(), {
  utt_id: "utt-1",
  first_audible_audio_ms: 140,
  first_audible_answer_ms: 410,
  playback_complete_ms: 1_140,
  web_search_ms: 74,
});
assert.equal(timing.markPlaybackComplete(), null, "completion is recorded once");

const noSearch = new ChatLatencyTracker("utt-2", 0, () => 400);
noSearch.markFirstAudibleAudio();
assert.deepEqual(noSearch.markPlaybackComplete(), {
  utt_id: "utt-2",
  first_audible_audio_ms: 400,
  first_audible_answer_ms: null,
  playback_complete_ms: 400,
  web_search_ms: null,
});
console.log("chat latency smoke: ok");
