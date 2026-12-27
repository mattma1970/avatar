import assert from "node:assert/strict";
import {
  safeSearchResultUrl,
  upsertSearchActivity,
} from "../src/searchActivity.mjs";

const userEntry = { role: "user", text: "Search the web" };
const started = upsertSearchActivity([userEntry], {
  uttId: "utt-1",
  callId: "call-1",
  status: "searching",
  query: "latest release",
});
assert.equal(started.length, 2);
assert.equal(started[1].role, "search");
assert.equal(started[1].status, "searching");
assert.deepEqual(started[1].results, []);

const htmlLike = '<img src=x onerror="alert(1)">';
const completed = upsertSearchActivity(started, {
  uttId: "utt-1",
  callId: "call-1",
  status: "complete",
  query: "latest release",
  results: [{
    title: htmlLike,
    url: "https://example.test/source",
    snippet: "<script>not executable when rendered as a React text child</script>",
  }],
});
assert.equal(completed.length, 2, "completion updates, not duplicates, the activity");
assert.equal(completed[1].status, "complete");
assert.equal(completed[1].results[0].title, htmlLike);
assert.match(completed[1].results[0].snippet, /^<script>/);
assert.equal(
  safeSearchResultUrl(completed[1].results[0].url),
  "https://example.test/source");
assert.equal(safeSearchResultUrl("javascript:alert(1)"), null);
assert.equal(safeSearchResultUrl("data:text/html,<script>alert(1)</script>"), null);
assert.equal(safeSearchResultUrl("https://user:pass@example.test/"), null);

const bounded = upsertSearchActivity([], {
  uttId: "u".repeat(200),
  callId: "c".repeat(200),
  status: "complete",
  query: "q".repeat(600),
  results: Array.from({ length: 8 }, (_, i) => ({
    title: String(i).repeat(300),
    url: "https://example.test",
    snippet: "s".repeat(1400),
  })),
});
assert.equal(bounded[0].callId.length, 128);
assert.equal(bounded[0].uttId.length, 128);
assert.equal(bounded[0].query.length, 500);
assert.equal(bounded[0].results.length, 5);
assert.equal(bounded[0].results[0].title.length, 240);
assert.equal(bounded[0].results[0].snippet.length, 1200);
console.log("search activity smoke: ok");
