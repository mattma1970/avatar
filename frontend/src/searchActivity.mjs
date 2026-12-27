const MAX_QUERY_LENGTH = 500;
const MAX_RESULTS = 5;

/**
 * Keep streamed search activity small and display-only. Provider content is
 * untrusted; callers render these strings as text and validate links before
 * making them clickable.
 *
 * @typedef {"searching" | "complete" | "error"} SearchStatus
 * @typedef {{title: string, url: string, snippet: string}} SearchResult
 * @typedef {{
 *   role: "search",
 *   callId: string,
 *   uttId: string,
 *   status: SearchStatus,
 *   query: string,
 *   results: SearchResult[],
 * }} SearchActivityEntry
 * @typedef {{
 *   callId: string,
 *   uttId: string,
 *   status: SearchStatus,
 *   query: string,
 *   results?: SearchResult[],
 * }} SearchActivityUpdate
 * @typedef {{role: "user" | "assistant", utt?: string, text: string} | SearchActivityEntry} TranscriptEntry
 */

const boundedString = (value, max) =>
  typeof value === "string" ? value.slice(0, max) : "";

/**
 * Add or replace one activity card by tool-call ID, preserving its transcript
 * position so the native <details> disclosure stays open while it updates.
 *
 * @param {TranscriptEntry[]} entries
 * @param {SearchActivityUpdate} update
 * @returns {TranscriptEntry[]}
 */
export function upsertSearchActivity(entries, update) {
  if (!update || !update.callId ||
      !["searching", "complete", "error"].includes(update.status)) {
    return entries;
  }
  const activity = {
    role: "search",
    callId: boundedString(update.callId, 128),
    uttId: boundedString(update.uttId, 128),
    status: update.status,
    query: boundedString(update.query, MAX_QUERY_LENGTH),
    results: update.status === "complete" && Array.isArray(update.results)
      ? update.results.slice(0, MAX_RESULTS).map((result) => ({
        title: boundedString(result?.title, 240),
        url: boundedString(result?.url, 2048),
        snippet: boundedString(result?.snippet, 1200),
      }))
      : [],
  };
  const existingIndex = entries.findIndex(
    (entry) => entry.role === "search" && entry.callId === activity.callId);
  if (existingIndex < 0) return [...entries, activity];
  return entries.map((entry, index) => index === existingIndex ? activity : entry);
}

/**
 * Only allow standard web links from search results. React escapes the
 * accompanying title/snippet strings when rendering them as children.
 *
 * @param {string} value
 * @returns {string | null}
 */
export function safeSearchResultUrl(value) {
  if (typeof value !== "string" || !value) return null;
  try {
    const url = new URL(value);
    if (!["http:", "https:"].includes(url.protocol) ||
        url.username || url.password) return null;
    return url.href;
  } catch {
    return null;
  }
}
