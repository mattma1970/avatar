export type SearchStatus = "searching" | "complete" | "error";
export type SearchResult = { title: string; url: string; snippet: string };
export type SearchActivityEntry = {
  role: "search";
  callId: string;
  uttId: string;
  status: SearchStatus;
  query: string;
  results: SearchResult[];
};
export type SearchActivityUpdate = {
  callId: string;
  uttId: string;
  status: SearchStatus;
  query: string;
  results?: SearchResult[];
};
export type TranscriptEntry =
  | { role: "user" | "assistant"; utt?: string; text: string }
  | SearchActivityEntry;

export function upsertSearchActivity(
  entries: TranscriptEntry[],
  update: SearchActivityUpdate,
): TranscriptEntry[];
export function safeSearchResultUrl(value: string): string | null;
