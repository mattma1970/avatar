export type AgentState = "idle" | "listening" | "thinking" | "speaking";

export const STATE_META: Record<AgentState, { label: string; color: string }> = {
  idle:      { label: "Idle",      color: "#6b7280" },
  listening: { label: "Listening", color: "#3b82f6" },
  thinking:  { label: "Thinking",  color: "#f59e0b" },
  speaking:  { label: "Speaking",  color: "#22c55e" },
};
