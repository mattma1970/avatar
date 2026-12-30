"""Configuration via environment variables (12-factor: no config files)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # TTS_ENGINE: "auto" | "stub" | "kokoro"
    tts_engine: str = os.getenv("TTS_ENGINE", "auto")
    # Default Kokoro voice pack (overridable per request from the UI; see
    # app/tts/voices.py for the catalog).
    tts_voice: str = os.getenv("TTS_VOICE", "af_heart")
    # FACE_SOURCE: "auto" | "rule" | "a2f"
    face_source: str = os.getenv("FACE_SOURCE", "auto")
    # Path to the compiled Audio2Face-3D bridge binary (see a2f-helper/README.md).
    a2f_bridge_path: str = os.getenv("A2F_BRIDGE_PATH", "")
    # Option A: containerized Audio2Face-3D NIM (gRPC). Proto must be vendored.
    a2f_nim_url: str = os.getenv("A2F_NIM_URL", "")
    a2f_nim_proto: str = os.getenv("A2F_NIM_PROTO", "proto/a2f3d.proto")
    # Per-request expressiveness (see app/facesource/a2f_styles.py): named
    # preset (claire/mark/james) sent on every stream header — empty = send
    # nothing and let the NIM's serving YAML defaults apply. Optional
    # comma-separated key=value overrides merged on top of the preset.
    a2f_style: str = os.getenv("A2F_STYLE", "")
    a2f_face_params: str = os.getenv("A2F_FACE_PARAMS", "")
    # Custom actor storage: dir of <slug>.json files (one per actor saved
    # from the UI tuning panel). Empty = saving disabled. Mounted dir in
    # compose (./custom-styles -> /custom-styles) so actors survive
    # rebuilds and live in the repo.
    a2f_custom_styles_dir: str = os.getenv("A2F_CUSTOM_STYLES_DIR", "")
    # Agent loop (chat): OpenAI-compatible streaming endpoint. The compose
    # stack points this at the local llama.cpp service (GPU, alongside the
    # NIM). Empty = chat disabled (clear error to the client).
    llm_base_url: str = os.getenv("LLM_BASE_URL", "").rstrip("/")
    llm_api_key: str = os.getenv("LLM_API_KEY", "sk-local")
    llm_model: str = os.getenv("LLM_MODEL", "local")
    llm_system_prompt: str = os.getenv("LLM_SYSTEM_PROMPT", (
        "You are the mind of a real-time talking avatar. Your replies are "
        "SPOKEN ALOUD, so keep them short and conversational: one to three "
        "sentences, plain text only - no markdown, no lists, no emojis. "
        "Be warm, direct and a little playful."))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "256"))
    # Per-request thinking mode (chat `thinking: true` or a leading
    # `/thinking` directive) needs output headroom for reasoning tokens
    # plus the spoken answer; only used when enabled.
    llm_thinking_max_tokens: int = int(
        os.getenv("LLM_THINKING_MAX_TOKENS", "1024"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    # Tool-aware turns use deterministic sampling so current-fact requests
    # reliably choose a tool when instructed, without changing plain callers.
    llm_tool_temperature: float = float(os.getenv("LLM_TOOL_TEMPERATURE", "0"))
    # Conversation history kept per session (bounding keeps prompts small).
    llm_history_messages: int = int(os.getenv("LLM_HISTORY_MESSAGES", "16"))
    # Firecrawl Search is disabled when no key is configured; never log it.
    firecrawl_api_key: str = os.getenv("FIRECRAWL_API_KEY", "")
    firecrawl_timeout_s: float = float(os.getenv("FIRECRAWL_TIMEOUT_S", "12"))
    # Tool routing (AVA-32): choose the intent classifier. "decision_model"
    # uses the local d1 decision model at DECISION_MODEL_URL; "regex" uses
    # the deterministic pre-execution classifier.
    intent_classifier: str = os.getenv(
        "INTENT_CLASSIFIER", "decision_model").strip().lower()
    # llama.cpp /v1/systemone endpoint of the d1 decision-model compose
    # service. Empty with INTENT_CLASSIFIER=decision_model falls back to
    # RegexClassifier (with a warning). On any decision-model failure the
    # turn falls back to RegexClassifier.
    decision_model_url: str = os.getenv("DECISION_MODEL_URL", "").rstrip("/")
    decision_model_timeout_s: float = float(
        os.getenv("DECISION_MODEL_TIMEOUT_S", "2"))
    # Book RAG (AVA-35): hybrid retrieval over ingested books. The compose
    # stack runs `qdrant` (vector store) and `ollama` (CPU embeddings);
    # RAG_QDRANT_URL / RAG_EMBED_URL point at them. RAG_EMBED_URL accepts
    # any Ollama endpoint (e.g. a host instance exposed on the network).
    # RAG_DATA_DIR holds per-book ingest artifacts (gitignored ./data).
    rag_qdrant_url: str = os.getenv("RAG_QDRANT_URL", "http://localhost:6333")
    rag_embed_url: str = os.getenv("RAG_EMBED_URL", "http://localhost:11434")
    rag_embed_model: str = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")
    rag_top_k: int = int(os.getenv("RAG_TOP_K", "5"))
    rag_data_dir: str = os.getenv("RAG_DATA_DIR", "./data")
    sample_rate: int = int(os.getenv("SAMPLE_RATE", "24000"))
    face_fps: int = int(os.getenv("FACE_FPS", "30"))
    # If the configured face source fails, fall back to the rule-based source
    # instead of erroring the utterance.
    fallback_on_error: bool = _bool("FALLBACK_ON_ERROR", True)
    # Debug: per-utterance face dumps for offline quality comparison
    # (scripts/face_report.py). Empty = off.
    face_dump_dir: str = os.getenv("FACE_DUMP_DIR", "")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    # Opt-in structured JSON trace for agent turns (AVA-24). Emits raw LLM
    # request/response bodies (including reasoning tokens if the provider
    # sends them) + tool calls/results to the `app.agent.trace` logger.
    # Off by default; routine logs never include conversation bodies.
    agent_trace: bool = _bool("AGENT_TRACE", False)
    # JSONL destination for trace events when AGENT_TRACE=1. Compose mounts
    # host ./logs at /logs. `{timestamp}` is replaced at startup with a UTC
    # stamp (YYYYMMDD-HHMMSS), so each backend run gets its own file instead
    # of appending to/overwriting previous traces.
    agent_trace_file: str = (
        os.getenv("AGENT_TRACE_FILE", "").strip()
        or "/logs/agent-trace-{timestamp}.jsonl")


settings = Settings()
