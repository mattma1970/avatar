"""Agent loop: LLM brain for the avatar (chat message -> streamed speech).

The LLM itself is served separately (compose service `llm`: llama.cpp on the
GPU, OpenAI-compatible streaming API — see docker-compose.yml). This module
is only the client: it streams chat-completion deltas and re-chunks them
into SPEAKABLE sentences, so the orchestrator can feed each one into the
existing TTS + NIM + face pipeline as soon as it is complete — the avatar
starts talking while the LLM is still generating.

The IntentClassifier (classifier.py) routes each message: RegexClassifier
(explicit INTENT_CLASSIFIER=regex only, since AVA-39) pre-executes a
search; DecisionModelClassifier (AVA-32, a local d1 decision model) picks
one registered tool and the loop prompts the LLM to use it;
NoToolClassifier routes to no tool when the configured model is unusable.
All drive the same loop.
"""

from .classifier import (
    DecisionModelClassifier,
    ForcedToolClassifier,
    IntentClassifier,
    IntentResult,
    NoToolClassifier,
    RegexClassifier,
    build_intent_classifier,
)
from .llm_client import LLMClient, LLMUnavailable, sentences_from_deltas
from .loop import AgentLoop, AgentOutput
from .trace import AgentTrace

__all__ = [
    "AgentLoop", "AgentOutput", "AgentTrace", "LLMClient", "LLMUnavailable",
    "sentences_from_deltas",
    "DecisionModelClassifier", "ForcedToolClassifier", "IntentClassifier",
    "IntentResult", "NoToolClassifier", "RegexClassifier",
    "build_intent_classifier",
]
