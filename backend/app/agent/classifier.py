"""Intent classification: routes user messages to tools or direct answer.

The model is a REASONER and SYNTHESIZER, not a knowledge source. ALL
factual questions require external data (web search now, RAG later).
The classifier's job is to route: exempt categories go straight to the
model; everything else needs a tool first.

Three implementations share one interface (AVA-32, AVA-39):
- RegexClassifier: deterministic pattern matching. Since AVA-39 it runs
  ONLY when explicitly configured (``INTENT_CLASSIFIER=regex``) — it is
  no longer a silent safety net. It extracts a search query and the
  agent loop pre-executes the search before the LLM call.
- DecisionModelClassifier: a small d1 decision model (llama.cpp
  ``/v1/systemone``) picks ONE tool from the registered catalog — or
  none. The chosen tool becomes a prompt hint ("Use the '<tool>' to
  answer the following question.") prefixed onto the user's message;
  the LLM then invokes the tool itself via function calling.
- NoToolClassifier: routes every turn to NO tool — returned when the
  configured decision model is unusable at build time (AVA-39).

Future extensions (the IntentResult fields exist for these):
- confidence thresholds: the decision model returns probabilities; the
  agent loop can threshold (e.g., "search only if P(tool) > 0.6")
- richer intents: a decision model can produce new categories (weather,
  stock_price, news, ...) without changing this interface
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import httpx

from .tools import ToolRegistry

log = logging.getLogger(__name__)


# ---- the intent vocabulary (open-ended — not an enum) -----------------------
#
# The regex classifier produces these today. A decision model can produce
# richer categories (weather, stock_price, biography, etc.) without
# changing the interface — the agent loop keys off needs_search and
# suggested_tool, not off the intent string itself.

INTENT_EXEMPT = "exempt"  # catch-all for no-search categories
INTENT_SMALL_TALK = "smalltalk"
INTENT_INTROSPECTION = "introspection"
INTENT_CREATIVE = "creative"
INTENT_MATH = "math"
INTENT_META = "meta_conversation"
INTENT_OPINION = "opinion"

INTENT_EXPLICIT_SEARCH = "explicit_search"
INTENT_FACTUAL = "factual"  # default → search

# Future intents (a decision model would produce these):
#   weather, stock_price, news, biography, definition, technical,
#   spatial, temporal, comparison, how_it_works, ...


@dataclass(frozen=True)
class IntentResult:
    """What the classifier decided about a user message."""

    # The broad intent category (open string — future classifiers can
    # add new categories without changing this interface).
    intent: str

    # Whether external data is needed before answering.
    needs_search: bool

    # The search query to use (None if no search needed). Only the regex
    # classifier extracts a query; the decision model leaves it None —
    # the LLM writes the tool arguments from the prompt + tool schema.
    search_query: Optional[str] = None

    # Which registered tool to use (e.g., "web_search", "rag_lookup",
    # "weather_api"). None = no tool / let the model decide.
    suggested_tool: Optional[str] = None

    # A routing instruction prefixed onto the user's message for this
    # turn (e.g., "Use the 'web_search' to answer the following
    # question."). None = no prefix. When set, the agent loop does NOT
    # pre-execute the tool — the LLM invokes it via function calling.
    prompt_hint: Optional[str] = None

    # Confidence from a decision model (0.0–1.0). The regex classifier
    # always returns 1.0 (deterministic).
    confidence: float = 1.0

    # True when the classifier judged the message a follow-up referring
    # back to earlier conversation. The agent loop uses this to rewrite
    # the query into a standalone one before forcing a tool call.
    is_follow_up: bool = False

    # Which classifier produced this result ("decision_model",
    # "decision_model_unavailable", "" for regex/plain doubles) —
    # surfaced in the agent trace so failure routing is observable
    # (AVA-24).
    source: str = ""


def _unavailable_result() -> IntentResult:
    """AVA-39 failure policy: route this turn to NO tool — the main LLM
    answers directly from conversation context. RegexClassifier is NOT
    invoked; it runs only when explicitly configured."""
    return IntentResult(
        intent=INTENT_EXEMPT,
        needs_search=False,
        source="decision_model_unavailable")


# ---- the abstract interface -------------------------------------------------

class IntentClassifier(ABC):
    """Decides intent for a user message.

    Implementations:
    - RegexClassifier: deterministic pattern matching (only when
      explicitly configured — AVA-39)
    - DecisionModelClassifier: a small d1 decision model (AVA-32)
    - NoToolClassifier: always routes to no tool (AVA-39)

    The agent loop is agnostic to the implementation — it only reads
    IntentResult fields and routes accordingly.

    The golden prompt suite lives at
    ``backend/tests/golden/intent_prompts.json`` and is executed by
    ``backend/tests/test_intent_golden.py``. Add prompts there before
    changing routing behavior.

    ``supports_tool_routing`` tells the golden suite whether this
    classifier implements intent-specific tool routing (populating
    ``suggested_tool`` with registered tool names and a ``prompt_hint``
    such as "Use the 'weather_tool' to answer the following question").
    The regex classifier only routes to web_search today; the decision
    model routes across the whole registered catalog.
    """

    supports_tool_routing: bool = False

    @abstractmethod
    async def classify(self, text: str, messages: list[dict]) -> IntentResult:
        """Analyze a user message and return the routing decision.

        Async because implementations may call a remote decision model;
        the agent loop awaits this inside its streamed turn.

        Args:
            text: The user's message text.
            messages: The full conversation context (for follow-up
                detection — a "summarize that" after a search should not
                re-search).

        Returns:
            IntentResult with the routing decision.
        """
        ...


# ---- the regex implementation ------------------------------------------------

class RegexClassifier(IntentClassifier):
    """Deterministic pattern-based classifier.

    Philosophy: the model is a reasoner, not a knowledge source.
    Only the six exempt categories below are answered without search.
    Everything else searches.

    The exempt categories are small, specific, and pattern-matchable —
    while the "search" category is just "everything else." No judgment
    calls, no calibration, no "the model might know this."
    """

    # Small-talk building blocks. Every small-talk rule is anchored to the
    # whole utterance: "Hi, what's the capital of France?" is a factual
    # question, not small talk. (AVA-23 golden suite)
    _GREETING = (
        r"(?:hi|hello|hey|yo|howdy|good\s+(?:morning|afternoon|evening))"
        r"(?:\s*,?\s+there)?"
    )
    # Conversational check-ins with optional continuations:
    # "how are you doing today?", "how's it going?", "how you doing?",
    # "how have you been?", "how's your day going?".
    _CHECKIN = (
        r"(?:and\s+)?(?:"
        r"how\s+(?:are|r)\s+you\b"
        r"(?:\s+(?:doing|going|today|tonight|feeling|holding\s+up))*"
        r"|how\s+you\b(?:\s+(?:doing|doin[g']?|going|been|today|tonight))*"
        r"|how\s+(?:are|r)\s+things(?:\s+going)?(?:\s+(?:today|now))?"
        r"|how(?:['’]s|\s+is)\s+it\s+going(?:\s+(?:today|tonight|now))?"
        r"|how(?:['’]s|\s+is)\s+(?:your\s+day|everything|life|things)"
        r"(?:\s+going)?(?:\s+(?:today|tonight|now|with\s+you))?"
        r"|how(?:\s+have|['’]ve)\s+you\s+been(?:\s+(?:lately|today|recently))?"
        r"|how\s+do\s+you\s+do"
        r"|what(?:['’]s|\s+is)\s+up(?:,?\s+(?:with\s+you|man|buddy|friend))?"
        r"|what(?:['’]s|\s+is)\s+new"
        r"|sup"
        r"|(?:how\s+about|what\s+about|and)\s+you"
        r")"
    )
    # User's own state: "I'm fine", "Good thanks", "Not bad", "Doing well".
    _STATE = (
        r"(?:i(?:['’]m|\s+am)\s+)?"
        r"(?:good|fine|great|well|okay|ok|alright|all\s+right|"
        r"not\s+bad|pretty\s+good|doing\s+(?:well|good|fine|great))"
        r"(?:\s*,?\s*(?:thanks|thank\s+you))?"
    )

    # Each entry: (intent_name, compiled_regex)
    # The regex matches → this category is exempt (no search needed).
    _EXEMPT_RULES: list[tuple[str, str]] = [
        (
            INTENT_SMALL_TALK,
            r"^" + _GREETING + r"[\s!.,?]*$",
        ),
        (
            INTENT_SMALL_TALK,
            r"^" + _CHECKIN + r"[\s!.,?]*$",
        ),
        (
            INTENT_SMALL_TALK,
            # Greeting + check-in: "Hi, how are you doing today?",
            # "Hi how are you going today", "Hey there, how's it going?".
            r"^" + _GREETING + r"[\s,!.;:…-]+" + _CHECKIN + r"[\s!.,?]*$",
        ),
        (
            INTENT_SMALL_TALK,
            r"^" + _STATE + r"[\s!.,?]*$",
        ),
        (
            INTENT_SMALL_TALK,
            # State + check-in: "Good, how are you?", "I'm fine, how are you?",
            # "Fine thanks, and you?".
            r"^" + _STATE + r"[\s,!.;:…-]+" + _CHECKIN + r"[\s!.,?]*$",
        ),
        (
            INTENT_SMALL_TALK,
            r"^(?:"
            r"(?:thanks|thank\s+you)"
            r"(?:[, ]+(?:that(?:['’]s|\s+was|\s+is)\s+)?"
            r"(?:helpful|great|useful|so\s+much|a\s+lot|for\s+(?:that|the\s+help)))?"
            r"|(?:that(?:['’]s|\s+is)\s+)?(?:great|awesome|cool|perfect|good|nice)"
            r"(?:[, ]+(?:thanks|thank\s+you))?"
            r"|ok(?:ay)?|alright|fine|sure|got\s+it|sounds\s+good"
            r"|goodbye|bye(?:-bye)?|see\s+you(?:\s+later)?|"
            r"talk\s+to\s+you\s+later|later"
            r"|nice\s+to\s+meet\s+you"
            r")[\s!.,?]*$",
        ),
        (
            INTENT_INTROSPECTION,
            r"\b(?:what\s+can\s+you|who\s+are\s+you|what.s\s+your\s+name|"
            r"how\s+do\s+you\s+work|what\s+are\s+you|"
            r"tell\s+me\s+about\s+yourself|your\s+capabilit|"
            r"what\s+do\s+you\s+do|how\s+were\s+you\s+made|"
            r"what\s+model\s+are\s+you|are\s+you\s+(?:an?\s+)?"
            r"(?:ai|robot|avatar|human)|"
            r"can\s+you\s+search(?!\s+for\b)|"
            r"do\s+you\s+have\s+(?:access\s+to\s+)?(?:a|an|any)?\s*"
            r"(?:(?:web\s*)?search(?:\s+tool)?"
            r"(?:\s+(?:the\s+(?:web|internet)|online))?|"
            r"tool|internet|brows(?:e|ing))|"
            r"are\s+you\s+(?:able\s+to\s+search|"
            r"connected\s+to\s+the\s+(?:web|internet))|"
            r"can\s+you\s+(?:browse|look\s+things\s+up)|"
            r"can\s+you\s+(?:use|access)\s+(?:a|the|any)?\s*"
            r"(?:web\s*search|search|tool|internet)|"
            r"what\s+tools\s+do\s+you\s+have|"
            r"what.s\s+your\s+(?:voice|face))\b",
        ),
        (
            INTENT_CREATIVE,
            r"\b(?:tell\s+me\s+(?:a|another|one)?\s*(?:\w+\s+){0,3}"
            r"(?:story|tale|joke|poem|limerick|haiku|rhyme|rap)|"
            r"write\s+a|make\s+a\s+joke|sing\s+a|"
            r"compose|write\s+me|create\s+a|"
            r"be\s+creative|use\s+your\s+imagination|"
            r"make\s+something\s+up|"
            r"invent\s+a|pretend\s+you.re|roleplay)\b",
        ),
        (
            INTENT_MATH,
            # NB: the digit class MUST NOT contain \s — backtracking would
            # let it match just the space after "What is" on any question.
            r"^(?:(?:can\s+you\s+)?what(?:'s|\s+is|\s+are)|"
            r"(?:can\s+you\s+)?calculate|"
            r"(?:can\s+you\s+)?compute|"
            r"(?:can\s+you\s+)?solve|"
            r"how\s+(?:much|many)\s+is)\s*"
            r"[\d+\-*/().^%=]",
        ),
        (
            INTENT_MATH,  # bare arithmetic: "42 * 17" or "3.14 = ?"
            r"^[\d+\-*/().^%=\s]+\s*[?]?\s*$",
        ),
        (
            INTENT_MATH,  # logic puzzles
            r"\b(?:if\s+all|if.*then\s+.*(?:is|are)|logic\s+puzzle|"
            r"syllogism|true\s+or\s+false|riddle)\b",
        ),
        (
            INTENT_META,
            r"\b(?:repeat\s+(?:that|it)|say\s+(?:that|it)\s+again|"
            r"what\s+did\s+you\s+(?:say|mean|find)|tell\s+me\s+more|"
            r"say\s+more|elaborate|go\s+on|continue|"
            r"summarize|key\s+points|"
            r"what\s+were\s+the\s+(?:main|key|top)|"
            r"what\s+about\s+the\s+(?:first|second|third|next|other|last)|"
            r"can\s+you\s+explain\s+that)\b",
        ),
        (
            INTENT_OPINION,
            r"\b(?:do\s+you\s+like|your\s+favorite|"
            r"what\s+do\s+you\s+think\s+about)\b",
        ),
    ]

    _EXEMPT_COMPILED = [
        (name, re.compile(pattern, re.IGNORECASE))
        for name, pattern in _EXEMPT_RULES
    ]

    # Explicit search commands: "search for X", "look up Y"
    _EXPLICIT_SEARCH_RE = re.compile(
        r"\b(?:search\s+(?:the\s+)?(?:web|internet|online)|"
        r"web\s+search|search\s+for|look\s+up)\b",
        re.IGNORECASE,
    )

    # Explicit negation: "don't search the web, explain..." — respect the
    # user's instruction and answer without forcing a search.
    _NO_SEARCH_RE = re.compile(
        r"\b(?:don['’]t|do\s+not|no\s+need\s+to|without)\s+(?:web\s+)?"
        r"(?:search(?:ing)?|look(?:ing)?\s+(?:it\s+)?up|brows(?:e|ing))"
        r"|\bno\s+(?:web\s+)?search\b",
        re.IGNORECASE,
    )

    # Capability questions mentioning search ("Do you have access to
    # search the web?", "Can you browse the web?") are introspection,
    # not commands to search. Checked before explicit-search patterns.
    _CAPABILITY_SEARCH_RE = re.compile(
        r"^(?:"
        r"do\s+you\s+have\s+(?:access\s+to\s+)?(?:a|an|any)?\s*"
        r"(?:(?:web\s*)?search(?:\s+tool)?"
        r"(?:\s+(?:the\s+(?:web|internet)|online))?|"
        r"tool|internet|brows(?:e|ing))"
        r"|can\s+you\s+search(?:\s+(?:the\s+(?:web|internet)|online))?"
        r"|can\s+you\s+browse(?:\s+the\s+(?:web|internet))?"
        r"|can\s+you\s+(?:use|access)\s+(?:a|the|any)?\s*"
        r"(?:web\s*search|search|tool|internet)"
        r"|are\s+you\s+(?:able\s+to\s+search|"
        r"connected\s+to\s+the\s+(?:web|internet))"
        r"|can\s+you\s+look\s+things\s+up"
        r")\s*[?.!]*$",
        re.IGNORECASE,
    )

    # Conversational follow-ups referring to the previous answer / search
    # results. Only applied when the conversation already contains an
    # assistant answer, so "Why?" on turn one still can't bypass the
    # factual-search default. The model answers these from conversation
    # context (the orchestrator carries compact reference notes for the
    # most recent search) instead of forcing a redundant search.
    _FOLLOWUP_RULES: list[str] = [
        r"\b(?:what\s+else\s+(?:did\s+(?:you|the\s+search)\s+find|"
        r"can\s+you\s+tell\s+me|do\s+you\s+know)|what\s+else\s*[?.!]*$)",
        r"\b(?:why\s+is\s+that|why\s+not|how\s+so|how\s+come|"
        r"what\s+does\s+(?:that|this|it)\s+mean|what\s+do\s+you\s+mean|"
        r"how\s+do\s+you\s+know|how\s+did\s+you\s+(?:find|know)|"
        r"are\s+you\s+sure|is\s+that\s+(?:true|right|correct))",
        r"\b(?:where\s+did\s+you\s+(?:get|find)\s+(?:that|this|it)|"
        r"what(?:'s|\s+is|\s+are)\s+(?:your\s+sources?|the\s+sources?)|"
        r"can\s+you\s+cite|cite\s+(?:your\s+)?sources?)\b",
        r"\b(?:what\s+about\s+the\s+(?:first|second|third|next|other|last)\s+"
        r"(?:one|result|option|item)|"
        r"(?:tell|show)\s+me\s+(?:about\s+)?the\s+"
        r"(?:first|second|third|next|other|last)\s+(?:one|result|option|item)|"
        r"what\s+was\s+the\s+(?:first|second|third|next|other|last)\s+"
        r"(?:one|result|option|item))\b",
        r"\b(?:tell\s+me\s+about\s+(?:that|this|it)|"
        r"more\s+details?|give\s+me\s+(?:more\s+)?details?|"
        r"explain\s+more|explain\s+(?:that|it|this)\s+"
        r"(?:more|further|simply|in\s+simple\s+terms)|"
        r"go\s+deeper|in\s+simple\s+terms|in\s+plain\s+english|"
        r"rephrase|say\s+(?:it|that)\s+differently|"
        r"what(?:'s|\s+is)\s+the\s+takeaway|"
        r"can\s+you\s+give\s+(?:me\s+)?an?\s+example|for\s+example)\b",
        r"^(?:why|really|are\s+you\s+sure|even\s+so)\s*[?.!]*$",
    ]
    _FOLLOWUP_COMPILED = [
        re.compile(pattern, re.IGNORECASE)
        for pattern in _FOLLOWUP_RULES
    ]

    async def classify(self, text: str, messages: list[dict]) -> IntentResult:
        t = text.strip()
        if not t:
            return IntentResult(
                intent=INTENT_SMALL_TALK, needs_search=False)

        # 0. User explicitly said not to search
        if self._NO_SEARCH_RE.search(t):
            return IntentResult(intent=INTENT_META, needs_search=False)

        # 1. Search capability questions are introspection
        if self._CAPABILITY_SEARCH_RE.search(t):
            return IntentResult(intent=INTENT_INTROSPECTION, needs_search=False)

        # 2. Explicit search commands always search
        if self._EXPLICIT_SEARCH_RE.search(t):
            query = self._extract_search_query(t)
            return IntentResult(
                intent=INTENT_EXPLICIT_SEARCH,
                needs_search=True,
                search_query=query,
                suggested_tool="web_search",
            )

        # 3. Follow-up questions about the prior answer / search results
        # ("what else did you find?", "why is that?", "where did you get
        # that?"). Only when there is a prior assistant answer in the
        # conversation — conversation-aware meta-conversation exemption.
        has_prior_answer = any(
            m.get("role") == "assistant"
            and isinstance(m.get("content"), str)
            and m.get("content").strip()
            for m in messages
        )
        if has_prior_answer:
            for regex in self._FOLLOWUP_COMPILED:
                if regex.search(t):
                    return IntentResult(
                        intent=INTENT_META, needs_search=False)

        # 4. Exempt categories (the six no-search categories)
        for name, regex in self._EXEMPT_COMPILED:
            if regex.search(t):
                return IntentResult(
                    intent=name, needs_search=False)

        # 5. Everything else is a factual question → search
        query = self._clean_search_query(t)
        return IntentResult(
            intent=INTENT_FACTUAL,
            needs_search=True,
            search_query=query,
            suggested_tool="web_search",
        )

    @staticmethod
    def _extract_search_query(text: str) -> str:
        """Extract the query from an explicit search command."""
        t = text.strip()
        # Strip politeness/question prefixes ("Can you search for X?")
        t = re.sub(
            r"^(?:hey|ok(?:ay)?|please|could\s+you|can\s+you|would\s+you)\s+",
            "", t, flags=re.IGNORECASE).strip()
        # Remove "search for", "look up", etc.
        t = re.sub(
            r"\b(?:search\s+(?:the\s+)?(?:web|internet|online)\s+for\s*|"
            r"search\s+(?:the\s+)?(?:web|internet|online)\s*|"
            r"search\s+for\s*|web\s+search(?:\s+for)?\s*|look\s+up\s*)",
            "", t, flags=re.IGNORECASE).strip()
        # Remove trailing "and tell me..." clauses
        t = re.sub(
            r"\s+(?:and|then)\s+(?:tell\s+me|summari[sz]e|give\s+me|"
            r"report|explain)\b.*$",
            "", t, flags=re.IGNORECASE | re.DOTALL)
        return t.strip(" \t\r\n:,-.!?\"'")[:500]

    @staticmethod
    def _clean_search_query(text: str) -> str:
        """Strip common question prefixes for a cleaner search query."""
        q = text.strip()
        q = re.sub(
            r"^(?:hey|ok(?:ay)?|so|um|uh|please|could\s+you|can\s+you|"
            r"would\s+you|tell\s+me|"
            r"what(?:'s|\s+is|\s+are)|"
            r"who(?:'s|\s+is|\s+are)|"
            r"when(?:'s|\s+was|\s+were|\s+is|\s+did|\s+does|\s+do)|"
            r"where(?:'s|\s+is|\s+are|\s+was|\s+were)|"
            r"why(?:'s|\s+is|\s+are)|"
            r"how(?:'s|\s+is|\s+are|\s+does|\s+did|\s+do|\s+can))\s*",
            "", q, flags=re.IGNORECASE).strip()
        q = q.rstrip("?.! ").strip()
        return q[:500] if q else text.strip()[:500]


# ---- the decision-model implementation ---------------------------------------

class DecisionModelClassifier(IntentClassifier):
    """Tool routing via a local d1 decision model (AVA-32).

    Each turn asks the model typed questions in ONE forward pass
    (llama.cpp ``/v1/systemone``):

    1. ``follow_up`` (noul): does the message point back at the previous
       answer ("why is that?", "summarize that")?
    2. ``new_info`` (noul): does it ask for facts/numbers/data the
       conversation does NOT already contain? A message can be BOTH a
       follow-up and a request for new data ("how has that share price
       performed over the last two months?" after a price answer) —
       new data always wins the tool (AVA-32: the gate alone let the
       chat model invent a 2-month trajectory from memory).
    3. ``tool`` (choice): which registered tool is needed, or ``none``?
       The choice list is derived live from the ``ToolRegistry``, so
       registering a new tool adds a candidate without code changes
       here. Each option's criteria description IS the tool's registry
       description — write tool descriptions as "when this tool is
       needed".

    Routing: no tool only when the message reads as a follow-up AND
    asks for nothing new; otherwise the tool choice stands.

    A tool choice becomes ``suggested_tool`` + a ``prompt_hint`` ("Use
    the '<tool>' to answer the following question.") that the agent loop
    prefixes onto the user's message; the chat LLM then invokes the tool
    itself through normal function calling. No pre-execution: the tool
    catalog will grow past web_search, and writing executable arguments
    is the LLM's job, not the classifier's.

    Model-agnostic: any d1 GGUF served by llama.cpp works (d1-omni-600M
    and d1-3B were both evaluated on the golden set — see the AVA-32
    eval comment); pick via ``DECISION_MODEL_HF_REPO`` in compose.

    Failure policy (AVA-39): unreachable, timed-out, non-200, malformed,
    or out-of-catalog decisions log a warning and route the turn to NO
    TOOL (``source="decision_model_unavailable"``) — the main LLM
    answers directly from conversation context. RegexClassifier is no
    longer the safety net; the next turn tries this model again.
    """

    supports_tool_routing = True

    NO_TOOL = "none"

    # A follow-up gate at/above this probability routes the turn to a
    # direct answer (intent meta_conversation) unless the message also
    # asks for NEW data (see NEW_INFORMATION_THRESHOLD). 0.5 = majority
    # semantics; tuned on the 137-prompt golden set (higher loses real
    # follow-ups that sit at 0.5-0.6, lower starts gating standalone
    # questions).
    FOLLOW_UP_THRESHOLD = 0.5

    # A request for NEW data at/above this probability overrides the
    # follow-up gate: "how has that share price performed over the last
    # two months?" after a price answer is BOTH a follow-up and a
    # new-data request — the tool must run (live bug: the gate alone
    # let the chat model invent a two-month trajectory from memory).
    # 0.7 tuned on the golden set: genuinely-new-data follow-ups score
    # 0.9+, borderline "more details"-style turns sit at 0.5-0.65.
    NEW_INFORMATION_THRESHOLD = 0.7

    _HINT_TEMPLATE = "Use the '{tool}' to answer the following question."

    # The routing policy for the tool choice (tuned on the golden set —
    # see tests/golden/intent_prompts.json and the AVA-32 eval comment).
    _QUESTION_INSTRUCTIONS = (
        "Which tool must the assistant use before answering the final "
        "user message? The assistant is a reasoner, not a knowledge "
        "source: it never states facts, numbers, names, or dates from "
        "memory, so every question about the world needs a tool. Only "
        "these need no tool: greetings and small talk, questions about "
        "the assistant itself or its tools, creative requests, math or "
        "logic problems, requests for the assistant's opinion, and "
        "follow-ups about the current conversation (a follow-up asking "
        "a NEW factual question still needs a tool). If the user says "
        "not to search, use no tool."
    )

    # Relatedness gate, evaluated in the same forward pass. Canonical
    # noul polarity: the probability IS P(follow-up). Tuned on
    # d1-3B (the compose default); d1-omni-600M answers this phrasing
    # with inverted polarity and needs the "stands alone" variant —
    # see the AVA-32 eval comment before swapping models.
    _FOLLOW_UP_INSTRUCTIONS = (
        "Is the final user message a follow-up that refers back to the "
        "assistant's previous answer or to information already discussed "
        "in this conversation - e.g. 'why is that?', 'summarize that', "
        "'what else did you find?', 'what are your sources?', 'what "
        "about the second one?', 'explain that simply'? Answer no for "
        "any complete new question, request, or command - including "
        "everyday questions that mention nothing from earlier, "
        "instructions to search and then summarize what will be found, "
        "a new question about the same topic as the previous answer "
        "(e.g. 'What is the capital of France?' then 'What is the "
        "population of Paris?'), and any message when the conversation "
        "has no previous answer at all. When there is no earlier "
        "conversation, the answer must be no."
    )

    # New-data gate, evaluated in the same forward pass as the follow-up
    # gate: high probability = the message asks for facts/numbers/data
    # beyond what the conversation already contains, so a tool is needed
    # even when the message reads as a follow-up.
    _NEW_INFORMATION_INSTRUCTIONS = (
        "Does the final user message ask for specific facts, numbers, or "
        "data that the assistant has NOT already provided or found in "
        "the conversation above - e.g. a new figure, a performance or "
        "history over a time period, an update, a comparison, or a "
        "different aspect not yet discussed? Answer no when it only asks "
        "to restate, summarize, explain, rephrase, or cite what was "
        "already said or found, or to give more of what was already "
        "found (more details, what else did you find, what else do you "
        "know about it)."
    )

    _NO_TOOL_DESCRIPTION = (
        "No tool needed: answer directly - a greeting or casual "
        "check-in with no topic ('what's new?', 'what's up?', 'how's "
        "it going?'), a question about the assistant itself or its "
        "tools (e.g. 'do you have web search?', 'can you browse?'), a "
        "creative request - story, poem, joke - even about a factual "
        "topic (a poem about the moon landing, a story about ancient "
        "Rome: the assistant invents it), a math or logic puzzle, the "
        "assistant's own opinion, a follow-up about the current "
        "conversation, or the user explicitly said not to search."
    )

    _STATE_HEADER = (
        "Conversation with a voice assistant (route the FINAL user "
        "message):")

    # Source-bound turns (a knowledge source is selected, e.g. a book)
    # do not use the follow-up/new-info gate: d1-3B cannot separate a
    # new question about the source's content from a conversational
    # follow-up about the previous answer (AVA-44 live finding: after
    # "Who wrote", "What does the book say about attachment?" scores
    # fu 0.76 / ni 0.59 and is gated to an ungrounded memory answer).
    # Instead ONE purpose-built noul asks exactly the question that
    # matters: does this message ask for content from the selected
    # source? It is asked ALONE — adding the tool choice to the same
    # forward pass measurably inflates the score (coupling). Measured
    # on d1-3B (deterministic per payload): content requests (fresh,
    # indirect, elaboration) score 0.77-0.98; pure conversation
    # (clarify, restate, social, off-source) scores 0.05-0.68. The gap
    # sits at 0.68-0.77; 0.72 splits it. Known limitation: after an
    # answer steeped in source content, courtesy turns ("thanks") can
    # score into the 0.9s and search once — the error errs toward
    # searching (a spurious bubble) rather than toward an ungrounded
    # answer, the safe direction for source grounding.
    SOURCE_MATERIAL_THRESHOLD = 0.72

    _SOURCE_MATERIAL_INSTRUCTIONS = (
        "Does the final user message ask for content or information "
        "from the selected book - its teachings, concepts, stories, "
        "chapters, author, title, or any topic the book covers? "
        "Include short questions, indirect questions, and follow-up "
        "questions about the book's subject, and requests for more "
        "depth or detail on a topic from the book (e.g. 'what does "
        "the book say about attachment?', 'who wrote', 'what is the "
        "first noble truth?', 'tell me more about that chapter'). "
        "Answer no for messages about the conversation itself "
        "(clarifications of the previous answer such as 'why is "
        "that?', 'what does that mean?', 'summarize that', 'what are "
        "your sources?', 'what about the second one?'), greetings, "
        "thanks, and casual chat that ask nothing from the book, "
        "questions about other subjects the book does not cover, and "
        "creative, math, or opinion requests."
    )

    def __init__(self, url: str, tools: ToolRegistry,
                 timeout_s: float = 2.0,
                 transport: httpx.AsyncBaseTransport | None = None,
                 state_context: str = "",
                 source_bound: bool = False):
        self.url = (url or "").rstrip("/")
        self.tools = tools
        self.timeout_s = timeout_s
        self.transport = transport
        # Optional per-turn routing context placed ahead of the
        # conversation in the state string (AVA-44: the selected book on
        # book-bound turns, so short author/title questions resolve to
        # book_search instead of "none"). Empty on web turns.
        self.state_context = (state_context or "").strip()
        # Source-bound turn (AVA-44): a knowledge source (e.g. a book)
        # is selected — the turn's only retrieval tool is bound to it
        # and routing uses the source-material question instead of the
        # follow-up/new-info gate.
        self.source_bound = bool(source_bound)

    async def classify(self, text: str, messages: list[dict]) -> IntentResult:
        user_text = (text or "").strip()
        catalog = self.tools.descriptions  # live: registry-driven
        if not user_text or not catalog:
            # Nothing to route (mirrors RegexClassifier's empty-text
            # shortcut) or no tools registered — never call the model.
            return IntentResult(
                intent=INTENT_SMALL_TALK if not user_text else INTENT_EXEMPT,
                needs_search=False,
                source="decision_model")

        payload = {
            "state": self._build_state(
                user_text, messages, context=self.state_context),
            "questions": {
                **(
                    {"material": {
                        "type": "noul",
                        "instructions": self._SOURCE_MATERIAL_INSTRUCTIONS,
                    }} if self.source_bound else {
                        "follow_up": {
                            "type": "noul",
                            "instructions": self._FOLLOW_UP_INSTRUCTIONS,
                        },
                        "new_info": {
                            "type": "noul",
                            "instructions":
                                self._NEW_INFORMATION_INSTRUCTIONS,
                        },
                }),
                **({} if self.source_bound else {"tool": {
                    "type": "choice",
                    "instructions": self._QUESTION_INSTRUCTIONS,
                    "criteria": {
                        **catalog,
                        self.NO_TOOL: self._NO_TOOL_DESCRIPTION,
                    },
                }}),
            },
        }
        try:
            answers = await self._decide(payload)
        except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
            log.warning(
                "decision model at %s unavailable (%s); routing this turn "
                "with no tool — the main LLM answers directly",
                self.url, exc)
            return _unavailable_result()

        # Source-bound turn (AVA-44): one question decides — does this
        # message ask for content from the selected source? The turn's
        # registry holds exactly one retrieval tool (bound to the
        # source), so no tool choice is needed; asking one in the same
        # forward pass measurably inflates the material score, and a
        # single candidate adds nothing. Below the threshold the turn
        # is conversational or off-source — a direct answer, no
        # retrieval. Errors err toward searching (a spurious bubble)
        # rather than toward an ungrounded memory answer about the
        # source.
        if self.source_bound:
            material = answers["material"]
            tool = next(iter(catalog))
            if material >= self.SOURCE_MATERIAL_THRESHOLD:
                return IntentResult(
                    intent=tool,
                    needs_search=True,
                    suggested_tool=tool,
                    prompt_hint=self._HINT_TEMPLATE.format(tool=tool),
                    confidence=material,
                    source="decision_model")
            return IntentResult(
                intent=INTENT_EXEMPT,
                needs_search=False,
                confidence=material,
                source="decision_model")

        # Conversation-awareness first (web turns): a message that only
        # points back at the previous answer ("why is that?",
        # "summarize that") is answered from the conversation — no
        # tool. A message that ALSO asks for new data ("how has that
        # share price performed over the last two months?") still gets
        # the tool: the chat model must not fill the gap from memory.
        follow_up = answers["follow_up"]
        is_follow_up = follow_up >= self.FOLLOW_UP_THRESHOLD
        if is_follow_up and \
                answers["new_info"] < self.NEW_INFORMATION_THRESHOLD:
            return IntentResult(
                intent=INTENT_META,
                needs_search=False,
                is_follow_up=True,
                confidence=follow_up,
                source="decision_model")

        answer = answers["tool"]
        choice = answer.get("choice")
        if choice != self.NO_TOOL and choice not in catalog:
            log.warning(
                "decision model chose %r which is not in the registered "
                "catalog %s; routing this turn with no tool — the main "
                "LLM answers directly", choice, sorted(catalog))
            return _unavailable_result()

        confidence = self._confidence(answer)
        if choice == self.NO_TOOL:
            return IntentResult(
                intent=INTENT_EXEMPT,
                needs_search=False,
                is_follow_up=is_follow_up,
                confidence=confidence,
                source="decision_model")
        return IntentResult(
            intent=choice,
            needs_search=True,
            suggested_tool=choice,
            prompt_hint=self._HINT_TEMPLATE.format(tool=choice),
            is_follow_up=is_follow_up,
            confidence=confidence,
            source="decision_model")

    async def _decide(self, payload: dict) -> dict:
        """POST /v1/systemone; return the gate scores + tool choice.

        Web turns: {"follow_up": float, "new_info": float, "tool": dict}.
        Source-bound turns: {"material": float} — the payload asks only
        the material question (no tool choice; the turn's single
        registered tool runs deterministically).

        Raises on any transport/HTTP/shape problem — the caller turns
        every raise into a no-tool turn (AVA-39).
        """
        async with httpx.AsyncClient(
                timeout=self.timeout_s, transport=self.transport) as client:
            response = await client.post(
                f"{self.url}/v1/systemone", json=payload)
        if response.status_code != 200:
            raise ValueError(
                f"decision model returned HTTP {response.status_code}")
        body = response.json()
        answers = body.get("answers") if isinstance(body, dict) else None
        if not isinstance(answers, dict):
            raise ValueError("decision model returned no answers")

        def _noul(name: str) -> float:
            answer = answers.get(name)
            if not isinstance(answer, dict) or \
                    not isinstance(answer.get("noul"), (int, float)) or \
                    isinstance(answer.get("noul"), bool):
                raise ValueError(
                    f"decision model returned no {name} score")
            return float(answer["noul"])

        if "material" in payload["questions"]:
            return {"material": _noul("material")}

        tool_answer = answers.get("tool")
        if not isinstance(tool_answer, dict) or \
                not isinstance(tool_answer.get("choice"), str):
            raise ValueError("decision model returned no tool choice")
        follow_up = _noul("follow_up")
        # new_info is tolerated as missing (older servers / degraded
        # payloads): default "asks for nothing new" keeps the follow-up
        # gate meaningful on its own.
        new_info_answer = answers.get("new_info")
        if isinstance(new_info_answer, dict) and \
                isinstance(new_info_answer.get("noul"), (int, float)) and \
                not isinstance(new_info_answer.get("noul"), bool):
            new_info = float(new_info_answer["noul"])
        else:
            new_info = 0.0
        return {"follow_up": follow_up,
                "new_info": new_info,
                "tool": tool_answer}

    @staticmethod
    def _confidence(answer: dict) -> float:
        """Confidence reported by the model, else the top probability."""
        confidence = answer.get("confidence")
        if isinstance(confidence, (int, float)) and 0.0 <= confidence <= 1.0:
            return float(confidence)
        probabilities = answer.get("probabilities")
        if isinstance(probabilities, dict) and probabilities:
            try:
                return max(float(p) for p in probabilities.values())
            except (TypeError, ValueError):
                pass
        return 1.0

    @classmethod
    def _build_state(cls, user_text: str, messages: list[dict],
                     max_turns: int = 8, context: str = "") -> str:
        """Compact state for the decision model: recent conversation turns
        (so follow-ups about earlier answers are recognizable) ending with
        the user's latest message. System/tool protocol messages are
        excluded — only what was actually said. ``context`` (AVA-44) is an
        optional routing context line (e.g. the selected book) placed ahead
        of the conversation; empty leaves the state unchanged."""
        turns = [
            m for m in messages[-max_turns:]
            if m.get("role") in ("user", "assistant")
            and isinstance(m.get("content"), str) and m.get("content").strip()
        ]
        lines = [cls._STATE_HEADER]
        if context and context.strip():
            lines.append(context.strip())
        for m in turns:
            speaker = "User" if m.get("role") == "user" else "Assistant"
            lines.append(f"{speaker}: {m['content'].strip()}")
        if not turns:
            lines.append(f"User: {user_text}")
        return "\n".join(lines)


# ---- the no-tool implementation (AVA-39) -------------------------------------

class NoToolClassifier(IntentClassifier):
    """Routes every turn to NO tool (AVA-39).

    ``build_intent_classifier`` returns this when the configured decision
    model is unusable at build time (empty ``DECISION_MODEL_URL``) or
    ``INTENT_CLASSIFIER`` is unknown: RegexClassifier stopped being the
    silent safety net, so the main LLM answers directly from conversation
    context instead.
    """

    async def classify(self, text: str, messages: list[dict]) -> IntentResult:
        return _unavailable_result()


# ---- classifier selection (INTENT_CLASSIFIER) --------------------------------

CLASSIFIER_REGEX = "regex"
CLASSIFIER_DECISION_MODEL = "decision_model"


def build_intent_classifier(
        choice: str, tools: ToolRegistry, *,
        decision_model_url: str = "",
        timeout_s: float = 2.0,
        transport: httpx.AsyncBaseTransport | None = None,
        state_context: str = "",
        source_bound: bool = False,
) -> IntentClassifier:
    """Build the configured intent classifier.

    ``INTENT_CLASSIFIER`` is either ``decision_model`` (default) or
    ``regex``. ``RegexClassifier`` is returned ONLY for the explicit
    ``regex`` selection (AVA-39): a decision-model selection without a
    URL, or an unknown selection, logs a warning and returns a
    ``NoToolClassifier`` — turns route to no tool and the main LLM
    answers directly. Per-turn decision-model *request* failures follow
    the same no-tool policy inside ``DecisionModelClassifier``.
    """
    selected = (choice or "").strip().lower()
    if selected == CLASSIFIER_REGEX:
        return RegexClassifier()
    if selected == CLASSIFIER_DECISION_MODEL:
        if not (decision_model_url or "").strip():
            log.warning(
                "INTENT_CLASSIFIER=decision_model but DECISION_MODEL_URL is "
                "empty; turns will route with no tool — the main LLM "
                "answers directly")
            return NoToolClassifier()
        return DecisionModelClassifier(
            decision_model_url, tools, timeout_s=timeout_s,
            transport=transport, state_context=state_context,
            source_bound=source_bound)
    log.warning(
        "unknown INTENT_CLASSIFIER %r; turns will route with no tool — "
        "the main LLM answers directly", choice)
    return NoToolClassifier()
