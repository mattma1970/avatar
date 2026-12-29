"""Intent classification: routes user messages to search or direct answer.

The model is a REASONER and SYNTHESIZER, not a knowledge source. ALL
factual questions require external data (web search now, RAG later).
The classifier's job is to route: exempt categories go straight to the
model; everything else searches first.

Abstracted so the regex implementation can be swapped for a decision
model (e.g., Liquid d1-omni-600M) without changing the agent loop.

Future extensions (the IntentResult fields exist for these):
- suggested_tool: route to specific tools by intent ("weather" →
  weather_api, "stock_price" → stock_api, "news" → news_api)
- prompt_hint: prepend intent-specific guidance to the system prompt
  ("Answer in metric units" for weather, "Cite publication dates"
  for news, "Use British English" for UK questions)
- confidence: decision models return probabilities; the agent loop can
  threshold (e.g., "search only if P(needs_search) > 0.6")
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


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

    # The search query to use (None if no search needed).
    search_query: Optional[str] = None

    # Future: which registered tool to prefer (e.g., "web_search",
    # "rag_lookup", "weather_api"). None = let the model decide.
    suggested_tool: Optional[str] = None

    # Future: a hint to prepend to the system prompt for this turn.
    # None = no extra hint.
    prompt_hint: Optional[str] = None

    # Future: confidence from a decision model (0.0–1.0). The regex
    # classifier always returns 1.0 (deterministic).
    confidence: float = 1.0


# ---- the abstract interface -------------------------------------------------

class IntentClassifier(ABC):
    """Decides intent for a user message.

    Implementations:
    - RegexClassifier: deterministic pattern matching (current, default)
    - DecisionModelClassifier: calls a small model (future, e.g. d1-600M)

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
    The regex classifier only routes to web_search today.
    """

    supports_tool_routing: bool = False

    @abstractmethod
    def classify(self, text: str, messages: list[dict]) -> IntentResult:
        """Analyze a user message and return the routing decision.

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

    def classify(self, text: str, messages: list[dict]) -> IntentResult:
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
