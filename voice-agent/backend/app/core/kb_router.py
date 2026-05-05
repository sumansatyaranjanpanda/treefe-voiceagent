"""
Knowledge Base Router — intent-based section retrieval.

Why this exists:
  Loading the entire 8,700-token KB into every LLM call adds 200-300ms of
  input processing per turn AND confuses the model with irrelevant context.
  This router picks ONE relevant section per query so we send ~500 tokens
  instead of 8,700.

Flow per user query:
  1. Try keyword matching (instant, ~1ms).
  2. On miss → fall back to a tiny Groq classifier call (~150ms).
  3. Always include the persona block + escalation rules so the agent
     stays on-character even on misroute.
"""

import re
import time
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import get_settings
from app.logger import get_logger

logger = get_logger(__name__)


# Keyword → section number map.
# Built from the KB's own Section 14 "Intent Classification Guide".
# Includes English + Hindi (Devanagari) + romanized Hindi for multi-lingual
# routing without paying for an LLM classifier on every Hindi query.
_KEYWORD_INDEX: list[tuple[list[str], list[int]]] = [
    # Section 1 — Company / Brand
    (["who founded", "founder", "kapil agarwal", "treefe technology", "company",
      "headquartered", "office address", "vision", "mission", "made in india",
      "swishin ventures", "funding", "ceo", "cto",
      # Hindi
      "कंपनी", "संस्थापक", "कौन बनाया", "मालिक",
      "kaun banaya", "kisne banaya", "kaun hai owner", "company kya"], [1]),
    # Section 2 — Onboarding
    (["download", "install app", "play store", "app store", "indus appstore",
      "sign up", "create account", "register", "login first time", "free to use",
      # Hindi
      "डाउनलोड", "रजिस्टर", "साइन अप", "अकाउंट बनाएं", "अकाउंट कैसे",
      "download kaise", "register kaise", "account kaise banaye", "free hai"], [2]),
    # Section 3 — AI Tools
    (["face swap", "swap face", "swap photo", "swap video", "ai image",
      "image generation", "generate image", "i-ai chat", "ai chat",
      "prompt enhancement", "aindra",
      # Hindi
      "फेस स्वैप", "एआई इमेज", "तस्वीर बनाओ", "फोटो बनाओ", "वीडियो बनाओ",
      "face swap kaise", "image kaise banaye", "photo kaise banaye"], [3]),
    # Section 4 — Social / Community
    (["adda", "addabot", "slam book", "slam friend", "i-films", "long video",
      "family tree", "recommendation", "new india indexing", "direct message",
      "priority dm",
      # Hindi
      "अड्डा", "स्लैम बुक", "वंशवृक्ष", "पारिवारिक", "मैसेज",
      "adda kya", "adda kaise", "slam book kya", "family tree kya",
      "i-films kya", "video kaise post"], [4]),
    # Section 5 — i Pro
    (["i pro", "ipro", "fan club", "pro dashboard", "creator subscription",
      "upgrade pro", "marketing tools", "tailor-made marketing", "premium",
      # Hindi
      "प्रो", "फैन क्लब", "क्रिएटर", "सब्सक्रिप्शन",
      "i pro kya", "fan club kya", "creator kaise", "upgrade kaise"], [5]),
    # Section 6 — Business / Agency
    (["agency partner", "advertise", "advertising campaign", "business",
      "small business", "smes", "atalentgram", "talentgram", "brand collaboration",
      "commission",
      # Hindi
      "व्यवसाय", "विज्ञापन", "बिज़नेस",
      "business ke liye", "advertisement kaise", "agency kya"], [6]),
    # Section 7 — Aindra
    (["aindra", "aindra.ai", "ai model comparison", "audio transcription",
      "transcribe", "compare ai",
      # Hindi
      "ऐंद्रा", "ट्रांसक्रिप्शन",
      "aindra kya", "aindra ai kya"], [7]),
    # Section 8 — Troubleshooting
    (["not opening", "crashing", "crashed", "won't open", "not working",
      "can't login", "can not login", "forgot password", "reset password",
      "video upload", "won't upload", "upload fail", "upload slow",
      "notification not", "no notification", "not getting notification",
      "harassing", "impersonating", "fake account", "report user", "block user",
      "delete account", "delete my account", "payment issue", "subscription problem",
      "refund", "battery", "storage", "too much storage",
      # Hindi
      "नहीं खुल", "क्रैश", "बंद हो", "काम नहीं", "लॉगिन नहीं", "पासवर्ड भूल",
      "अपलोड नहीं", "नोटिफिकेशन नहीं", "अकाउंट डिलीट", "रिफंड",
      "kaam nahi", "khul nahi", "crash ho", "login nahi", "password bhul",
      "upload nahi", "notification nahi", "delete kaise", "refund kaise",
      "paisa wapas", "problem aa rahi"], [8]),
    # Section 9 — FAQ / Privacy / Pricing
    (["data safe", "privacy", "personal data", "is it free", "free or paid",
      "different from instagram", "vs instagram", "web version", "browser version",
      "become creator", "advertising for business",
      # Hindi
      "डेटा सुरक्षित", "प्राइवेसी", "मुफ्त", "इंस्टाग्राम से अलग",
      "data safe", "free hai", "privacy kya", "instagram se kya"], [9]),
    # Section 10 — Roadmap
    (["upcoming", "new feature", "roadmap", "coming soon", "future feature",
      "adda.ai", "urpa", "xdrop", "i.rizz", "qutie",
      # Hindi
      "आने वाला", "नया फीचर", "भविष्य",
      "naya kya", "kab aayega", "aane wala"], [10]),
    # Section 11 — Contact / Support
    (["contact support", "raise ticket", "help desk", "support email",
      "support phone", "talk to human", "speak to agent", "human support",
      "support team", "report bug", "give feedback",
      # Hindi
      "मदद", "सहायता", "संपर्क", "इंसान से बात",
      "madad", "sahayata", "support se baat", "insaan se baat",
      "ticket kaise", "complaint kaise"], [11]),
    # Section 12 — Links
    (["website", "treefe.com", "privacy policy", "terms and conditions",
      "refund policy", "official link",
      # Hindi
      "वेबसाइट", "लिंक",
      "website kya", "link kya"], [12]),
]


# Regex to split KB into sections. Matches `## 🏢 SECTION 1: ...` or `## SECTION 1: ...`
_SECTION_HEADER_PATTERN = re.compile(
    r"^##\s+(?:[^\w\s]+\s+)?SECTION\s+(\d+)[:\s].*$",
    re.MULTILINE | re.IGNORECASE,
)


class KnowledgeBaseRouter:
    """Parses the KB and serves only the relevant section per query."""

    def __init__(self, kb_text: str) -> None:
        """
        Args:
            kb_text: Full markdown text of the knowledge base.
        """
        self._sections: dict[int, str] = {}
        self._core_context: str = ""
        self._all_section_headers: dict[int, str] = {}
        self._parse(kb_text)

        # Tiny LLM client for fallback classification.
        # Reuses Groq settings — same key, smallest fastest model.
        settings = get_settings()
        self._classifier = ChatGroq(
            model=settings.primary_model,
            api_key=settings.groq_api_key or "placeholder",
            temperature=0.0,            # deterministic: always pick same section
            max_tokens=10,              # we only need a number
            streaming=False,
        )

        # Circuit breaker: when classifier 429s, skip it until cooldown expires
        # so we don't waste ~150ms per turn retrying a known-down provider.
        self._classifier_unavailable_until: float = 0.0

        logger.info(
            "kb_router_initialized",
            sections_found=len(self._sections),
            section_ids=sorted(self._sections.keys()),
            core_context_chars=len(self._core_context),
        )

    # --- Parsing --------------------------------------------------------

    def _parse(self, kb_text: str) -> None:
        """Split the KB markdown into numbered sections."""
        # Find all section headers and their start positions
        matches = list(_SECTION_HEADER_PATTERN.finditer(kb_text))

        # Everything BEFORE the first SECTION header is the core context
        # (persona, voice rules, system instructions).
        if matches:
            self._core_context = kb_text[: matches[0].start()].strip()
        else:
            self._core_context = kb_text.strip()

        # Each section runs until the next header (or end of file).
        for i, match in enumerate(matches):
            section_id = int(match.group(1))
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(kb_text)
            content = kb_text[start:end].strip()
            # Save first line (the header) for the LLM classifier prompt
            header_line = content.split("\n", 1)[0].strip()
            self._all_section_headers[section_id] = header_line
            self._sections[section_id] = content

    # --- Routing --------------------------------------------------------

    def _keyword_match(self, query: str) -> Optional[list[int]]:
        """
        Score every section by keyword matches, return the winner(s).

        Weight = keyword length so "face swap" (9) beats "download" (8) on a
        tie. Multiple matches in the same section accumulate. Returns all
        sections that share the top score (usually just one).
        """
        q = query.lower().strip()
        if not q:
            return None

        scores: dict[int, float] = {}
        for keywords, sections in _KEYWORD_INDEX:
            for kw in keywords:
                if kw in q:
                    for sid in sections:
                        scores[sid] = scores.get(sid, 0) + len(kw)

        if not scores:
            return None

        max_score = max(scores.values())
        best = [sid for sid, score in scores.items() if score == max_score]
        logger.debug("kb_router_keyword_scores", scores=scores, best=best)
        return best

    async def _llm_classify(self, query: str) -> list[int]:
        """
        Fall back to LLM-based classification. Returns 1-2 section IDs.

        The classifier sees the full list of section titles and picks the best
        match. Returns a default if it gets confused.
        """
        # Skip the LLM call if classifier is in known-down cooldown window.
        # Saves ~150ms/turn that would otherwise be wasted on a guaranteed 429.
        now = time.time()
        if now < self._classifier_unavailable_until:
            logger.info(
                "kb_router_llm_classifier_skipped_cooldown",
                cooldown_left_s=round(self._classifier_unavailable_until - now, 1),
            )
            return [9, 11]

        # Build the section menu for the classifier
        menu = "\n".join(
            f"{sid}. {hdr}" for sid, hdr in sorted(self._all_section_headers.items())
        )

        system = (
            "You are a routing classifier. Read the user's question and pick the "
            "section number that best answers it. Respond with ONLY the number "
            "(e.g. '4'). If unsure, respond '9' (FAQ).\n\n"
            f"SECTIONS:\n{menu}"
        )
        prompt = [
            SystemMessage(content=system),
            HumanMessage(content=f"User question: {query}\nSection number:"),
        ]

        try:
            response = await self._classifier.ainvoke(prompt)
            raw = (response.content or "").strip() if isinstance(response.content, str) else ""
            match = re.search(r"\d+", raw)
            if match:
                section_id = int(match.group(0))
                if section_id in self._sections:
                    logger.info("kb_router_llm_classified", section_id=section_id, raw=raw)
                    return [section_id]
            logger.warning("kb_router_llm_classifier_unparseable", raw=raw)
        except Exception as exc:
            err_str = str(exc).lower()
            # On 429, open the circuit breaker for ~5 min so we stop retrying
            if "rate_limit" in err_str or "429" in err_str:
                self._classifier_unavailable_until = time.time() + 300.0
                logger.warning(
                    "kb_router_llm_classifier_rate_limited",
                    cooldown_s=300,
                    error=str(exc)[:200],
                )
            else:
                logger.warning(
                    "kb_router_llm_classifier_failed",
                    error=str(exc),
                    error_type=type(exc).__name__,
                )

        # Safe default: FAQ + contact section
        return [9, 11]

    async def get_context_for_query(self, query: str) -> str:
        """
        Return the full system-prompt text for this user query:
        core context + relevant section(s).

        This is what gets injected as the system prompt for the main LLM call.
        """
        # 1. Keyword match (fast path)
        section_ids = self._keyword_match(query)
        match_method = "keyword"

        # 2. LLM classifier fallback
        if not section_ids:
            section_ids = await self._llm_classify(query)
            match_method = "llm"

        # 3. Assemble final context
        chunks = [self._core_context]
        seen = set()
        for sid in section_ids:
            if sid in self._sections and sid not in seen:
                chunks.append(self._sections[sid])
                seen.add(sid)

        # Always include Section 11 (contact) so the agent can escalate
        if 11 not in seen and 11 in self._sections:
            chunks.append(self._sections[11])

        result = "\n\n".join(chunks)
        logger.info(
            "kb_router_context_built",
            method=match_method,
            sections=section_ids,
            chars=len(result),
            tokens_estimate=len(result) // 4,
        )
        return result


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_router: KnowledgeBaseRouter | None = None


def get_kb_router(kb_text: str | None = None) -> KnowledgeBaseRouter | None:
    """
    Get or create the singleton router.

    Pass kb_text on first call. Subsequent calls ignore it.
    Returns None if no kb_text was ever provided (graceful disable).
    """
    global _router
    if _router is None and kb_text:
        _router = KnowledgeBaseRouter(kb_text)
    return _router
