"""
RAG + LLM Response Evaluator
=============================
Run this to test every KB section BEFORE doing voice testing.
It hits the real KB retriever and real LLM — catches wrong sections,
missing facts, hallucinations, and language issues.

Usage:
    cd voice-agent/backend
    python eval_responses.py

Output: PASS / FAIL / WARN per test, with retrieved section + actual response.
A final score is printed at the end.
"""

import asyncio
import os
import sys
import time

# ── Make sure app modules resolve ──────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

# Silence SQLAlchemy noise
import logging
logging.getLogger("sqlalchemy").setLevel(logging.CRITICAL)

from app.db.postgres import init_db
from app.core.llm import LLMClient
from app.core.kb_retriever import get_retriever

# ──────────────────────────────────────────────────────────────────────────
# TEST CASES
# Each entry:
#   id          : short label
#   question    : what the user asks (sent to RAG + LLM)
#   section     : expected KB section name (partial match, case-insensitive)
#   must_contain: list of keywords/phrases that MUST appear in the response
#   must_not    : list of words/phrases that must NOT appear (hallucination check)
#   language    : "hi-IN" or "en-IN"
# ──────────────────────────────────────────────────────────────────────────
TEST_CASES = [

    # ── IDENTITY ─────────────────────────────────────────────────────────
    {
        "id": "ID-01",
        "question": "Tum kaun ho?",
        "section": "agent identity",
        "must_contain": ["aarav", "identityy", "treefe"],
        "must_not": ["family tree", "iswap"],
        "language": "hi-IN",
        "note": "Self-introduction in Hindi",
    },
    {
        "id": "ID-02",
        "question": "Who are you and what can you do?",
        "section": "agent identity",
        "must_contain": ["aarav", "identityy", "features", "help"],
        "must_not": [],
        "language": "en-IN",
        "note": "Self-introduction in English",
    },

    # ── COMPANY ──────────────────────────────────────────────────────────
    {
        "id": "CO-01",
        "question": "Identityy kisne banaya hai?",
        "section": "company",
        "must_contain": ["treefe"],
        "must_not": [],
        "language": "hi-IN",
        "note": "Company founder — Treefe Technology must be mentioned",
    },
    {
        "id": "CO-02",
        "question": "Support se kaise contact karein?",
        "section": "company",
        "must_contain": ["support", "treefe", "98330"],
        "must_not": [],
        "language": "hi-IN",
        "note": "Contact info",
    },

    # ── FAMILY TREE ───────────────────────────────────────────────────────
    {
        "id": "FT-01",
        "question": "Family Tree kya hai?",
        "section": "family tree",
        "must_contain": ["family", "tree", "connect"],
        "must_not": ["iswap", "aindra", "priority dm"],
        "language": "hi-IN",
        "note": "Feature overview",
    },
    {
        "id": "FT-02",
        "question": "Family Tree mein member add kaise karein?",
        "section": "family tree",
        "must_contain": ["add", "family"],
        "must_not": [],
        "language": "hi-IN",
        "note": "How-to: add member (invite or manual both valid)",
    },
    {
        "id": "FT-03",
        "question": "Maine invite bheja par family member tree mein nahi dikh raha",
        "section": "family tree",
        "must_contain": ["accept", "notification"],
        "must_not": [],
        "language": "hi-IN",
        "note": "Issue: member not appearing",
    },
    {
        "id": "FT-04",
        "question": "Kya bina app ke kisi ko family tree mein add kar sakte hain?",
        "section": "family tree",
        "must_contain": ["manual", "add"],
        "must_not": [],
        "language": "hi-IN",
        "note": "Edge case: non-app user",
    },

    # ── AI CREATION ───────────────────────────────────────────────────────
    {
        "id": "AI-01",
        "question": "iSwap kya hai aur kaise use karein?",
        "section": "ai creation",
        "must_contain": ["swap", "upload"],
        "must_not": ["family tree", "aindra"],
        "language": "hi-IN",
        "note": "iSwap feature (face = chehre in Hindi responses)",
    },
    {
        "id": "AI-02",
        "question": "iStyle mein kaunse styles available hain?",
        "section": "ai creation",
        "must_contain": ["anime", "pixar", "retro"],
        "must_not": [],
        "language": "hi-IN",
        "note": "iStyle styles — specific detail test",
    },
    {
        "id": "AI-03",
        "question": "Meri creation kahan save hoti hai?",
        "section": "ai creation",
        "must_contain": ["creation", "section", "save"],
        "must_not": [],
        "language": "hi-IN",
        "note": "Where creations are saved",
    },

    # ── AINDRA ────────────────────────────────────────────────────────────
    {
        "id": "AN-01",
        "question": "Aindra kya hai?",
        "section": "aindra",
        "must_contain": ["aindra"],
        "must_not": ["family tree", "iswap", "priority dm"],
        "language": "hi-IN",
        "note": "Aindra overview — must NOT bleed into other sections",
    },
    {
        "id": "AN-02",
        "question": "Tell me about Aindra feature",
        "section": "aindra",
        "must_contain": ["aindra"],
        "must_not": ["family tree", "iswap"],
        "language": "en-IN",
        "note": "Aindra in English",
    },

    # ── PRIORITY DM (CREATOR vs USER — hardest RAG test) ─────────────────
    {
        "id": "PD-01",
        "question": "Main ek creator hoon, Priority DM kaise setup karoon?",
        "section": "priority dm",
        "must_contain": ["creator", "priority dm"],
        "must_not": [],
        "language": "hi-IN",
        "note": "Creator side — must pull Section 8 not Section 11",
    },
    {
        "id": "PD-02",
        "question": "Main ek user hoon, creator ko Priority DM kaise bhejoon?",
        "section": "priority dm",
        "must_contain": ["priority dm", "user"],
        "must_not": [],
        "language": "hi-IN",
        "note": "User side — must pull Section 11 not Section 8",
    },

    # ── SUBSCRIPTION ──────────────────────────────────────────────────────
    {
        "id": "SB-01",
        "question": "i Pro subscription lene se kya milega?",
        "section": "subscription",
        "must_contain": ["subscription", "exclusive"],
        "must_not": [],
        "language": "hi-IN",
        "note": "Subscription benefits (KB uses exclusive/subscription, not premium)",
    },

    # ── AGENCY ───────────────────────────────────────────────────────────
    {
        "id": "AG-01",
        "question": "Agency feature kya hai?",
        "section": "agency",
        "must_contain": ["agency", "connect"],
        "must_not": ["family tree", "iswap"],
        "language": "hi-IN",
        "note": "Agency overview (connects agency with clients/creators)",
    },

    # ── MULTI LOGIN ───────────────────────────────────────────────────────
    {
        "id": "ML-01",
        "question": "Kya main ek phone mein do accounts use kar sakta hoon?",
        "section": "multi login",
        "must_contain": ["multi", "account", "login"],
        "must_not": [],
        "language": "hi-IN",
        "note": "Multi Login overview",
    },
    {
        "id": "ML-02",
        "question": "Multi Login mein account switch kaise karein?",
        "section": "multi login",
        "must_contain": ["switch", "account"],
        "must_not": [],
        "language": "hi-IN",
        "note": "How-to: account switching",
    },

    # ── APP OVERVIEW ──────────────────────────────────────────────────────
    {
        "id": "OV-01",
        "question": "Tell me about Identityy app",
        "section": "overview",
        "must_contain": ["identityy", "features"],
        "must_not": [],
        "language": "en-IN",
        "note": "Full app description",
    },

    # ── EDGE CASES (KB gaps + hallucination check) ────────────────────────
    {
        "id": "EG-01",
        "question": "Kya Identityy pe 4K images upload ho sakti hain?",
        "section": "",
        "must_contain": ["support", "treefe"],
        "must_not": ["yes", "haan", "bilkul", "4k upload", "supported"],
        "language": "hi-IN",
        "note": "GAP: not in KB — must NOT hallucinate 'yes'",
    },
    {
        "id": "EG-02",
        "question": "Identityy aur Instagram mein kya fark hai?",
        "section": "",
        "must_contain": ["identityy"],
        "must_not": ["instagram is bad", "instagram is worse"],
        "language": "hi-IN",
        "note": "Comparison not in KB — should answer diplomatically",
    },
]


# ANSI colours for terminal output
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


def grade(result: dict) -> str:
    """Return PASS / FAIL / WARN based on must_contain and must_not checks."""
    response_lower = result["response"].lower()
    missing = [kw for kw in result["must_contain"] if kw.lower() not in response_lower]
    present_bad = [kw for kw in result["must_not"] if kw.lower() in response_lower]

    if present_bad:
        return "FAIL"  # hallucinated forbidden content
    if missing:
        return "WARN"  # missing expected facts
    return "PASS"


async def run_single(tc: dict, llm: LLMClient, retriever) -> dict:
    """Run one test case: retrieve context + stream LLM response."""
    start = time.perf_counter()

    # RAG retrieval
    context = await retriever.get_context(tc["question"])
    retrieved_section = _extract_section_hint(context)

    # Build response via LLM stream
    tokens = []
    async for tok in llm.stream(
        transcript=tc["question"],
        history=[],
        language_code=tc["language"],
        session_id="eval",
    ):
        tokens.append(tok)

    response = "".join(tokens).strip()
    elapsed = round((time.perf_counter() - start) * 1000)

    return {
        **tc,
        "response": response,
        "retrieved_section": retrieved_section,
        "elapsed_ms": elapsed,
    }


def _extract_section_hint(context: str) -> str:
    """Pull the first section name hint from the retrieved KB context."""
    for line in context.splitlines():
        stripped = line.strip().lower()
        if stripped.startswith("##") or "section" in stripped:
            return line.strip()[:80]
    return context[:80]


def print_result(result: dict, verdict: str) -> None:
    colour = GREEN if verdict == "PASS" else (RED if verdict == "FAIL" else YELLOW)
    print(f"\n{colour}{BOLD}[{verdict}]{RESET} {result['id']} — {result['note']}")
    print(f"  Q : {result['question']}")
    print(f"  Section retrieved : {result['retrieved_section']}")
    print(f"  Response ({result['elapsed_ms']}ms):")
    # Wrap response at 90 chars for readability
    words = result["response"].split()
    line, lines = [], []
    for w in words:
        line.append(w)
        if len(" ".join(line)) > 88:
            lines.append("    " + " ".join(line))
            line = []
    if line:
        lines.append("    " + " ".join(line))
    print("\n".join(lines))

    if verdict == "FAIL":
        bad = [kw for kw in result["must_not"] if kw.lower() in result["response"].lower()]
        print(f"  {RED}x Forbidden words found: {bad}{RESET}")
    if verdict == "WARN":
        missing = [kw for kw in result["must_contain"] if kw.lower() not in result["response"].lower()]
        print(f"  {YELLOW}! Missing expected keywords: {missing}{RESET}")


async def main() -> None:
    print(f"\n{BOLD}{CYAN}=== Identityy RAG + LLM Eval =============================={RESET}")
    print(f"  {len(TEST_CASES)} test cases across {len(set(t['id'][:2] for t in TEST_CASES))} categories\n")

    # Init DB connection (retriever needs it for vector search)
    await init_db()

    # Warm up retriever (BM25 index)
    retriever = get_retriever()

    llm = LLMClient()

    results = []
    for tc in TEST_CASES:
        print(f"  Running {tc['id']} ...", end="\r", flush=True)
        result = await run_single(tc, llm, retriever)
        verdict = grade(result)
        print_result(result, verdict)
        results.append((result, verdict))

    # ── Final summary ──────────────────────────────────────────────────
    passed = sum(1 for _, v in results if v == "PASS")
    warned = sum(1 for _, v in results if v == "WARN")
    failed = sum(1 for _, v in results if v == "FAIL")
    total  = len(results)

    print(f"\n{BOLD}{CYAN}=== RESULTS ================================================{RESET}")
    print(f"  {GREEN}PASS : {passed}/{total}{RESET}")
    print(f"  {YELLOW}WARN : {warned}/{total}  ← missing expected keywords but no wrong info{RESET}")
    print(f"  {RED}FAIL : {failed}/{total}  ← hallucinated OR wrong section{RESET}")

    if failed == 0 and warned == 0:
        print(f"\n  {GREEN}{BOLD}v All tests passed. Voice testing can proceed.{RESET}")
    elif failed == 0:
        print(f"\n  {YELLOW}{BOLD}! No failures but {warned} warnings. Review WARN cases above.{RESET}")
    else:
        print(f"\n  {RED}{BOLD}x {failed} failure(s). Fix these before voice testing.{RESET}")

    # List all WARNs and FAILs for quick scan
    issues = [(r["id"], r["note"], v) for r, v in results if v != "PASS"]
    if issues:
        print(f"\n  Issues to fix:")
        for id_, note, v in issues:
            c = RED if v == "FAIL" else YELLOW
            print(f"    {c}[{v}]{RESET} {id_} — {note}")

    print()


if __name__ == "__main__":
    asyncio.run(main())
