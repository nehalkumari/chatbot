"""
intent_parser.py
────────────────
Extracted from notebook: intent + entity parsing logic.
Runs on each user message to determine the dominant intent and
extract a StructuredMemory delta (skills, goals, level).
"""

from __future__ import annotations

import re
from utils.memory import Intent, StructuredMemory, SKILL_MAP, LEVEL_MAP


# ── Phrase lists ──────────────────────────────────────────────────────────────

KNOW_PHRASES = [
    "i know", "i knew", "already know", "i have done", "i completed",
    "i finished", "i learned", "familiar with", "experience with",
    "i understand", "i studied", "i've done", "i've learned",
]

WANT_PHRASES = [
    "i want to learn", "want to learn", "i'd like to learn",
    "i'm learning", "i am learning", "goal is", "i want to become",
    "interested in", "planning to learn", "i want to study",
    "i wish to learn", "help me learn",
]

# ── Compiled regexes ──────────────────────────────────────────────────────────

RECOMMEND_RE = re.compile(
    r"\b(give|suggest|recommend|show|list|provide|generate|create|make)\b.*"
    r"\b(course|courses|roadmap|path|plan|curriculum|learning|resources|resource)\b",
    re.IGNORECASE,
)

GREETING_RE = re.compile(
    r"^\s*(hi|hey|hello|howdy|hiya|sup|yo|greetings|good\s*(morning|afternoon|evening|day)|what'?s\s*up)[^a-z]*$",
    re.IGNORECASE,
)

EXIT_RE = re.compile(
    r"\b(exit|quit|bye|goodbye|done|stop|end|thankyou|thank you)\b",
    re.IGNORECASE,
)

IDENTITY_RE = re.compile(
    r"\b(who made you|who created you|who built you|who developed you|who is your creator)\b",
    re.IGNORECASE,
)

OFF_TOPIC_RE = re.compile(
    r"\b(joke|jokes|weather|news|how old are you|what is your name)\b",
    re.IGNORECASE,
)

PRICE_RE = re.compile(
    r"\b(cheap|cheapest|lowest price|under\s*\d+|free|price)\b",
    re.IGNORECASE,
)

# ── Public API ────────────────────────────────────────────────────────────────

def parse_input(text: str) -> tuple[Intent, StructuredMemory]:
    """
    Returns the dominant intent + a StructuredMemory delta for this turn.
    Runs on the CURRENT message immediately before consulting the LLM.
    """
    tl = text.lower()
    delta = StructuredMemory()

    # --- GREETING (must come FIRST — pure greeting, no topic) ---
    if GREETING_RE.match(tl):
        return Intent.GREETING, delta

    # --- EXIT ---
    if EXIT_RE.search(tl):
        return Intent.EXIT, delta

    # --- IDENTITY ---
    if IDENTITY_RE.search(tl):
        return Intent.IDENTITY, delta

    # --- OFF-TOPIC ---
    if OFF_TOPIC_RE.search(tl):
        return Intent.OFF_TOPIC, delta

    # --- RECOMMEND ---
    if RECOMMEND_RE.search(tl):
        # Also extract any skills mentioned in the recommendation request
        for kw, skill in SKILL_MAP.items():
            if re.search(rf"\b{re.escape(kw)}\b", tl):
                delta.goal_skills.add(skill)
        return Intent.REQUEST_COURSES, delta

    # --- PRICE ---
    if PRICE_RE.search(tl):
        if "free" in tl:
            delta.price_max = 0.0
        else:
            # Handle "under 50"
            m = re.search(r"under\s*(\d+)", tl)
            if m:
                delta.price_max = float(m.group(1))
            else:
                delta.sort_by = "price"
        # Also see if they mentioned a topic
        for kw, skill in SKILL_MAP.items():
            if re.search(rf"\b{re.escape(kw)}\b", tl):
                delta.goal_skills.add(skill)
        return Intent.PRICE_FILTER, delta

    # --- LEVEL ---
    for kw, lvl in LEVEL_MAP.items():
        if re.search(rf"\b{kw}\b", tl):
            delta.level = lvl
            return Intent.SET_LEVEL, delta

    # --- KNOW ---
    if any(p in tl for p in KNOW_PHRASES):
        for kw, skill in SKILL_MAP.items():
            if re.search(rf"\b{re.escape(kw)}\b", tl):
                delta.knows_skills.add(skill)
        if delta.knows_skills:
            return Intent.DECLARE_SKILL, delta

    # --- WANT / GOAL (explicit phrase) ---
    if any(p in tl for p in WANT_PHRASES):
        for kw, skill in SKILL_MAP.items():
            if re.search(rf"\b{re.escape(kw)}\b", tl):
                delta.goal_skills.add(skill)
        if delta.goal_skills:
            return Intent.SET_GOAL, delta

    # --- BUG 2 FIX: bare keyword scan ---
    # If the user just types a topic ("python", "ML", "django") with no
    # explicit intent phrase, detect it as a goal so RAG fires immediately.
    for kw, skill in SKILL_MAP.items():
        if re.search(rf"\b{re.escape(kw)}\b", tl):
            delta.goal_skills.add(skill)
    if delta.goal_skills:
        return Intent.SET_GOAL, delta

    return Intent.CHITCHAT, delta


def missing_prereqs(goal: str, known: set[str]) -> list[str]:
    """Returns prerequisites for *goal* that the user doesn't already know."""
    from utils.memory import PREREQ_MAP
    return [p for p in PREREQ_MAP.get(goal, []) if p not in known]
