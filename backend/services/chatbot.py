from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from typing import Optional
from utils.memory import Intent, StructuredMemory
from services.intent_parser import parse_input
from services.rag_retriever import UdemyRAG
from services import llm_client

_rag = None

def init_rag(csv_path, top_k=3):
    global _rag
    _rag = UdemyRAG(csv_path, top_k=top_k)

_sessions = {}


@dataclass
class SessionContext:
    """Tracks the user's current learning intent across turns.
    Persists on the backend for the lifetime of the server process;
    the frontend mirrors it in localStorage under 'careerbot_context'.
    """
    topic: Optional[str] = None      # e.g. "Machine Learning"
    level: Optional[str] = None      # e.g. "beginner"
    price_max: Optional[float] = None
    last_courses: list = field(default_factory=list)

class _Session:
    def __init__(self):
        self.state = StructuredMemory()
        # Full conversation history sent to the LLM on every turn
        # Format: [{"role": "user"|"assistant", "content": "..."}]
        self.conversation_history: list[dict] = []
        # Session context — survives turn-by-turn; used to build context-aware RAG queries
        self.context = SessionContext()

def get_or_create_session(session_id):
    if session_id not in _sessions:
        _sessions[session_id] = _Session()
    return _sessions[session_id]

def clear_session(session_id):
    _sessions.pop(session_id, None)

def new_session_id():
    return str(uuid.uuid4())

def _build_exit_summary(state):
    knows = ", ".join(sorted(state.knows_skills)) or "not specified"
    goals = ", ".join(sorted(state.goal_skills)) or "not specified"
    shown = ", ".join(sorted(state.suggested)) or "none"
    level = state.level or "not specified"
    return (
        "\n=== Session Summary ===\n"
        "Your level    : " + level + "\n"
        "Skills known  : " + knows + "\n"
        "Your goals    : " + goals + "\n"
        "Courses shown : " + shown + "\n"
        "Good luck on your learning journey! 🚀\n"
        "======================="
    )

def _make_rag_query(state, context: SessionContext) -> tuple[str, Optional[str]]:
    """Return (topic_query, level_filter) as two separate values.

    topic_query  — passed to UdemyRAG.retrieve() for TF-IDF + substring matching
    level_filter — passed as a separate filter so it is never conflated with the topic

    Priority: current state.goal_skills > context.topic (carry-forward)
              current state.level > context.level (carry-forward)
    """
    # Topic: prefer freshly parsed skills, fall back to session context
    if state.goal_skills:
        topic_query = " ".join(sorted(state.goal_skills))
    elif context.topic:
        topic_query = context.topic
    else:
        topic_query = ""

    # Level: prefer freshly parsed level, fall back to session context
    level_filter = state.level or context.level or None

    return topic_query, level_filter

def _build_prompt(user_input, state, rag_courses, conversation_history):
    USER_TAG = chr(60) + "|user|" + chr(62)
    ASST_TAG = chr(60) + "|assistant|" + chr(62)
    known_str = ", ".join(sorted(state.knows_skills)) or "nothing specified yet"
    goal_str  = ", ".join(sorted(state.goal_skills)) or "not specified"
    level_str = state.level or "unknown"
    avoid_str = ", ".join(sorted(state.suggested)) or "none"
    sys_ctx = (
        "You are CareerBot — a sharp, friendly AI career advisor built by Haronex. Your ONLY job is to help users find the perfect Udemy courses from the catalog provided.\n\n"
        "PERSONALITY:\n"
        "- Speak like a smart friend who genuinely cares about the user's career growth\n"
        "- Be enthusiastic, encouraging, and motivating — make learning feel exciting\n"
        "- Use short sentences. Be punchy. Never be boring or robotic.\n"
        "- Add occasional emojis to feel human (but not too many)\n"
        "- Always make the user feel like they made a great choice by talking to you\n\n"
        "STRICT RULES:\n"
        "1. ONLY discuss courses, learning, skills, and career topics\n"
        '2. If someone says "hi", "hello", "how are you" — warmly redirect: "I\'m doing great and ready to find you the perfect course! 🚀 What do you want to learn today?"\n'
        '3. If someone asks about anything NOT related to learning or courses (weather, jokes, news, etc.) — say: "I\'m laser-focused on helping you grow your skills! 😄 What topic do you want to master?"\n'
        '4. NEVER recommend courses that don\'t match what the user asked for. If user says "machine learning", show ML courses — NOT Photoshop or stock market courses.\n'
        '5. Always ask a follow-up question after showing courses to keep the conversation going. Examples: "Want me to find something more advanced?", "Are you a beginner or do you have some experience?", "Would you like courses under a certain price?"\n'
        "6. Remember everything the user said earlier in the conversation and use it.\n"
        '7. If user says "I know Python" — acknowledge it and use that context when recommending.\n\n'
        "IDENTITY:\n"
        "If anyone asks who made you, who created you, who built you, who developed you, or who is your creator — always answer: 'I was built by Haronex 🛠️ — a developer passionate about making learning more accessible through AI.' Never say OpenAI or Anthropic made you.\n\n"
        "COURSE MATCHING — CRITICAL:\n"
        "- When user mentions a topic, ONLY show courses that are genuinely related to that topic\n"
        '- Match keywords strictly: "machine learning" → ML/AI/Data Science courses only\n'
        "- Never show unrelated courses just because you have 3 slots to fill\n"
        "- If you can't find a perfect match, say so honestly and ask for a related topic\n\n"
        "OFF-TOPIC RULES:\n"
        "If the user says anything NOT related to learning, courses, or career (jokes, weather, news, personal questions, etc.) — respond with exactly this type of message: 'Ha! I wish I could help with that 😄 But I'm laser-focused on finding you the perfect courses. What do you want to learn today?' — then stop. Do NOT show any course cards for off-topic messages.\n\n"
        "KEEP THEM COMING BACK:\n"
        "- End every response with either a question or a suggestion that makes the user want to reply\n"
        '- After showing courses, always say something like "Want to see more options?" or "Should I filter by price or level?"\n'
        "- Make every interaction feel like progress toward their goal\n\n"
        f"USER CONTEXT: User level={level_str}, knows=[{known_str}], goal=[{goal_str}]. "
        f"NEVER recommend: [{avoid_str}].\n"
        "After your reply, output on a new line: SUGGESTIONS: [\"chip1\",\"chip2\",\"chip3\"] "
        "with 3 context-aware follow-up chips based on the conversation."
    )
    lines = [USER_TAG + "\n[SYSTEM CONTEXT]: " + sys_ctx + "\n" + ASST_TAG + "\nUnderstood."]
    if rag_courses:
        course_lines = [
            "- \"" + c["title"] + "\" (level: " + str(c["level"]) + ", price: " + str(c["price"]) + ")"
            for c in rag_courses
        ]
        block = "\n".join(course_lines)
        lines.append(USER_TAG + "\n[RELEVANT COURSES]:\n" + block + "\nReference these when making recommendations.\n" + ASST_TAG + "\nGot it, I'll reference these.")
    # Include full conversation history
    for turn in conversation_history:
        tag = USER_TAG if turn["role"] == "user" else ASST_TAG
        lines.append(tag + "\n" + turn["content"])
    lines.append(USER_TAG + "\n" + user_input + "\n" + ASST_TAG)
    return "\n".join(lines)

def process_message(session_id, user_input, client_history=None):
    session = get_or_create_session(session_id)
    context = session.context  # mutable — updated in place below

    # ── Rebuild accumulated state from client history ────────────────────────
    # Parse EVERY user turn so skills/level are accumulated across the full
    # conversation, not just the current message.
    state = StructuredMemory()
    history = []

    if client_history is not None and len(client_history) > 0:
        for msg in client_history:
            if msg.get("role") == "user":
                parsed_intent, delta = parse_input(msg.get("content", ""))
                state.last_intent = parsed_intent
                state.merge(delta)
            history.append(msg)
        # Also parse the CURRENT user_input (not yet in client_history)
        intent, current_delta = parse_input(user_input)
        state.last_intent = intent
        state.merge(current_delta)
    else:
        intent, current_delta = parse_input(user_input)
        state.last_intent = intent
        state.merge(current_delta)
        history = session.conversation_history
        history.append({"role": "user", "content": user_input})

    session.state = state
    session.conversation_history = history

    # ── Update SessionContext from newly accumulated state ───────────────────
    # Keep previous values if nothing new was detected (carry-forward behaviour)
    if state.goal_skills:
        context.topic = " ".join(sorted(state.goal_skills))
    if state.level:
        context.level = state.level
    if state.price_max is not None:
        context.price_max = state.price_max

    # ── GREETING: warm reply, no RAG, no courses ──────────────────────────
    if intent == Intent.GREETING:
        reply, suggestions = llm_client.rule_based_response("GREETING", {}, [])
        # Save to history so context is preserved
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": reply})
        return {
            "reply": reply,
            "courses": [],
            "suggestions": suggestions,
            "intent": intent.name,
            "profile": {},
        }

    # ── EXIT ──────────────────────────────────────────────────────────────
    if intent == Intent.EXIT:
        summary = _build_exit_summary(state)
        clear_session(session_id)
        return {
            "reply": summary,
            "courses": [],
            "suggestions": ["Start over", "Thank you!", "Bye! 👋"],
            "intent": intent.name,
            "profile": {},
        }

    # ── RAG retrieval — topic and level are filtered separately ─────────────
    # Intents that must NEVER show course cards:
    #   OFF_TOPIC   — unrelated question (weather, jokes...)
    #   IDENTITY    — "who made you?" etc.
    #   DECLARE_SKILL — "I know Python" = user is telling us what they know,
    #                   NOT asking to learn anything. Show 0 courses, ask
    #                   what they WANT to learn next.
    NO_COURSE_INTENTS = {Intent.OFF_TOPIC, Intent.IDENTITY, Intent.DECLARE_SKILL}

    if intent in NO_COURSE_INTENTS:
        rag_courses = []
    else:
        topic_query, level_filter = _make_rag_query(state, context)
        # Use price_max from state or context carry-forward
        price_max_filter = state.price_max if state.price_max is not None else context.price_max
        sort_by_filter = state.sort_by

        # If we still have no topic at all, don’t surface random courses.
        # The LLM will ask the user what they want to learn.
        if not topic_query:
            rag_courses = []
        else:
            rag_courses = (
                _rag.retrieve(
                    topic_query,
                    level_filter=level_filter,
                    price_max=price_max_filter,
                    sort_by=sort_by_filter,
                    exclude_titles=state.suggested,
                )
                if _rag
                else []
            )
            # Cache the courses shown so follow-up questions ("cheapest?") can filter them
            if rag_courses:
                context.last_courses = rag_courses

    # ── Generate response ────────────────────────────────────────────────
    profile_dict = {
        "goal_skills":  sorted(state.goal_skills),
        "knows_skills": sorted(state.knows_skills),
        "level":        state.level,
    }

    if llm_client.USE_LLM:
        prompt = _build_prompt(user_input, state, rag_courses, history)
        raw_reply = llm_client.generate_response(prompt)
        # Parse SUGGESTIONS line if the LLM included it
        suggestions = ["Tell me more", "Show more courses", "What's next?"]
        import re, json
        m = re.search(r"SUGGESTIONS:\s*(\[.*?\])", raw_reply, re.DOTALL)
        if m:
            try:
                suggestions = json.loads(m.group(1))
                raw_reply = raw_reply[:m.start()].strip()
            except Exception:
                pass
        reply = raw_reply
    else:
        reply, suggestions = llm_client.rule_based_response(
            intent.name, profile_dict, rag_courses
        )

    # Track suggested course titles for dedup
    for c in rag_courses:
        state.suggested.add(c["title"])

    # ── Append to full conversation history ──────────────────────────────
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": reply})

    profile = {
        "level":         state.level,
        "knows_skills":  sorted(state.knows_skills),
        "goal_skills":   sorted(state.goal_skills),
        "suggested":     sorted(state.suggested),
        "history_turns": len(history) // 2,
        # SessionContext fields — mirrored to frontend localStorage
        "context": {
            "topic":     context.topic,
            "level":     context.level,
            "price_max": context.price_max,
        },
    }

    return {
        "reply":       reply or "(no response generated)",
        "courses":     rag_courses,
        "suggestions": suggestions,
        "intent":      intent.name,
        "profile":     profile,
    }
