"""
llm_client.py
─────────────
HuggingFace model loader with a rule-based fallback for CPU-only environments.

Set USE_LLM=true in .env to load the fine-tuned model (requires GPU + 16GB RAM).
When USE_LLM=false (default), the rule-based fallback generates responses instantly.
"""

from __future__ import annotations

import os
import re
import random
from typing import Optional

USE_LLM = os.getenv("USE_LLM", "false").lower() == "true"
MODEL_NAME = os.getenv("MODEL_NAME", "bhargavvv412/course-bot-adapter")


# ── Rule-based fallback response generator ────────────────────────────────────

_TEMPLATES = {
    "GREETING": [
        "Hi! I'm your AI Career Advisor. 👋 Tell me what skills you know and what you want to learn — I'll recommend the perfect courses for your journey!",
        "Hey there! 😊 I'm here to help you level up your career. What are you looking to learn today?",
        "Hello! Great to meet you. I'm your personal AI Career Advisor — tell me your goals and I'll find the best Udemy courses for you! 🚀",
    ],
    "DECLARE_SKILL": [
        "Nice! {skills} is a great foundation to build on. 💪 What do you want to learn next?",
        "Awesome — {skills} gives you a solid head start! What's your next learning goal?",
        "Got it! I've noted {skills} in your profile. What would you like to level up to next? 🎯",
    ],
    "SET_GOAL": [
        "Great choice! {goals} is super in-demand right now. 🔥",
        "Love that goal! {goals} can really accelerate your career. Let me find the best courses for you! 🎯",
        "Perfect! Learning {goals} will open a lot of doors. Here are some excellent courses to get you started:",
    ],
    "SET_LEVEL": [
        "Got it — {level} level noted! I'll make sure the courses I recommend match your experience. 👍",
        "Perfect, {level} level it is! That helps me pick the most suitable courses for you.",
    ],
    "REQUEST_COURSES": [
        "Sure thing! Here are the top courses I found for you: 🎓",
        "Absolutely! Here are some great matches for your learning journey:",
        "Here are my handpicked recommendations for you — these are highly rated! ⭐",
    ],
    "PRICE_FILTER": [
        "I've filtered the courses by price for you! 💸",
        "Here are some great budget-friendly options:",
        "Got it! These courses fit your price criteria:",
    ],
    "CHITCHAT": [
        "I'm your AI Career Advisor! Tell me what skills you have and what you'd like to learn — I'll find the perfect courses for you. 🚀",
        "Happy to help! To point you in the right direction, what skill or topic are you most interested in?",
        "That's interesting! What would you like to learn or improve on? I can find great Udemy courses for almost any tech topic.",
    ],
    "EXIT": [
        "It was great chatting with you! Best of luck on your learning journey! 🚀✨",
        "Goodbye! Keep learning and growing! 🌟",
    ],
    "IDENTITY": [
        "I was built by Haronex 🛠️ — a developer passionate about making learning more accessible through AI.",
    ],
    "OFF_TOPIC": [
        "Ha! I wish I could help with that 😄 But I'm laser-focused on finding you the perfect courses. What do you want to learn today?",
    ],
    "DEFAULT": [
        "Tell me about your learning goals and I'll find the best courses for you!",
    ],
}

# Suggestions to show after each response based on intent/context
_SUGGESTIONS = {
    "GREETING": [
        "I know Python",
        "I want to learn Machine Learning",
        "I'm a complete beginner",
    ],
    "DECLARE_SKILL": [
        "I want to learn {next_goal}",
        "What courses do you recommend?",
        "I'm a beginner",
    ],
    "SET_GOAL": [
        "Complete beginner",
        "I know some basics",
        "I'm intermediate",
    ],
    "SET_LEVEL": [
        "Show me the courses",
        "What's the best course for me?",
        "Which one is cheapest?",
    ],
    "REQUEST_COURSES": [
        "Which one is cheapest?",
        "Which has the most students?",
        "Show me more courses",
    ],
    "PRICE_FILTER": [
        "Show me intermediate courses",
        "Which has the most students?",
        "I want to learn something else",
    ],
    "CHITCHAT": [
        "I want to learn Python",
        "Suggest Data Science courses",
        "I know JavaScript",
    ],
    "DEFAULT": [
        "I want to learn Python",
        "Suggest Machine Learning courses",
        "I'm a beginner",
    ],
}

# Clarifying question when user sets a goal but level is unknown
_LEVEL_CLARIFY = (
    "Before I recommend, quick question — are you a complete beginner, "
    "do you have some basics already, or would you call yourself intermediate? 🤔"
)
_LEVEL_CLARIFY_SUGGESTIONS = ["Complete beginner", "I know some basics", "I'm intermediate"]


def _dynamic_suggestions(intent: str, state_dict: dict) -> list[str]:
    """
    Build 3 context-aware suggestion chips based on current intent and user state.
    """
    if intent == "GREETING":
        return ["I want to learn Python", "Suggest Data Science courses", "I'm a complete beginner"]

    goals = list(state_dict.get("goal_skills", []))
    knows = list(state_dict.get("knows_skills", []))

    topic = ""
    if goals:
        topic = goals[0].lower()
    elif knows:
        topic = knows[0].lower()

    if "ml" in topic or "machine learning" in topic:
        return ["Show beginner ML courses", "ML under $50", "What's after ML?"]
    elif "python" in topic:
        return ["Django courses", "Python for data science", "Best Python projects"]
    elif topic:
        original_topic = goals[0] if goals else knows[0]
        return [f"Show beginner {original_topic} courses", f"{original_topic} under $50", f"What's after {original_topic}?"]

    pool = _SUGGESTIONS.get(intent, _SUGGESTIONS["DEFAULT"])
    filled = []
    for s in pool:
        if "{next_goal}" in s:
            s = "What should I learn next?"
        filled.append(s)

    return filled[:3]


def rule_based_response(
    intent: str,
    state_dict: dict,
    rag_courses: list[dict],
) -> tuple[str, list[str]]:
    """
    Fast rule-based response generator — no GPU needed.
    Used when USE_LLM=false.
    Returns (reply_text, suggestions_list).
    """
    # ── GREETING: warm welcome, no courses ──────────────────────────────────
    if intent == "GREETING":
        reply = random.choice(_TEMPLATES["GREETING"])
        suggestions = _SUGGESTIONS["GREETING"]
        return reply, suggestions

    templates = _TEMPLATES.get(intent, _TEMPLATES["DEFAULT"])
    template = random.choice(templates)

    goals = ", ".join(state_dict.get("goal_skills", [])) or "your goals"
    skills = ", ".join(state_dict.get("knows_skills", [])) or "your skills"
    level = state_dict.get("level") or "your current"

    reply = template.format(goals=goals, skills=skills, level=level)

    # ── If goal is set but level is unknown → ask clarifying question ───────
    if (
        intent in ("SET_GOAL", "REQUEST_COURSES")
        and state_dict.get("goal_skills")
        and not state_dict.get("level")
        and not rag_courses
    ):
        reply = (
            f"Great choice! {goals} is a fantastic skill to pick up. 🔥\n\n"
            + _LEVEL_CLARIFY
        )
        return reply, _LEVEL_CLARIFY_SUGGESTIONS

    # ── If courses were expected but NONE were found ─────────────────────────
    if intent in ("SET_GOAL", "SET_LEVEL", "REQUEST_COURSES", "PRICE_FILTER") and not rag_courses:
        if state_dict.get("price_max") is not None and intent == "PRICE_FILTER":
            reply = f"I couldn't find any courses under ${state_dict['price_max']}. Try a different price or topic!"
        else:
            reply = f"I couldn't find any courses matching '{goals}' right now. 😔 What else would you like to learn?"
        return reply, ["Suggest Python courses", "Suggest Web Dev courses", "Start over"]

    # ── Append natural course intro if courses were found ────────────────────
    if rag_courses and intent in ("SET_GOAL", "SET_LEVEL", "REQUEST_COURSES", "CHITCHAT", "PRICE_FILTER"):
        if intent != "PRICE_FILTER":
            reply += "\n\nHere are some great courses I found for you! 🎯"

    suggestions = _dynamic_suggestions(intent, state_dict)
    return reply, suggestions


# ── HuggingFace LLM (lazy-loaded) ─────────────────────────────────────────────

_model = None
_tokenizer = None


def _load_model():
    """Lazy-load the fine-tuned model on first call."""
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f"[LLM] Loading model: {MODEL_NAME} …")
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    _model.eval()
    print("[LLM] Model loaded ✓")
    return _model, _tokenizer


def generate_response(prompt: str) -> str:
    """Generate a response using the fine-tuned LLM."""
    import torch

    model, tokenizer = _load_model()
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.15,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    return tokenizer.decode(
        outputs[0][input_len:], skip_special_tokens=True
    ).strip()
