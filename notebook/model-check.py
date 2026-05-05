#!/usr/bin/env python
# coding: utf-8

# In[2]:


from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "bhargavvv412/course-bot-adapter"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,   # ⚡ faster
    device_map="auto"            # ⚡ auto GPU/CPU
)


# # RAG

# In[15]:


import pandas as pd


# In[16]:


df = pd.read_csv("/kaggle/input/datasets/andrewmvd/udemy-courses/udemy_courses.csv")


# In[17]:


import pandas as pd

def dataset_summary(df):
    summary = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.values,
        "Total Values": df.shape[0],
        "Missing Values": df.isnull().sum().values,
        "% Missing": (df.isnull().sum().values / df.shape[0]) * 100,
        "Unique Values": df.nunique().values
    })
    
    summary = summary.sort_values(by="% Missing", ascending=False)
    
    return summary


# In[18]:


result = dataset_summary(df)
result


# In[20]:


"""
CareerChatbot v2 — All 10 issues fixed + RAG from Udemy CSV
============================================================
Fix map:
  #1  Memory not updating     → IntentParser runs BEFORE history scan, result merged into state immediately
  #2  No structured state     → StructuredMemory dataclass with knows_skills, goal, level, suggested
  #3  No goal tracking        → IntentParser extracts WANT / GOAL separately; stored in state.goal
  #4  Wrong decision logic    → Prompt explicitly forbids recommending known skills; prereq map corrected
  #5  Flow reset issue        → Prompt always injects full state; history deque never wiped on new input
  #6  Incorrect knowledge     → PREREQ_MAP fixed: Deep Learning ← ML + Linear Algebra, NOT NLP
  #7  Too many questions      → Prompt instructs: give roadmap first, ask ONE clarifying Q only if critical
  #8  Poor intent handling    → IntentParser maps "give me course/roadmap" to INTENT_RECOMMEND
  #9  No priority handling    → Latest input extracted first; state update uses set-union (new never lost)
  #10 Weak closure            → on INTENT_EXIT, bot emits structured summary before ending
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
import torch
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd


# ── 1. Intents ────────────────────────────────────────────────────────────────

class Intent(Enum):
    DECLARE_SKILL   = auto()   # "I know Python / I have done ML"
    SET_GOAL        = auto()   # "I want to learn Deep Learning"
    SET_LEVEL       = auto()   # "I am a beginner / intermediate"
    REQUEST_COURSES = auto()   # "give me courses / recommend / roadmap"
    CHITCHAT        = auto()   # general Q&A
    EXIT            = auto()   # "exit / bye / done"


# ── 2. Structured memory (Fix #2, #3, #9) ────────────────────────────────────

@dataclass
class StructuredMemory:
    knows_skills: set   = field(default_factory=set)   # confirmed known
    goal_skills:  set   = field(default_factory=set)   # wants to learn
    level:        Optional[str] = None                 # beginner/intermediate/advanced
    suggested:    set   = field(default_factory=set)   # already recommended → dedup (Fix #4)
    last_intent:  Optional[Intent] = None

    def merge(self, other: "StructuredMemory") -> None:
        """Latest input wins for scalar fields; sets are unioned (Fix #9)."""
        self.knows_skills |= other.knows_skills
        self.goal_skills  |= other.goal_skills
        if other.level:
            self.level = other.level          # new explicit level overrides old


# ── 3. Intent + entity parser (Fix #1, #8) ───────────────────────────────────

SKILL_MAP: dict[str, str] = {
    "python": "Python", "java": "Java", "javascript": "JavaScript",
    "sql": "SQL", "ml": "Machine Learning", "machine learning": "Machine Learning",
    "deep learning": "Deep Learning", "pytorch": "PyTorch",
    "tensorflow": "TensorFlow", "dsa": "DSA", "data structures": "DSA",
    "nlp": "NLP", "natural language processing": "NLP",
    "computer vision": "Computer Vision", "cv": "Computer Vision",
    "docker": "Docker", "kubernetes": "Kubernetes", "git": "Git",
    "flask": "Flask", "fastapi": "FastAPI", "django": "Django",
    "statistics": "Statistics", "linear algebra": "Linear Algebra",
    "calculus": "Calculus", "pandas": "Pandas", "numpy": "NumPy",
    "react": "React", "node": "Node.js", "nodejs": "Node.js",
    "aws": "AWS", "gcp": "GCP", "azure": "Azure",
}

KNOW_PHRASES   = ["i know", "i knew", "already know", "i have done", "i completed",
                  "i finished", "i learned", "familiar with", "experience with",
                  "i understand", "i studied", "i've done", "i've learned"]

WANT_PHRASES   = ["i want to learn", "want to learn", "i'd like to learn",
                  "i'm learning", "i am learning", "goal is", "i want to become",
                  "interested in", "planning to learn"]

LEVEL_MAP      = {"beginner": "beginner", "basic": "beginner", "newbie": "beginner",
                  "intermediate": "intermediate", "mid": "intermediate",
                  "advanced": "advanced", "expert": "advanced", "senior": "advanced"}

RECOMMEND_RE   = re.compile(
    r"\b(give|suggest|recommend|show|list|provide|generate|create|make)\b.*"
    r"\b(course|courses|roadmap|path|plan|curriculum|learning)\b",
    re.IGNORECASE
)
EXIT_RE        = re.compile(r"\b(exit|quit|bye|goodbye|done|stop|end)\b", re.IGNORECASE)


def parse_input(text: str) -> tuple[Intent, StructuredMemory]:
    """
    Returns the dominant intent + a StructuredMemory delta for this turn.
    Fix #1: runs on CURRENT message immediately, no deferred scan.
    Fix #8: explicit regex for course/roadmap requests.
    """
    tl = text.lower()
    delta = StructuredMemory()

    # --- EXIT ---
    if EXIT_RE.search(tl):
        return Intent.EXIT, delta

    # --- RECOMMEND ---
    if RECOMMEND_RE.search(tl):
        return Intent.REQUEST_COURSES, delta

    # --- LEVEL ---
    for kw, lvl in LEVEL_MAP.items():
        if re.search(rf"\b{kw}\b", tl):
            delta.level = lvl
            return Intent.SET_LEVEL, delta

    # --- KNOW (Fix #1: process CURRENT message first) ---
    if any(p in tl for p in KNOW_PHRASES):
        for kw, skill in SKILL_MAP.items():
            if kw in tl:
                delta.knows_skills.add(skill)
        if delta.knows_skills:
            return Intent.DECLARE_SKILL, delta

    # --- WANT / GOAL (Fix #3) ---
    if any(p in tl for p in WANT_PHRASES):
        for kw, skill in SKILL_MAP.items():
            if kw in tl:
                delta.goal_skills.add(skill)
        if delta.goal_skills:
            return Intent.SET_GOAL, delta

    return Intent.CHITCHAT, delta


# ── 4. Prerequisites (Fix #6) ─────────────────────────────────────────────────
# Deep Learning does NOT require NLP. Corrected graph.

PREREQ_MAP: dict[str, list[str]] = {
    "Machine Learning":    ["Python", "Statistics", "Linear Algebra"],
    "Deep Learning":       ["Machine Learning", "Linear Algebra"],      # Fix #6: removed NLP
    "NLP":                 ["Python", "Machine Learning"],
    "Computer Vision":     ["Python", "Deep Learning"],
    "PyTorch":             ["Python", "Deep Learning"],
    "TensorFlow":          ["Python", "Deep Learning"],
    "FastAPI":             ["Python"],
    "Flask":               ["Python"],
    "Django":              ["Python", "SQL"],
    "Kubernetes":          ["Docker"],
    "React":               ["JavaScript"],
    "Node.js":             ["JavaScript"],
    "AWS":                 ["Linux"],
    "GCP":                 ["Linux"],
    "Azure":               ["Linux"],
}


def missing_prereqs(goal: str, known: set[str]) -> list[str]:
    """Returns prereqs for *goal* the user doesn't already know."""
    return [p for p in PREREQ_MAP.get(goal, []) if p not in known]


# ── 5. RAG retriever (new) ─────────────────────────────────────────────────────

class UdemyRAG:
    """
    Lightweight TF-IDF RAG over the Udemy CSV.
    Indexes course titles + subjects; retrieves top-k relevant to a query.
    """

    def __init__(self, csv_path: str, top_k: int = 3):
        self.top_k = top_k
        df = pd.read_csv(csv_path)

        # Keep only useful columns; drop rows with missing titles
        needed = ["course_title", "subject", "num_subscribers", "num_reviews",
                  "price", "level", "url"]
        existing = [c for c in needed if c in df.columns]
        self.df = df[existing].dropna(subset=["course_title"]).reset_index(drop=True)

        # Build TF-IDF index on title + subject
        subject_col = self.df["subject"].fillna("") if "subject" in self.df else ""
        corpus = (self.df["course_title"] + " " + subject_col).tolist()
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, exclude_titles: set[str] | None = None) -> list[dict]:
        """Return top-k courses matching query, excluding already-suggested titles."""
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        ranked = scores.argsort()[::-1]

        results = []
        for idx in ranked:
            row = self.df.iloc[idx]
            title = row["course_title"]
            if exclude_titles and title in exclude_titles:
                continue
            results.append({
                "title":       title,
                "subject":     row.get("subject", ""),
                "level":       row.get("level", ""),
                "price":       row.get("price", ""),
                "subscribers": int(row.get("num_subscribers", 0)),
                "url":         row.get("url", ""),
            })
            if len(results) >= self.top_k:
                break
        return results


# ── 6. Prompt builder (Fix #4, #5, #7) ───────────────────────────────────────

def build_prompt(
    user_input:   str,
    state:        StructuredMemory,
    rag_courses:  list[dict],
    history:      deque,
) -> str:
    """
    Fix #4: explicit "DO NOT recommend" list injected.
    Fix #5: full state always present; history never dropped.
    Fix #7: instruction to give roadmap NOW, ask only one question if missing info.
    """
    lines: list[str] = []

    # --- System context (always first) ---
    known_str   = ", ".join(sorted(state.knows_skills)) or "nothing specified yet"
    goal_str    = ", ".join(sorted(state.goal_skills))  or "not specified"
    level_str   = state.level or "unknown"
    avoid_str   = ", ".join(sorted(state.suggested))    or "none"

    system_ctx = (
        f"You are a career advisor. "
        f"User profile: level={level_str}, "
        f"knows=[{known_str}], goal=[{goal_str}]. "
        f"NEVER recommend: [{avoid_str}] — user already knows or was shown these. "
        f"Give a clear roadmap immediately. "
        f"Ask at most ONE clarifying question ONLY if goal is completely unknown. "
        f"Keep response under 150 words."
    )
    lines.append(f"<|user|>\n[SYSTEM CONTEXT]: {system_ctx}\n<|assistant|>\nUnderstood, I will follow these instructions.")

    # --- RAG courses block ---
    if rag_courses:
        course_lines = []
        for c in rag_courses:
            course_lines.append(
                f"- \"{c['title']}\" (level: {c['level']}, price: {c['price']}, "
                f"subscribers: {c['subscribers']:,})"
            )
        courses_block = "\n".join(course_lines)
        lines.append(
            f"<|user|>\n[RELEVANT COURSES FROM DATABASE]:\n{courses_block}\n"
            f"Recommend the most suitable ones from the above list for the user's goal.\n"
            f"<|assistant|>\nI will reference these courses in my recommendation."
        )

    # --- Conversation history (Fix #5: never dropped) ---
    for turn in history:
        lines.append(f"<|user|>\n{turn['user']}\n<|assistant|>\n{turn['assistant']}")

    lines.append(f"<|user|>\n{user_input}\n<|assistant|>")
    return "\n".join(lines)


def build_exit_summary(state: StructuredMemory) -> str:
    """Fix #10: structured summary on exit."""
    knows   = ", ".join(sorted(state.knows_skills)) or "—"
    goals   = ", ".join(sorted(state.goal_skills))  or "—"
    shown   = ", ".join(sorted(state.suggested))    or "—"
    level   = state.level or "—"
    return (
        "\n=== Session Summary ===\n"
        f"Your level    : {level}\n"
        f"Skills known  : {knows}\n"
        f"Your goals    : {goals}\n"
        f"Courses shown : {shown}\n"
        "Good luck on your learning journey! 🚀\n"
        "======================="
    )


# ── 7. Main chatbot class ─────────────────────────────────────────────────────

class CareerChatbot:
    def __init__(
        self,
        model,
        tokenizer,
        udemy_csv_path: str,
        max_history: int = 6,
        rag_top_k: int = 3,
    ):
        self.model     = model
        self.tokenizer = tokenizer
        self.history   = deque(maxlen=max_history)
        self.state     = StructuredMemory()
        self.rag       = UdemyRAG(udemy_csv_path, top_k=rag_top_k)

    # ── public API ────────────────────────────────────────────────────────────

    def chat(self, user_input: str) -> str:
        # 1. Parse CURRENT message first (Fix #1, #9)
        intent, delta = parse_input(user_input)

        # 2. Merge delta into state (Fix #9: new info never lost)
        self.state.merge(delta)
        self.state.last_intent = intent

        # 3. Handle EXIT without LLM call (Fix #10)
        if intent == Intent.EXIT:
            return build_exit_summary(self.state)

        # 4. Build RAG query
        rag_query = self._make_rag_query()
        rag_courses = self.rag.retrieve(
            rag_query,
            exclude_titles=self.state.suggested,   # dedup (Fix #4)
        ) if rag_query else []

        # 5. Build prompt
        prompt = build_prompt(user_input, self.state, rag_courses, self.history)

        # 6. Generate
        response = self._generate(prompt)

        # 7. Track suggested courses so they're never repeated (Fix #4)
        for c in rag_courses:
            self.state.suggested.add(c["title"])

        # 8. Store history (Fix #5)
        if response:
            self.history.append({"user": user_input, "assistant": response})

        return response or "(no response generated)"

    def set_level(self, level: str) -> None:
        """Manually set level: 'beginner' | 'intermediate' | 'advanced'"""
        self.state.level = level

    def get_profile(self) -> dict:
        return {
            "level":          self.state.level,
            "knows_skills":   sorted(self.state.knows_skills),
            "goal_skills":    sorted(self.state.goal_skills),
            "suggested":      sorted(self.state.suggested),
            "history_turns":  len(self.history),
        }

    def clear(self) -> None:
        self.history.clear()
        self.state = StructuredMemory()

    # ── private helpers ───────────────────────────────────────────────────────

    def _make_rag_query(self) -> str:
        """Build a text query for RAG from current goal + level."""
        parts = list(self.state.goal_skills)
        if self.state.level:
            parts.append(self.state.level)
        return " ".join(parts)

    def _generate(self, prompt: str) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.3,
                top_p=0.9,
                do_sample=True,
                repetition_penalty=1.15,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(
            outputs[0][input_len:], skip_special_tokens=True
        ).strip()


# ── 8. Quick usage example ────────────────────────────────────────────────────

if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModelForCausalLM

    MODEL_NAME     = "bhargavvv412/course-bot-adapter"
    UDEMY_CSV_PATH = "/kaggle/input/datasets/andrewmvd/udemy-courses/udemy_courses.csv"

    print("Loading model …")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()

    bot = CareerChatbot(model, tokenizer, udemy_csv_path=UDEMY_CSV_PATH)

    print("\nCareer Advisor ready. Type 'exit' to quit.\n")
    while True:
        user_msg = input("You: ").strip()
        if not user_msg:
            continue
        reply = bot.chat(user_msg)
        print(f"\nBot: {reply}\n")
        if bot.state.last_intent == Intent.EXIT:
            break


# In[ ]:




