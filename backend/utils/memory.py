"""
memory.py
─────────
Shared data structures extracted from the notebook:
  - Intent enum
  - StructuredMemory dataclass
  - SKILL_MAP, PREREQ_MAP, LEVEL_MAP
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


# ── 1. Intents ──────────────────────────────────────────────────────────────

class Intent(Enum):
    GREETING        = auto()   # "hi / hello / hey / good morning"
    DECLARE_SKILL   = auto()   # "I know Python / I have done ML"
    SET_GOAL        = auto()   # "I want to learn Deep Learning"
    SET_LEVEL       = auto()   # "I am a beginner / intermediate"
    REQUEST_COURSES = auto()   # "give me courses / recommend / roadmap"
    PRICE_FILTER    = auto()   # "cheapest / under 50 / free"
    CHITCHAT        = auto()   # general Q&A
    OFF_TOPIC       = auto()   # jokes, weather, etc
    IDENTITY        = auto()   # who made you
    EXIT            = auto()   # "exit / bye / done"


# ── 2. Structured memory ────────────────────────────────────────────────────

@dataclass
class StructuredMemory:
    knows_skills: set   = field(default_factory=set)   # confirmed known
    goal_skills:  set   = field(default_factory=set)   # wants to learn
    level:        Optional[str] = None                 # beginner/intermediate/advanced
    price_max:    Optional[float] = None               # max price
    sort_by:      Optional[str] = None                 # e.g., "price"
    suggested:    set   = field(default_factory=set)   # already recommended → dedup
    last_intent:  Optional[Intent] = None

    def merge(self, other: "StructuredMemory") -> None:
        """Latest input wins for scalar fields; sets are unioned."""
        self.knows_skills |= other.knows_skills
        self.goal_skills  |= other.goal_skills
        if other.level:
            self.level = other.level  # new explicit level overrides old
        if other.price_max is not None:
            self.price_max = other.price_max
        if other.sort_by is not None:
            self.sort_by = other.sort_by


# ── 3. Skill / Level / Prerequisite maps ────────────────────────────────────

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
    "web development": "Web Development", "html": "HTML", "css": "CSS",
    "data science": "Data Science", "r": "R", "excel": "Excel",
}

LEVEL_MAP: dict[str, str] = {
    "beginner": "beginner", "basic": "beginner", "newbie": "beginner",
    "intermediate": "intermediate", "mid": "intermediate",
    "advanced": "advanced", "expert": "advanced", "senior": "advanced",
}

PREREQ_MAP: dict[str, list[str]] = {
    "Machine Learning":    ["Python", "Statistics", "Linear Algebra"],
    "Deep Learning":       ["Machine Learning", "Linear Algebra"],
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
    "Data Science":        ["Python", "Statistics"],
}
