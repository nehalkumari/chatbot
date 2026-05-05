"""
schemas.py
──────────
Pydantic request / response models for the FastAPI endpoints.
"""

from typing import Optional
from pydantic import BaseModel, Field


# ── Chat endpoint ────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique session identifier (UUID)")
    message: str    = Field(..., description="User's message text")
    messages: list[dict] = Field(default=[], description="Full conversation history from client")


class CourseItem(BaseModel):
    title:       str
    subject:     str
    level:       str
    price:       str | int | float
    subscribers: int
    url:         str


class ChatResponse(BaseModel):
    session_id:  str
    reply:       str
    intent:      str
    courses:     list[CourseItem] = []
    suggestions: list[str]        = []
    profile:     dict             = {}


# ── Courses endpoint ─────────────────────────────────────────────────────────

class CoursesRequest(BaseModel):
    query: str
    limit: int = 10


class CoursesResponse(BaseModel):
    query:   str
    results: list[CourseItem]
