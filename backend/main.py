"""
main.py
-------
FastAPI application entry point.

Endpoints:
  POST  /chat          — chat with the career advisor
  POST  /chat/new      — create a new session id
  DELETE /chat/{id}    — clear a session
  GET   /courses       — search Udemy courses by keyword
  GET   /health        — health check
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load .env before importing services that read env vars
load_dotenv()

from services import chatbot
from routes.chat import router as chat_router
from routes.courses import router as courses_router


# ---- Lifespan: build RAG index at startup -----------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build TF-IDF index on startup (takes ~2s for 3,678 courses)."""
    csv_path = os.getenv("UDEMY_CSV_PATH", "../dataset/udemy_courses.csv")
    top_k    = int(os.getenv("RAG_TOP_K", "3"))
    print(f"[startup] Building RAG index from: {csv_path}")
    chatbot.init_rag(csv_path=csv_path, top_k=top_k)
    print("[startup] RAG index ready.")
    yield
    print("[shutdown] Goodbye!")


# ---- App factory ------------------------------------------------------------

app = FastAPI(
    title="Career Chatbot API",
    description=(
        "AI-powered career advisor that recommends Udemy courses "
        "based on your skills and learning goals."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow the Next.js dev server and any production origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Routes -----------------------------------------------------------------

app.include_router(chat_router,    tags=["Chat"])
app.include_router(courses_router, tags=["Courses"])


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok", "version": "1.0.0"}
