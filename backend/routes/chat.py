"""
chat.py  —  POST /chat
"""

from fastapi import APIRouter, HTTPException
from models.schemas import ChatRequest, ChatResponse, CourseItem
from services import chatbot

router = APIRouter()


@router.post("/chat", response_model=ChatResponse, summary="Send a message to the career chatbot")
async def chat(req: ChatRequest):
    """
    Send a message and receive a chatbot reply with optional course recommendations.

    - **session_id**: Unique identifier for the conversation session (generate a UUID on the client).
    - **message**: The user's message text.
    """
    if not req.message.strip():
        raise HTTPException(status_code=422, detail="Message cannot be empty.")

    result = chatbot.process_message(req.session_id, req.message.strip(), req.messages)

    # Convert raw course dicts to CourseItem models
    courses = [
        CourseItem(
            title=c["title"],
            subject=c.get("subject", ""),
            level=c.get("level", "All Levels"),
            price=c.get("price", 0),
            subscribers=c.get("subscribers", 0),
            url=c.get("url", ""),
        )
        for c in result.get("courses", [])
    ]

    return ChatResponse(
        session_id=req.session_id,
        reply=result["reply"],
        intent=result["intent"],
        courses=courses,
        suggestions=result.get("suggestions", []),
        profile=result.get("profile", {}),
    )


@router.post("/chat/new", summary="Create a new session ID")
async def new_session():
    """Returns a fresh session_id to use with /chat."""
    return {"session_id": chatbot.new_session_id()}


@router.delete("/chat/{session_id}", summary="Clear a session")
async def delete_session(session_id: str):
    """Clears the conversation history and memory for a session."""
    chatbot.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}
