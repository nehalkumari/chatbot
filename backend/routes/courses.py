"""
courses.py  —  GET /courses
"""

from fastapi import APIRouter, Query, HTTPException
from models.schemas import CourseItem, CoursesResponse
import services.chatbot as chatbot_module  # access _rag dynamically at request time

router = APIRouter()


@router.get("/courses", response_model=CoursesResponse, summary="Search Udemy courses")
async def get_courses(
    query: str = Query(..., description="Search keywords, e.g. 'python machine learning'"),
    limit: int = Query(10, ge=1, le=50, description="Number of results to return"),
):
    """
    Retrieve top-matching Udemy courses using TF-IDF similarity.

    - **query**: Skill/topic keywords to search for.
    - **limit**: Max number of courses to return (1-50).
    """
    if not query.strip():
        raise HTTPException(status_code=422, detail="Query cannot be empty.")

    if _rag is None:
        raise HTTPException(status_code=503, detail="Course index not ready yet.")

    raw = _rag.retrieve(query.strip(), top_k=limit)

    courses = [
        CourseItem(
            title=c["title"],
            subject=c.get("subject", ""),
            level=c.get("level", "All Levels"),
            price=c.get("price", 0),
            subscribers=c.get("subscribers", 0),
            url=c.get("url", ""),
        )
        for c in raw
    ]

    return CoursesResponse(query=query, results=courses)
