from fastapi import APIRouter

from app.api.responses import success_response


router = APIRouter(tags=["health"])


@router.get("/health")
def health_check():
    return success_response(
        data={"phase": "Sprint 1 foundation"},
        message="FastAPI backend is running",
    )
