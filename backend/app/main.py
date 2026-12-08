from contextlib import asynccontextmanager
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import (
    auth_routes,
    audit_log_routes,
    case_routes,
    events,
    health_routes,
    live_routes,
    note_routes,
    question_marker_routes,
    report_routes,
    session_routes,
    system_routes,
    user_routes,
)
from app.api.responses import error_response
from app.config import API_PREFIX, APP_NAME
from app.database import create_database_tables


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_database_tables()
    yield


app = FastAPI(title=APP_NAME, lifespan=lifespan)


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response(message=str(exc.detail)),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content=error_response(
            message="Request validation failed",
            data=exc.errors(),
        ),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content=error_response(message="Internal server error"),
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(health_routes.router)
app.include_router(auth_routes.router, prefix=API_PREFIX)
app.include_router(audit_log_routes.router, prefix=API_PREFIX)
app.include_router(case_routes.router, prefix=API_PREFIX)
app.include_router(session_routes.router, prefix=API_PREFIX)
app.include_router(events.router, prefix=API_PREFIX)
app.include_router(live_routes.router, prefix=API_PREFIX)
app.include_router(question_marker_routes.router, prefix=API_PREFIX)
app.include_router(note_routes.router, prefix=API_PREFIX)
app.include_router(report_routes.router, prefix=API_PREFIX)
app.include_router(user_routes.router, prefix=API_PREFIX)
app.include_router(system_routes.router, prefix=API_PREFIX)


def mount_frontend_if_available() -> None:
    frontend_dist = os.getenv("FRONTEND_DIST_DIR")
    if not frontend_dist:
        return

    dist_path = Path(frontend_dist).resolve()
    index_path = dist_path / "index.html"
    if not index_path.exists():
        return

    assets_path = dist_path / "assets"
    mediapipe_path = dist_path / "mediapipe"
    if assets_path.exists():
        app.mount("/assets", StaticFiles(directory=assets_path), name="desktop-assets")
    if mediapipe_path.exists():
        app.mount("/mediapipe", StaticFiles(directory=mediapipe_path), name="desktop-mediapipe")

    @app.get("/")
    def serve_frontend_root():
        return FileResponse(index_path, headers={"Cache-Control": "no-store"})

    @app.get("/{full_path:path}")
    def serve_frontend_route(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        return FileResponse(index_path, headers={"Cache-Control": "no-store"})


mount_frontend_if_available()
