import os
import multiprocessing
import sys
from pathlib import Path


def get_app_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


BASE_DIR = get_app_base_dir()
RUNTIME_DIR = Path(os.getenv("APP_RUNTIME_DIR", BASE_DIR / "runtime")).resolve()
RESOURCE_ROOT = Path(os.getenv("APP_RESOURCE_ROOT", BASE_DIR)).resolve()
FRONTEND_DIST_DIR = Path(
    os.getenv("FRONTEND_DIST_DIR", RESOURCE_ROOT / "frontend" / "dist")
).resolve()

RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("DESKTOP_APP", "1")
os.environ.setdefault("APP_RUNTIME_DIR", str(RUNTIME_DIR))
os.environ.setdefault("APP_RESOURCE_ROOT", str(RESOURCE_ROOT))
os.environ.setdefault("APP_MEDIA_DIR", str(RUNTIME_DIR / "media"))
os.environ.setdefault("DATABASE_URL", f"sqlite:///{(RUNTIME_DIR / 'app.db').as_posix()}")
os.environ.setdefault("SECRET_KEY", "desktop-local-review-support-key")
os.environ.setdefault("FRONTEND_DIST_DIR", str(FRONTEND_DIST_DIR))

import uvicorn


def main() -> None:
    host = os.getenv("DESKTOP_HOST", "127.0.0.1")
    port = int(os.getenv("DESKTOP_PORT", "8765"))
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        log_level=os.getenv("DESKTOP_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
