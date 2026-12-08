import os
from pathlib import Path

from dotenv import load_dotenv

from app.desktop_paths import get_runtime_dir


# Environment variables keep deployment-specific configuration outside code.
# Loading .env locally prevents sensitive values from being hardcoded and
# accidentally exposed in GitHub commits.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_PATH = PROJECT_ROOT / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


if os.getenv("DESKTOP_APP") == "1":
    DATABASE_URL = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{(get_runtime_dir() / 'app.db').as_posix()}",
    )
    SECRET_KEY = os.getenv("SECRET_KEY", "desktop-local-review-support-key")
else:
    DATABASE_URL = require_env("DATABASE_URL")
    SECRET_KEY = require_env("SECRET_KEY")
DEBUG = os.getenv("DEBUG", "false").lower() in {"1", "true", "yes", "on"}
