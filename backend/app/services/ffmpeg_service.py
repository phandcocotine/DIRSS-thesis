from __future__ import annotations

import os
import shutil
from pathlib import Path

from app.desktop_paths import resource_path


def get_ffmpeg_executable() -> str:
    configured_path = os.getenv("FFMPEG_BINARY") or os.getenv("FFMPEG_PATH")
    if configured_path and Path(configured_path).exists():
        return configured_path

    candidate_paths = [
        resource_path("backend", "bin", "ffmpeg.exe"),
        resource_path("bin", "ffmpeg.exe"),
        Path(__file__).resolve().parents[2] / "bin" / "ffmpeg.exe",
    ]
    for candidate_path in candidate_paths:
        if candidate_path.exists():
            return str(candidate_path)

    found_path = shutil.which("ffmpeg")
    return found_path or "ffmpeg"
