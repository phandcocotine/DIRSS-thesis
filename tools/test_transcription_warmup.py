"""Offline smoke test for the configured persistent transcription worker."""

from __future__ import annotations

from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]


def main() -> None:
    # config loads the ignored development .env before transcription constants.
    from app.core import config  # noqa: F401
    from app.services import transcription_service as service

    initial = service.start_transcription_warmup()
    deadline = time.monotonic() + 180
    status = initial
    while status["status"] in {"not_started", "loading"} and time.monotonic() < deadline:
        time.sleep(0.25)
        status = service.get_transcription_warmup_status()
    print(status)
    service._TRANSCRIPTION_EXECUTOR.shutdown(wait=True, cancel_futures=False)
    if status["status"] != "ready":
        raise RuntimeError(f"Transcription warmup did not become ready: {status}")
    if status.get("active_engine") != "whisper":
        raise RuntimeError(f"Whisper was not the active engine: {status}")


if __name__ == "__main__":
    main()
