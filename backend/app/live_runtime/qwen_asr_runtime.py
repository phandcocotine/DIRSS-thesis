"""Local Qwen3-ASR adapter. VAD owns timing; this model only supplies text."""
from __future__ import annotations

import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from app.desktop_paths import get_resource_root

_MODEL: Any | None = None
_LOCK = threading.RLock()
_STATE_LOCK = threading.RLock()
_WARMUP_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-asr-warmup")
_WARMUP_FUTURE: Future | None = None
_LOAD_STATUS = "not_started"
_LOAD_ERROR: str | None = None


def _set_load_status(status: str, error: str | None = None) -> None:
    global _LOAD_STATUS, _LOAD_ERROR
    with _STATE_LOCK:
        _LOAD_STATUS = status
        _LOAD_ERROR = error


def get_warmup_status() -> dict[str, Any]:
    with _STATE_LOCK:
        status = "ready" if _MODEL is not None else _LOAD_STATUS
        error = _LOAD_ERROR
    messages = {
        "not_started": "Transcription preparation has not started.",
        "loading": "Preparing local transcription. You can continue setting up the interview.",
        "ready": "Local transcription is ready.",
        "failed": "Local transcription could not be prepared. Restart the backend and try again.",
    }
    return {
        "engine": "qwen3_asr",
        "model": os.getenv("QWEN_ASR_MODEL_NAME", "Qwen3-ASR-0.6B"),
        "status": status,
        "ready": status == "ready",
        "message": messages.get(status, messages["failed"]),
        "error_type": error,
    }


def start_warmup() -> dict[str, Any]:
    """Start one non-blocking model load and return immediately."""
    global _WARMUP_FUTURE, _LOAD_STATUS, _LOAD_ERROR
    with _STATE_LOCK:
        if _MODEL is not None:
            return get_warmup_status()
        if _WARMUP_FUTURE is not None and not _WARMUP_FUTURE.done():
            return {
                "engine": "qwen3_asr",
                "model": os.getenv("QWEN_ASR_MODEL_NAME", "Qwen3-ASR-0.6B"),
                "status": "loading",
                "ready": False,
                "message": "Preparing local transcription. You can continue setting up the interview.",
                "error_type": None,
            }
        _LOAD_STATUS = "loading"
        _LOAD_ERROR = None
        _WARMUP_FUTURE = _WARMUP_EXECUTOR.submit(load_model)
    return get_warmup_status()


def get_model_path() -> Path:
    configured = os.getenv("QWEN_ASR_MODEL_PATH", "").strip()
    name = os.getenv("QWEN_ASR_MODEL_NAME", "Qwen3-ASR-0.6B").strip()
    root = get_resource_root()
    # Bundled resources take priority in desktop builds; a development D: path
    # must not become a dependency on someone else's computer.
    bundled = [root / "backend" / "models" / name, root / "models" / name]
    candidates = bundled if os.getenv("DESKTOP_APP") == "1" else (
        [Path(configured)] if configured else bundled
    )
    for candidate in candidates:
        if ((candidate / "config.json").is_file()
                and (candidate / "preprocessor_config.json").is_file()
                and (candidate / "tokenizer_config.json").is_file()
                and any(candidate.glob("*.safetensors"))):
            return candidate.resolve()
    raise RuntimeError(
        "Local Qwen3-ASR model files are missing. Set QWEN_ASR_MODEL_PATH "
        "or bundle backend/models/Qwen3-ASR-0.6B. No model is downloaded at runtime."
    )


def get_language() -> str | None:
    value = os.getenv("QWEN_ASR_LANGUAGE", "auto").strip().lower()
    languages = {"auto": None, "": None, "en": "English", "english": "English",
                 "tl": "Filipino", "fil": "Filipino", "tagalog": "Filipino", "filipino": "Filipino"}
    if value not in languages:
        raise ValueError("QWEN_ASR_LANGUAGE must be auto, en or fil (tl is also accepted).")
    return languages[value]


def load_model():
    global _MODEL
    with _LOCK:
        if _MODEL is not None:
            return _MODEL
        _set_load_status("loading")
        try:
            path = get_model_path()
            # Set before importing Transformers/HF. Processor loading also stays local.
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            from qwen_asr import Qwen3ASRModel
            import torch

            device = os.getenv("QWEN_ASR_DEVICE", "cpu")
            if device != "cpu" and not device.startswith("cuda"):
                raise ValueError("QWEN_ASR_DEVICE must be cpu or cuda[:index].")
            if device == "cpu":
                # PyTorch's pool is process-wide (also shared with the audio CNN).
                # Bound it so background transcription leaves CPU for live capture.
                torch.set_num_threads(max(1, int(os.getenv("QWEN_ASR_CPU_THREADS", "2"))))
            _MODEL = Qwen3ASRModel.from_pretrained(
                str(path), dtype=torch.float32 if device == "cpu" else torch.float16,
                device_map=device, attn_implementation="sdpa", local_files_only=True,
                max_inference_batch_size=1,
                max_new_tokens=int(os.getenv("QWEN_ASR_MAX_NEW_TOKENS", "256")),
            )
        except Exception as error:
            _set_load_status("failed", type(error).__name__)
            raise
        _set_load_status("ready")
        return _MODEL


def transcribe(audio: np.ndarray, sample_rate: int) -> tuple[str, str | None]:
    audio = np.asarray(audio, dtype=np.float32)
    if sample_rate <= 0 or audio.ndim != 1 or not np.all(np.isfinite(audio)):
        raise ValueError("Qwen3-ASR requires finite mono audio and a positive sample rate.")
    if audio.size == 0 or not np.any(audio):
        return "", None
    with _LOCK:
        model = load_model()
        results = model.transcribe(
            audio=(audio, sample_rate), language=get_language(),
            context="", return_time_stamps=False,
        )
    if len(results) != 1:
        raise RuntimeError("Qwen3-ASR returned an unexpected result count.")
    result = results[0]
    return str(result.text or "").strip(), result.language or None
