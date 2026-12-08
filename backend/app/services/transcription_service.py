from __future__ import annotations

import json
import logging
import multiprocessing
import os
import re
import subprocess
import tempfile
import threading
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha1
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from app.desktop_paths import get_runtime_dir
from app.services.ffmpeg_service import get_ffmpeg_executable
from app.live_runtime import qwen_asr_runtime


TRANSCRIPTION_ENGINE = os.getenv("TRANSCRIPTION_ENGINE", "whisper").strip().lower()
TRANSCRIPTION_FALLBACK_ENGINE = os.getenv(
    "TRANSCRIPTION_FALLBACK_ENGINE", "qwen3_asr"
).strip().lower()
TRANSCRIPTION_MODEL_SIZE = os.getenv("TRANSCRIPTION_MODEL_SIZE", "medium")
TRANSCRIPTION_FALLBACK_MODEL_SIZE = os.getenv("TRANSCRIPTION_FALLBACK_MODEL_SIZE", "").strip()
TRANSCRIPTION_MODEL_PATH = os.getenv("TRANSCRIPTION_MODEL_PATH")
TRANSCRIPTION_DEVICE = os.getenv("TRANSCRIPTION_DEVICE", "cpu")
TRANSCRIPTION_COMPUTE_TYPE = os.getenv("TRANSCRIPTION_COMPUTE_TYPE", "int8")
TRANSCRIPTION_LANGUAGE = os.getenv("TRANSCRIPTION_LANGUAGE", "auto").strip().lower()
TRANSCRIPTION_TASK = os.getenv("TRANSCRIPTION_TASK", "transcribe").strip().lower()
TRANSCRIPTION_INITIAL_PROMPT = os.getenv(
    "TRANSCRIPTION_INITIAL_PROMPT",
    (
        "Ano, ah, um, diba, 'di ba, parang, sige, talaga, opo, po, hindi, oo, "
        "guidance office, guidance counselor, adviser, section, classroom, faculty, "
        "student ID, incident report, attendance, school policy, mag-online, i-check, "
        "e-mail, screenshot, group chat, GC, Messenger"
    ),
).strip()
TRANSCRIPTION_BATCH_TARGET_SECONDS = float(
    os.getenv("TRANSCRIPTION_BATCH_TARGET_SECONDS", "15")
)
TRANSCRIPTION_BATCH_MAX_SECONDS = float(
    os.getenv("TRANSCRIPTION_BATCH_MAX_SECONDS", "20")
)
TRANSCRIPTION_BATCH_MAX_GAP_SECONDS = float(
    os.getenv("TRANSCRIPTION_BATCH_MAX_GAP_SECONDS", "2")
)
TRANSCRIPTION_BATCH_IDLE_FLUSH_SECONDS = float(
    os.getenv("TRANSCRIPTION_BATCH_IDLE_FLUSH_SECONDS", "2")
)
TRANSCRIPTION_SAMPLE_RATE = 16000

MEDIA_DIR = Path(os.getenv("APP_MEDIA_DIR", get_runtime_dir() / "media"))
STORAGE_DIR = Path(os.getenv("APP_STORAGE_DIR", get_runtime_dir() / "storage"))
SESSION_RECORDING_DIR = MEDIA_DIR / "session_recordings"
SESSION_AUDIO_DIR = STORAGE_DIR / "session_audio"
TRANSCRIPT_DIR = STORAGE_DIR / "transcripts"
TRANSCRIPTION_PENDING_DIR = STORAGE_DIR / "transcription_pending"

NO_AUDIO_TRANSCRIPT_NOTE = "No recorded session audio available for transcript generation."
TRANSCRIPT_UNAVAILABLE_NOTE = "Transcript generation was unavailable for this report export."
TRANSCRIPT_PROCESSING_NOTE = (
    "Transcript generation is still processing. Export the report again to include "
    "the completed transcript when available."
)
NO_LIVE_TRANSCRIPT_NOTE = (
    "No live speech transcript segments were available for this session."
)

_WHISPER_MODEL: Any | None = None
_WHISPER_LOAD_ERROR: RuntimeError | None = None
def _create_transcription_executor():
    """Keep CPU-heavy ASR outside the latency-sensitive live backend process."""

    return ProcessPoolExecutor(
        max_workers=1,
        mp_context=multiprocessing.get_context("spawn"),
    )


_TRANSCRIPTION_EXECUTOR = _create_transcription_executor()
_TRANSCRIPTION_EXECUTOR_LOCK = threading.Lock()


def _submit_transcription(function, *args):
    global _TRANSCRIPTION_EXECUTOR
    with _TRANSCRIPTION_EXECUTOR_LOCK:
        try:
            return _TRANSCRIPTION_EXECUTOR.submit(function, *args)
        except BrokenProcessPool:
            _TRANSCRIPTION_EXECUTOR.shutdown(wait=False, cancel_futures=True)
            _TRANSCRIPTION_EXECUTOR = _create_transcription_executor()
            return _TRANSCRIPTION_EXECUTOR.submit(function, *args)
_TRANSCRIPTION_FUTURES: dict[str, Future] = {}
_TRANSCRIPT_WRITE_LOCK = threading.Lock()
_LIVE_PENDING_LOCK = threading.Lock()
_LIVE_PENDING: dict[str, int] = {}
_WARMUP_LOCK = threading.RLock()
_WARMUP_FUTURE: Future | None = None
_WARMUP_ERROR_TYPE: str | None = None
_BATCH_LOCK = threading.RLock()
_PENDING_BATCHES: dict[tuple[str, str], "PendingTranscriptBatch"] = {}


def _prepare_transcription_worker() -> dict[str, Any]:
    """Load the model inside the persistent ASR worker process."""

    active_engine = TRANSCRIPTION_ENGINE
    try:
        if TRANSCRIPTION_ENGINE == "qwen3_asr":
            qwen_asr_runtime.load_model()
        elif TRANSCRIPTION_ENGINE == "whisper":
            load_whisper_model()
        else:
            raise ValueError("TRANSCRIPTION_ENGINE must be qwen3_asr or whisper.")
    except Exception as error:
        if TRANSCRIPTION_ENGINE == "whisper" and TRANSCRIPTION_FALLBACK_ENGINE == "qwen3_asr":
            logging.getLogger(__name__).warning(
                "Whisper warmup was unavailable (%s); preparing the configured local Qwen fallback.",
                type(error).__name__,
            )
            qwen_asr_runtime.load_model()
            active_engine = "qwen3_asr"
        else:
            raise
    return {
        "engine": TRANSCRIPTION_ENGINE,
        "active_engine": active_engine,
        "model": (
            os.getenv("QWEN_ASR_MODEL_NAME", "Qwen3-ASR-0.6B")
            if active_engine == "qwen3_asr"
            else TRANSCRIPTION_MODEL_SIZE
        ),
    }


def start_transcription_warmup() -> dict[str, Any]:
    global _WARMUP_FUTURE, _WARMUP_ERROR_TYPE
    with _WARMUP_LOCK:
        if _WARMUP_FUTURE is None:
            _WARMUP_ERROR_TYPE = None
            _WARMUP_FUTURE = _submit_transcription(
                _prepare_transcription_worker
            )
    return get_transcription_warmup_status()


def get_transcription_warmup_status() -> dict[str, Any]:
    global _WARMUP_ERROR_TYPE
    active_engine = None
    active_model = None
    with _WARMUP_LOCK:
        future = _WARMUP_FUTURE
        if future is None:
            status = "not_started"
        elif not future.done():
            status = "loading"
        else:
            try:
                result = future.result()
                status = "ready"
                active_engine = result.get("active_engine")
                active_model = result.get("model")
            except Exception as error:
                status = "failed"
                _WARMUP_ERROR_TYPE = type(error).__name__
        error_type = _WARMUP_ERROR_TYPE
    messages = {
        "not_started": "Transcription preparation has not started.",
        "loading": "Preparing local transcription. You can continue setting up the interview.",
        "ready": "Local transcription is ready.",
        "failed": "Local transcription could not be prepared. Restart the backend and try again.",
    }
    return {
        "engine": TRANSCRIPTION_ENGINE,
        "active_engine": active_engine,
        "model": active_model or (
            TRANSCRIPTION_MODEL_SIZE
            if TRANSCRIPTION_ENGINE == "whisper"
            else os.getenv("QWEN_ASR_MODEL_NAME", "Qwen3-ASR-0.6B")
        ),
        "status": status,
        "ready": status == "ready",
        "message": messages[status],
        "error_type": error_type,
    }


def get_transcription_language() -> str | None:
    """Allow explicit Tagalog/English or actual automatic detection via None."""
    return None if TRANSCRIPTION_LANGUAGE in {"", "auto"} else TRANSCRIPTION_LANGUAGE


def get_transcription_task() -> str:
    """Keep transcript output in the spoken language rather than translating it."""

    return "transcribe" if TRANSCRIPTION_TASK != "transcribe" else TRANSCRIPTION_TASK


def get_transcription_initial_prompt() -> str | None:
    return TRANSCRIPTION_INITIAL_PROMPT or None


@dataclass
class TranscriptPayload:
    session_id: str
    status: str
    segments: list[dict[str, Any]]
    note: str | None = None
    language: str | None = None
    created_at: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "status": self.status,
            "segments": self.segments,
            "note": self.note,
            "language": self.language,
            "created_at": self.created_at,
        }


@dataclass
class PendingTranscriptSegment:
    audio_path: Path
    metadata_path: Path
    metadata: dict[str, Any]
    completion: Future
    already_pending: bool = False


@dataclass
class PendingTranscriptBatch:
    session_id: str
    channel_key: str
    segments: list[PendingTranscriptSegment]
    timer: threading.Timer | None = None


LIVE_TRANSCRIPT_SOURCES = {"live_vad_segment", "live_vad_batch"}


def get_session_transcription_status(session_id: str) -> dict[str, Any]:
    """Return a small, user-facing state for report-export readiness.

    Speech segments are intentionally transcribed in a background worker.  A
    report must wait until the worker has finished every queued segment so its
    transcript is not silently incomplete.
    """

    with _LIVE_PENDING_LOCK:
        pending_segment_count = int(_LIVE_PENDING.get(session_id, 0))
    with _BATCH_LOCK:
        queued_batch_count = sum(
            1
            for (pending_session_id, _channel_key), batch in _PENDING_BATCHES.items()
            if pending_session_id == session_id and batch.segments
        )

    transcript = load_live_transcript_for_report(session_id)
    completed_turn_count = len((transcript or {}).get("segments") or [])
    is_processing = pending_segment_count > 0 or queued_batch_count > 0
    if is_processing:
        status = "processing"
        message = (
            "Transcript is still being prepared. Wait for all queued speech "
            "segments before generating the report."
        )
    elif completed_turn_count:
        status = "ready"
        message = "Transcript is ready to include in the report."
    else:
        status = "unavailable"
        message = "No completed transcript is available for this session."

    return {
        "session_id": session_id,
        "status": status,
        "is_processing": is_processing,
        "report_ready": not is_processing,
        "pending_segment_count": pending_segment_count,
        "queued_batch_count": queued_batch_count,
        "completed_turn_count": completed_turn_count,
        "message": message,
    }


def get_or_generate_transcript_for_report(session_id: str) -> dict[str, Any]:
    with _LIVE_PENDING_LOCK:
        pending = _LIVE_PENDING.get(session_id, 0)
    transcript = load_live_transcript_for_report(session_id)
    if transcript is not None:
        if pending:
            transcript["note"] = " ".join(filter(None, [transcript.get("note"), TRANSCRIPT_PROCESSING_NOTE]))
        return transcript
    return TranscriptPayload(
        session_id=session_id,
        status="processing" if pending else "no_live_transcript",
        segments=[],
        note=TRANSCRIPT_PROCESSING_NOTE if pending else NO_LIVE_TRANSCRIPT_NOTE,
    ).as_dict()


def load_live_transcript_for_report(session_id: str) -> dict[str, Any] | None:
    transcript_path = get_transcript_path(session_id)
    if not transcript_path.exists():
        return None
    try:
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    segments = transcript.get("segments") or []
    has_live_segments = any(
        segment.get("source") in LIVE_TRANSCRIPT_SOURCES for segment in segments
    )
    if transcript.get("status") != "live_segments" and not has_live_segments:
        return None
    transcript["status"] = "live_segments"
    transcript["segments"] = sorted(
        segments,
        key=lambda segment: float(segment.get("start", 0.0) or 0.0),
    )
    transcript["note"] = transcript.get("note")
    return transcript


def append_live_transcript_segment_async(
    *,
    session_id: str,
    audio: Any,
    sample_rate: int,
    timestamp: float,
    segment_duration: float | None,
    speaker_match: dict[str, Any] | None,
) -> Future | None:
    if audio is None or not sample_rate:
        return None
    audio_array = np.asarray(audio, dtype=np.float32)
    if audio_array.size == 0:
        return None

    end_time = max(0.0, float(timestamp or 0.0))
    duration = float(segment_duration or 0.0)
    if duration <= 0:
        duration = audio_array.size / float(sample_rate)
    start_time = max(0.0, end_time - duration)
    match = dict(speaker_match or {})
    channel_key = transcript_channel_key(match)
    source_segment_id = build_live_source_segment_id(
        session_id=session_id,
        channel_key=channel_key,
        start=start_time,
        end=end_time,
        audio=audio_array,
    )
    if transcript_has_source_segment(session_id, source_segment_id):
        already_saved = Future()
        already_saved.set_result(None)
        return already_saved
    completion = Future()
    pending_segment = persist_pending_transcript_segment(
        session_id=session_id,
        audio=audio_array,
        sample_rate=int(sample_rate),
        start=start_time,
        end=end_time,
        channel_key=channel_key,
        speaker_match=match,
        completion=completion,
        source_segment_id=source_segment_id,
    )
    if pending_segment.already_pending:
        completion.set_result(None)
        return completion

    with _LIVE_PENDING_LOCK:
        _LIVE_PENDING[session_id] = _LIVE_PENDING.get(session_id, 0) + 1
    try:
        with _BATCH_LOCK:
            key = (session_id, channel_key)
            batch = _PENDING_BATCHES.get(key)
            if batch is not None and not can_append_to_batch(batch, pending_segment):
                flush_pending_batch_locked(key)
                batch = None
            if batch is None:
                batch = PendingTranscriptBatch(session_id, channel_key, [])
                _PENDING_BATCHES[key] = batch
            batch.segments.append(pending_segment)
            if batch_span_seconds(batch) >= TRANSCRIPTION_BATCH_TARGET_SECONDS:
                flush_pending_batch_locked(key)
            else:
                schedule_batch_flush_locked(key, batch)
    except Exception as error:
        cleanup_pending_segment(pending_segment)
        decrement_live_pending(session_id, 1)
        completion.set_exception(error)
        raise
    return completion


def transcript_channel_key(speaker_match: dict[str, Any]) -> str:
    capture_channel = str(speaker_match.get("capture_channel") or "").strip().lower()
    if capture_channel in {"investigator", "interviewee"}:
        return capture_channel
    matched_speaker = str(speaker_match.get("matched_speaker") or "unknown").strip().lower()
    return matched_speaker if matched_speaker in {"investigator", "interviewee"} else "unknown"


def persist_pending_transcript_segment(
    *,
    session_id: str,
    audio: np.ndarray,
    sample_rate: int,
    start: float,
    end: float,
    channel_key: str,
    speaker_match: dict[str, Any],
    completion: Future,
    source_segment_id: str,
) -> PendingTranscriptSegment:
    safe_id = safe_session_id(session_id)
    directory = TRANSCRIPTION_PENDING_DIR / safe_id
    directory.mkdir(parents=True, exist_ok=True)
    audio_path = directory / f"{source_segment_id}.wav"
    metadata_path = directory / f"{source_segment_id}.json"
    if metadata_path.exists() and audio_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
        if metadata.get("source_segment_id") == source_segment_id:
            return PendingTranscriptSegment(
                audio_path,
                metadata_path,
                metadata,
                completion,
                already_pending=True,
            )
    sf.write(audio_path, audio, sample_rate, subtype="PCM_16")
    metadata = {
        "session_id": session_id,
        "channel_key": channel_key,
        "start": float(start),
        "end": float(max(end, start + 0.1)),
        "sample_rate": int(sample_rate),
        "audio_path": str(audio_path),
        "speaker_match": speaker_match,
        "source_segment_id": source_segment_id,
        "queued_at": datetime.utcnow().isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return PendingTranscriptSegment(audio_path, metadata_path, metadata, completion)


def build_live_source_segment_id(
    *,
    session_id: str,
    channel_key: str,
    start: float,
    end: float,
    audio: np.ndarray,
) -> str:
    digest = sha1()
    digest.update(
        f"{session_id}|{channel_key}|{start:.4f}|{end:.4f}".encode("utf-8")
    )
    digest.update(np.asarray(audio, dtype=np.float32).tobytes())
    return f"vad-{digest.hexdigest()[:20]}"


def transcript_has_source_segment(session_id: str, source_segment_id: str) -> bool:
    transcript_path = get_transcript_path(session_id)
    if not transcript_path.exists():
        return False
    try:
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return any(
        source_segment_id in set(item.get("source_segment_ids") or [])
        for item in (transcript.get("segments") or [])
    )


def can_append_to_batch(
    batch: PendingTranscriptBatch, segment: PendingTranscriptSegment
) -> bool:
    if not batch.segments:
        return True
    last_end = float(batch.segments[-1].metadata["end"])
    gap = float(segment.metadata["start"]) - last_end
    proposed_span = float(segment.metadata["end"]) - float(
        batch.segments[0].metadata["start"]
    )
    return (
        -0.1 <= gap <= TRANSCRIPTION_BATCH_MAX_GAP_SECONDS
        and proposed_span <= TRANSCRIPTION_BATCH_MAX_SECONDS
    )


def batch_span_seconds(batch: PendingTranscriptBatch) -> float:
    if not batch.segments:
        return 0.0
    return max(
        0.0,
        float(batch.segments[-1].metadata["end"])
        - float(batch.segments[0].metadata["start"]),
    )


def schedule_batch_flush_locked(
    key: tuple[str, str], batch: PendingTranscriptBatch
) -> None:
    if batch.timer is not None:
        batch.timer.cancel()
    batch.timer = threading.Timer(
        TRANSCRIPTION_BATCH_IDLE_FLUSH_SECONDS,
        flush_pending_batch,
        args=(key,),
    )
    batch.timer.daemon = True
    batch.timer.start()


def flush_pending_batch(key: tuple[str, str]) -> None:
    with _BATCH_LOCK:
        flush_pending_batch_locked(key)


def flush_session_transcription_batches(session_id: str) -> None:
    """Submit buffered audio immediately without discarding queued speech."""
    with _BATCH_LOCK:
        keys = [key for key in _PENDING_BATCHES if key[0] == session_id]
        for key in keys:
            flush_pending_batch_locked(key)


def flush_pending_batch_locked(key: tuple[str, str]) -> Future | None:
    batch = _PENDING_BATCHES.pop(key, None)
    if batch is None or not batch.segments:
        return None
    if batch.timer is not None:
        batch.timer.cancel()
    serialized = [segment.metadata for segment in batch.segments]
    try:
        worker_future = _submit_transcription(
            transcribe_and_append_live_batch,
            batch.session_id,
            serialized,
        )
    except Exception as error:
        for segment in batch.segments:
            cleanup_pending_segment(segment)
            if not segment.completion.done():
                segment.completion.set_exception(error)
        decrement_live_pending(batch.session_id, len(batch.segments))
        raise

    def finished(future: Future) -> None:
        try:
            result = future.result()
        except Exception as error:
            for segment in batch.segments:
                if not segment.completion.done():
                    segment.completion.set_exception(error)
        else:
            for segment in batch.segments:
                if not segment.completion.done():
                    segment.completion.set_result(result)
        finally:
            decrement_live_pending(batch.session_id, len(batch.segments))

    worker_future.add_done_callback(finished)
    return worker_future


def decrement_live_pending(session_id: str, count: int) -> None:
    with _LIVE_PENDING_LOCK:
        remaining = max(0, _LIVE_PENDING.get(session_id, count) - count)
        if remaining:
            _LIVE_PENDING[session_id] = remaining
        else:
            _LIVE_PENDING.pop(session_id, None)


def cleanup_pending_segment(segment: PendingTranscriptSegment) -> None:
    segment.audio_path.unlink(missing_ok=True)
    segment.metadata_path.unlink(missing_ok=True)


def transcribe_and_append_live_batch(
    session_id: str,
    serialized_segments: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not serialized_segments:
        return None
    paths = [Path(item["audio_path"]) for item in serialized_segments]
    metadata_paths = [path.with_suffix(".json") for path in paths]
    try:
        batch_start = float(serialized_segments[0]["start"])
        batch_end = float(serialized_segments[-1]["end"])
        sample_count = max(1, int(round((batch_end - batch_start) * TRANSCRIPTION_SAMPLE_RATE)))
        combined = np.zeros(sample_count, dtype=np.float32)
        for item, path in zip(serialized_segments, paths):
            audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
            if getattr(audio, "ndim", 1) == 2:
                audio = np.asarray(audio, dtype=np.float32).mean(axis=1)
            if int(sample_rate) != TRANSCRIPTION_SAMPLE_RATE:
                audio = librosa.resample(
                    np.asarray(audio, dtype=np.float32),
                    orig_sr=int(sample_rate),
                    target_sr=TRANSCRIPTION_SAMPLE_RATE,
                )
            offset = max(
                0,
                int(round((float(item["start"]) - batch_start) * TRANSCRIPTION_SAMPLE_RATE)),
            )
            end_index = min(combined.size, offset + audio.size)
            if end_index > offset:
                combined[offset:end_index] += audio[: end_index - offset]
        combined = np.clip(combined, -1.0, 1.0)
        text, language, engine_used = transcribe_live_audio_segment_with_metadata(
            audio=combined,
            sample_rate=TRANSCRIPTION_SAMPLE_RATE,
        )
        text = text.strip()
        if not text:
            return None
        speaker_match = dict(serialized_segments[0].get("speaker_match") or {})
        segment = {
            "turn_id": build_live_turn_id(
                session_id=session_id,
                start=batch_start,
                end=batch_end,
                text=text,
            ),
            "source": "live_vad_batch",
            "speaker": speaker_label_from_match(speaker_match.get("matched_speaker")),
            "start": round(batch_start, 2),
            "end": round(max(batch_end, batch_start + 0.1), 2),
            "text": text,
            "language": language,
            "transcription_engine": engine_used,
            "vad_segment_count": len(serialized_segments),
            "source_segment_ids": [
                item.get("source_segment_id") for item in serialized_segments
                if item.get("source_segment_id")
            ],
            "capture_channel": serialized_segments[0].get("channel_key"),
            "speaker_match_status": speaker_match.get("speaker_match_status"),
            "matched_speaker": speaker_match.get("matched_speaker"),
            "investigator_score": speaker_match.get("investigator_score"),
            "interviewee_score": speaker_match.get("interviewee_score"),
            "score_gap": speaker_match.get("score_gap"),
        }
        return append_transcript_segment(session_id=session_id, segment=segment)
    finally:
        for path in paths + metadata_paths:
            path.unlink(missing_ok=True)


def transcribe_and_append_live_segment(
    session_id: str,
    audio: np.ndarray,
    sample_rate: int,
    timestamp: float,
    segment_duration: float,
    speaker_match: dict[str, Any],
) -> dict[str, Any] | None:
    try:
        text, language, engine_used = transcribe_live_audio_segment_with_metadata(
            audio=audio,
            sample_rate=sample_rate,
        )
    except Exception:
        logging.getLogger(__name__).exception("Live transcript segment failed (%s).", TRANSCRIPTION_ENGINE)
        return None
    text = text.strip()
    if not text:
        return None

    end_time = max(0.0, timestamp)
    if segment_duration <= 0:
        segment_duration = audio.size / float(sample_rate)
    start_time = max(0.0, end_time - segment_duration)
    segment = {
        "turn_id": build_live_turn_id(
            session_id=session_id,
            start=start_time,
            end=end_time,
            text=text,
        ),
        "source": "live_vad_segment",
        "speaker": speaker_label_from_match(speaker_match.get("matched_speaker")),
        "start": round(start_time, 2),
        "end": round(max(end_time, start_time + 0.1), 2),
        "text": text,
        "language": language,
        "transcription_engine": engine_used,
        "speaker_match_status": speaker_match.get("speaker_match_status"),
        "matched_speaker": speaker_match.get("matched_speaker"),
        "investigator_score": speaker_match.get("investigator_score"),
        "interviewee_score": speaker_match.get("interviewee_score"),
        "score_gap": speaker_match.get("score_gap"),
    }
    return append_transcript_segment(session_id=session_id, segment=segment)


def transcribe_live_audio_segment(*, audio: np.ndarray, sample_rate: int) -> tuple[str, str | None]:
    text, language, _engine_used = transcribe_live_audio_segment_with_metadata(
        audio=audio,
        sample_rate=sample_rate,
    )
    return text, language


def transcribe_live_audio_segment_with_metadata(
    *, audio: np.ndarray, sample_rate: int
) -> tuple[str, str | None, str]:
    if TRANSCRIPTION_ENGINE == "qwen3_asr":
        text, language = qwen_asr_runtime.transcribe(audio, sample_rate)
        return text, language, "qwen3_asr"
    if TRANSCRIPTION_ENGINE != "whisper":
        raise ValueError("TRANSCRIPTION_ENGINE must be qwen3_asr or whisper.")
    try:
        text, language = transcribe_whisper_audio_segment(
            audio=audio,
            sample_rate=sample_rate,
        )
        return text, language, "whisper"
    except Exception as error:
        if TRANSCRIPTION_FALLBACK_ENGINE != "qwen3_asr":
            raise
        logging.getLogger(__name__).warning(
            "Whisper transcription was unavailable (%s); using configured local Qwen fallback.",
            type(error).__name__,
        )
        text, language = qwen_asr_runtime.transcribe(audio, sample_rate)
        return text, language, "qwen3_asr_fallback"


def transcribe_whisper_audio_segment(
    *, audio: np.ndarray, sample_rate: int
) -> tuple[str, str | None]:
    model = load_whisper_model()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio:
        temp_path = Path(temp_audio.name)
    try:
        sf.write(temp_path, audio, sample_rate)
        whisper_segments, info = model.transcribe(
            str(temp_path),
            language=get_transcription_language(),
            task=get_transcription_task(),
            initial_prompt=get_transcription_initial_prompt(),
            vad_filter=False,
            beam_size=int(os.getenv("TRANSCRIPTION_BEAM_SIZE", "5")),
            best_of=int(os.getenv("TRANSCRIPTION_BEST_OF", "5")),
            condition_on_previous_text=False,
        )
        text_parts = [
            str(getattr(segment, "text", "") or "").strip()
            for segment in whisper_segments
        ]
        text = " ".join(part for part in text_parts if part)
        return text, getattr(info, "language", None)
    finally:
        temp_path.unlink(missing_ok=True)


def append_transcript_segment(
    *,
    session_id: str,
    segment: dict[str, Any],
) -> dict[str, Any]:
    transcript_path = get_transcript_path(session_id)
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.utcnow().isoformat()

    with _TRANSCRIPT_WRITE_LOCK:
        transcript: dict[str, Any] = {
            "session_id": session_id,
            "status": "live_segments",
            "segments": [],
            "created_at": now,
        }
        if transcript_path.exists():
            try:
                existing = json.loads(transcript_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = {}
            existing_segments = existing.get("segments") or []
            existing_is_live = existing.get("status") == "live_segments" or any(
                item.get("source") in LIVE_TRANSCRIPT_SOURCES
                for item in existing_segments
            )
            if existing_is_live:
                transcript = {
                    "session_id": existing.get("session_id") or session_id,
                    "status": "live_segments",
                    "segments": existing_segments,
                    "created_at": existing.get("created_at") or now,
                }

        segments = transcript.get("segments") or []
        turn_id = segment.get("turn_id")
        if turn_id and any(item.get("turn_id") == turn_id for item in segments):
            return transcript
        source_segment_ids = set(segment.get("source_segment_ids") or [])
        if source_segment_ids and any(
            source_segment_ids.intersection(item.get("source_segment_ids") or [])
            for item in segments
        ):
            return transcript

        segments.append(segment)
        transcript["segments"] = sorted(
            segments,
            key=lambda item: float(item.get("start", 0.0) or 0.0),
        )
        transcript["status"] = "live_segments"
        transcript["updated_at"] = now
        temporary_path = transcript_path.with_suffix(
            f".json.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        temporary_path.write_text(
            json.dumps(transcript, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(transcript_path)
        return transcript


def speaker_label_from_match(matched_speaker: Any) -> str:
    if matched_speaker == "investigator":
        return "Investigator"
    if matched_speaker == "interviewee":
        return "Interviewee"
    return "Unknown Speaker"


def build_live_turn_id(
    *,
    session_id: str,
    start: float,
    end: float,
    text: str,
) -> str:
    payload = f"{session_id}|{start:.2f}|{end:.2f}|{text.strip().lower()}"
    digest = sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"live-turn-{digest}"


def get_or_start_transcription_future(
    *,
    session_id: str,
    audio_path: Path,
    transcript_path: Path,
) -> Future:
    future = _TRANSCRIPTION_FUTURES.get(session_id)
    if future is None or future.done():
        future = _submit_transcription(
            transcribe_and_persist_session_audio,
            session_id,
            audio_path,
            transcript_path,
        )
        _TRANSCRIPTION_FUTURES[session_id] = future
    return future


def transcribe_and_persist_session_audio(
    session_id: str,
    audio_path: Path,
    transcript_path: Path,
) -> dict[str, Any]:
    transcript = transcribe_session_audio(session_id=session_id, audio_path=audio_path)
    if transcript["segments"]:
        TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(
            json.dumps(transcript, indent=2),
            encoding="utf-8",
        )
    return transcript


def transcribe_session_audio(session_id: str, audio_path: Path) -> dict[str, Any]:
    if TRANSCRIPTION_ENGINE == "qwen3_asr":
        return transcribe_qwen_session_audio(session_id, audio_path)
    if TRANSCRIPTION_ENGINE != "whisper":
        raise ValueError("TRANSCRIPTION_ENGINE must be qwen3_asr or whisper.")
    try:
        model = load_whisper_model()
    except Exception as error:
        if TRANSCRIPTION_FALLBACK_ENGINE != "qwen3_asr":
            raise
        logging.getLogger(__name__).warning(
            "Whisper full-session transcription was unavailable (%s); using configured local Qwen fallback.",
            type(error).__name__,
        )
        return transcribe_qwen_session_audio(session_id, audio_path)
    whisper_segments, info = model.transcribe(
        str(audio_path),
        language=get_transcription_language(),
        task=get_transcription_task(),
        initial_prompt=get_transcription_initial_prompt(),
        vad_filter=True,
        beam_size=int(os.getenv("TRANSCRIPTION_BEAM_SIZE", "5")),
        best_of=int(os.getenv("TRANSCRIPTION_BEST_OF", "5")),
        condition_on_previous_text=True,
    )
    audio, sample_rate = librosa.load(
        audio_path,
        sr=TRANSCRIPTION_SAMPLE_RATE,
        mono=True,
    )

    transcript_segments: list[dict[str, Any]] = []
    for segment in whisper_segments:
        text = str(getattr(segment, "text", "") or "").strip()
        if not text:
            continue
        start = float(getattr(segment, "start", 0.0) or 0.0)
        end = float(getattr(segment, "end", start) or start)
        speaker_label, speaker_debug = estimate_segment_speaker(
            session_id=session_id,
            audio=audio,
            sample_rate=sample_rate,
            start=start,
            end=end,
        )
        transcript_segments.append(
            {
                "speaker": speaker_label,
                "start": round(start, 2),
                "end": round(end, 2),
                "text": text,
                "transcription_engine": "whisper",
                "speaker_match_status": speaker_debug.get("speaker_match_status"),
                "matched_speaker": speaker_debug.get("matched_speaker"),
                "investigator_score": speaker_debug.get("investigator_score"),
                "interviewee_score": speaker_debug.get("interviewee_score"),
                "score_gap": speaker_debug.get("score_gap"),
            }
        )

    return TranscriptPayload(
        session_id=session_id,
        status="generated",
        segments=transcript_segments,
        language=getattr(info, "language", None),
        created_at=datetime.utcnow().isoformat(),
    ).as_dict()


def transcribe_qwen_session_audio(session_id: str, audio_path: Path) -> dict[str, Any]:
    """Legacy full-recording fallback using existing VAD segment boundaries.

    Live/report flow continues to reuse queued live turns. No forced aligner is
    used, so these are speech-segment bounds, not word-level timestamps.
    """
    from app.live_runtime import audio_runtime
    audio, sample_rate = librosa.load(audio_path, sr=TRANSCRIPTION_SAMPLE_RATE, mono=True)
    block_size = max(1, int(round(sample_rate * audio_runtime.BLOCK_SECONDS)))
    cursor = 0
    segments = []
    languages = set()
    while cursor < audio.size:
        vad = audio_runtime.extract_speech_segment_from_audio(audio[cursor:], sample_rate)
        if "end_block" not in vad:
            break
        start = (cursor + int(vad["start_block"]) * block_size) / sample_rate
        end_sample = min(audio.size, cursor + int(vad["end_block"]) * block_size)
        if end_sample <= cursor:
            break
        cursor = end_sample
        if not vad.get("ok"):
            continue
        text, language = qwen_asr_runtime.transcribe(vad["audio"], sample_rate)
        if not text:
            continue
        if language:
            languages.add(language)
        end = end_sample / sample_rate
        label, debug = estimate_segment_speaker(session_id=session_id, audio=audio,
            sample_rate=sample_rate, start=start, end=end)
        segments.append({"speaker": label, "start": round(start, 2), "end": round(end, 2),
            "text": text, "language": language, "transcription_engine": "qwen3_asr",
            "speaker_match_status": debug.get("speaker_match_status"),
            "matched_speaker": debug.get("matched_speaker"),
            "investigator_score": debug.get("investigator_score"),
            "interviewee_score": debug.get("interviewee_score"), "score_gap": debug.get("score_gap")})
    return TranscriptPayload(session_id=session_id, status="generated", segments=segments,
        language=", ".join(sorted(languages)) or None, created_at=datetime.utcnow().isoformat()).as_dict()


def estimate_segment_speaker(
    *,
    session_id: str,
    audio: np.ndarray,
    sample_rate: int,
    start: float,
    end: float,
) -> tuple[str, dict[str, Any]]:
    from app.live_runtime import speaker_runtime

    start_index = max(0, int(round(start * sample_rate)))
    end_index = min(audio.size, int(round(max(end, start + 0.1) * sample_rate)))
    segment_audio = audio[start_index:end_index]
    match_result = speaker_runtime.match_segment_with_cached_profiles(
        session_id=session_id,
        current_audio=segment_audio,
        sample_rate=sample_rate,
    )
    debug = match_result.as_debug_dict()
    matched_speaker = debug.get("matched_speaker")
    if matched_speaker == "investigator":
        return "Investigator", debug
    if matched_speaker == "interviewee":
        return "Interviewee", debug
    return "Unknown Speaker", debug


def load_whisper_model() -> Any:
    global _WHISPER_MODEL, _WHISPER_LOAD_ERROR
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL
    if _WHISPER_LOAD_ERROR is not None:
        raise _WHISPER_LOAD_ERROR

    try:
        from faster_whisper import WhisperModel
    except Exception as error:
        _WHISPER_LOAD_ERROR = RuntimeError("faster-whisper is not available.")
        raise _WHISPER_LOAD_ERROR from error

    try:
        _WHISPER_MODEL = WhisperModel(
            get_transcription_model_reference(),
            device=TRANSCRIPTION_DEVICE,
            compute_type=TRANSCRIPTION_COMPUTE_TYPE,
            local_files_only=True,
        )
    except Exception as error:
        _WHISPER_LOAD_ERROR = RuntimeError(
            "The configured local faster-whisper model could not be loaded."
        )
        raise _WHISPER_LOAD_ERROR from error
    return _WHISPER_MODEL


def get_transcription_model_reference() -> str:
    if TRANSCRIPTION_MODEL_PATH:
        if not Path(TRANSCRIPTION_MODEL_PATH).is_dir():
            raise RuntimeError("Configured local transcription model directory is missing.")
        return TRANSCRIPTION_MODEL_PATH

    configured_model_path = find_packaged_whisper_model(TRANSCRIPTION_MODEL_SIZE)
    if configured_model_path:
        return str(configured_model_path)

    fallback_model_path = (
        find_packaged_whisper_model(TRANSCRIPTION_FALLBACK_MODEL_SIZE)
        if TRANSCRIPTION_FALLBACK_MODEL_SIZE
        else None
    )
    if fallback_model_path:
        logging.getLogger(__name__).warning(
            "Transcription model %s is not bundled; using bundled %s.",
            TRANSCRIPTION_MODEL_SIZE, TRANSCRIPTION_FALLBACK_MODEL_SIZE,
        )
        return str(fallback_model_path)

    # WhisperModel receives a model identifier only to locate an already-cached
    # local snapshot. local_files_only=True above prevents runtime downloads.
    return TRANSCRIPTION_MODEL_SIZE


def find_packaged_whisper_model(model_size: str) -> Path | None:
    model_dir_name = f"faster-whisper-{model_size}"
    candidate_paths = [
        Path(os.getenv("APP_RESOURCE_ROOT", "")) / "backend" / "models" / model_dir_name
        if os.getenv("APP_RESOURCE_ROOT")
        else None,
        Path(os.getenv("APP_RESOURCE_ROOT", "")) / "models" / model_dir_name
        if os.getenv("APP_RESOURCE_ROOT")
        else None,
        Path(__file__).resolve().parents[2] / "models" / model_dir_name,
    ]
    for candidate_path in candidate_paths:
        if candidate_path and candidate_path.exists():
            return candidate_path
    return None


def ensure_session_audio(session_id: str) -> Path | None:
    audio_path = get_session_audio_path(session_id)
    if audio_path.exists():
        return audio_path

    recording_path = get_recording_path(session_id)
    if not recording_path.exists():
        return None

    SESSION_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        get_ffmpeg_executable(),
        "-y",
        "-i",
        str(recording_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(TRANSCRIPTION_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(audio_path),
    ]
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        if audio_path.exists():
            audio_path.unlink(missing_ok=True)
        return None
    return audio_path if audio_path.exists() else None


def get_session_audio_path(session_id: str) -> Path:
    return SESSION_AUDIO_DIR / f"{safe_session_id(session_id)}.wav"


def get_transcript_path(session_id: str) -> Path:
    return TRANSCRIPT_DIR / f"{safe_session_id(session_id)}.json"


def get_recording_path(session_id: str) -> Path:
    return SESSION_RECORDING_DIR / f"{safe_session_id(session_id)}.webm"


def safe_session_id(session_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", session_id)
