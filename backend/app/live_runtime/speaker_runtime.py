from __future__ import annotations

import base64
import binascii
import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
import torch.nn.functional as F

from app.desktop_paths import resource_path

SAMPLE_RATE = 16000
UNKNOWN_THRESHOLD = 0.35
MIN_SCORE_GAP = 0.06
MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_SAVEDIR = resource_path("pretrained_models", "spkrec-ecapa-voxceleb")

_CLASSIFIER: Any | None = None
_SESSION_PROFILE_CACHE: dict[str, dict[str, Any]] = {}


@dataclass
class SpeakerMatchResult:
    matched_speaker: str | None
    investigator_score: float | None
    interviewee_score: float | None
    score_gap: float | None
    speaker_match_status: str
    exclusion_reason: str | None = None

    def as_debug_dict(self) -> dict[str, Any]:
        return {
            "matched_speaker": self.matched_speaker,
            "speaker_label": self.matched_speaker,
            "investigator_score": self.investigator_score,
            "interviewee_score": self.interviewee_score,
            "score_gap": self.score_gap,
            "speaker_match_status": self.speaker_match_status,
            "exclusion_reason": self.exclusion_reason,
            "speaker_match_confidence": self.get_match_confidence(),
            "investigator_similarity": self.investigator_score,
            "interviewee_similarity": self.interviewee_score,
        }

    def get_match_confidence(self) -> float | None:
        if self.matched_speaker not in {"investigator", "interviewee"}:
            return None
        best_score = max(
            abs(float(self.investigator_score or 0.0)),
            abs(float(self.interviewee_score or 0.0)),
        )
        return round(max(0.0, min(1.0, best_score)), 3)


def match_completed_segment(
    *,
    session_id: str,
    current_audio: np.ndarray | None,
    sample_rate: int,
    audio_metadata: dict[str, Any] | None,
) -> SpeakerMatchResult:
    speaker_profiles = (audio_metadata or {}).get("speaker_profiles") or {}
    investigator_sample = (speaker_profiles.get("investigator") or {}).get(
        "audio_blob_base64"
    )
    interviewee_sample = (speaker_profiles.get("interviewee") or {}).get(
        "audio_blob_base64"
    )

    if not investigator_sample or not interviewee_sample:
        return SpeakerMatchResult(
            matched_speaker=None,
            investigator_score=None,
            interviewee_score=None,
            score_gap=None,
            speaker_match_status="not_calibrated",
        )

    if current_audio is None or sample_rate <= 0:
        return SpeakerMatchResult(
            matched_speaker="unknown",
            investigator_score=None,
            interviewee_score=None,
            score_gap=None,
            speaker_match_status="speaker_match_unavailable",
            exclusion_reason="speaker_match_unknown",
        )

    try:
        profiles = get_or_create_session_profiles(
            session_id=session_id,
            investigator_sample=investigator_sample,
            interviewee_sample=interviewee_sample,
        )
        current_embedding = get_embedding_from_array(current_audio, sample_rate)
    except Exception:
        return SpeakerMatchResult(
            matched_speaker="unknown",
            investigator_score=None,
            interviewee_score=None,
            score_gap=None,
            speaker_match_status="speaker_match_unavailable",
            exclusion_reason="speaker_match_unknown",
        )

    return classify_speaker(
        test_embedding=current_embedding,
        investigator_embedding=profiles["investigator_embedding"],
        interviewee_embedding=profiles["interviewee_embedding"],
    )


def match_segment_with_cached_profiles(
    *,
    session_id: str,
    current_audio: np.ndarray | None,
    sample_rate: int,
) -> SpeakerMatchResult:
    cached = _SESSION_PROFILE_CACHE.get(session_id)
    if not cached:
        return SpeakerMatchResult(
            matched_speaker="unknown",
            investigator_score=None,
            interviewee_score=None,
            score_gap=None,
            speaker_match_status="not_calibrated",
        )
    if current_audio is None or sample_rate <= 0:
        return SpeakerMatchResult(
            matched_speaker="unknown",
            investigator_score=None,
            interviewee_score=None,
            score_gap=None,
            speaker_match_status="speaker_match_unavailable",
        )
    try:
        current_embedding = get_embedding_from_array(current_audio, sample_rate)
    except Exception:
        return SpeakerMatchResult(
            matched_speaker="unknown",
            investigator_score=None,
            interviewee_score=None,
            score_gap=None,
            speaker_match_status="speaker_match_unavailable",
        )

    return classify_speaker(
        test_embedding=current_embedding,
        investigator_embedding=cached["investigator_embedding"],
        interviewee_embedding=cached["interviewee_embedding"],
    )


def get_or_create_session_profiles(
    *,
    session_id: str,
    investigator_sample: str,
    interviewee_sample: str,
) -> dict[str, Any]:
    fingerprint = profile_fingerprint(investigator_sample, interviewee_sample)
    cached = _SESSION_PROFILE_CACHE.get(session_id)
    if cached and cached.get("fingerprint") == fingerprint:
        return cached

    profiles = {
        "fingerprint": fingerprint,
        "investigator_embedding": get_embedding_from_base64(investigator_sample),
        "interviewee_embedding": get_embedding_from_base64(interviewee_sample),
    }
    _SESSION_PROFILE_CACHE[session_id] = profiles
    return profiles


def profile_fingerprint(investigator_sample: str, interviewee_sample: str) -> str:
    digest = hashlib.sha256()
    digest.update(investigator_sample.encode("utf-8"))
    digest.update(b"|")
    digest.update(interviewee_sample.encode("utf-8"))
    return digest.hexdigest()


def load_classifier() -> Any:
    global _CLASSIFIER
    if _CLASSIFIER is not None:
        return _CLASSIFIER

    try:
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
    except Exception as error:
        raise RuntimeError("SpeechBrain speaker model is not available.") from error

    _CLASSIFIER = EncoderClassifier.from_hparams(
        source=MODEL_SOURCE,
        savedir=str(MODEL_SAVEDIR),
        run_opts={"device": "cpu"},
        local_strategy=LocalStrategy.COPY,
    )
    return _CLASSIFIER


def get_embedding_from_base64(value: str) -> torch.Tensor:
    audio_bytes = decode_base64_payload(value)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
        audio_file.write(audio_bytes)
        audio_path = Path(audio_file.name)

    try:
        audio, sample_rate = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    finally:
        audio_path.unlink(missing_ok=True)

    return get_embedding_from_array(audio, sample_rate)


def get_embedding_from_array(audio: np.ndarray, sample_rate: int) -> torch.Tensor:
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    if audio.size == 0 or sample_rate <= 0:
        raise ValueError("Speaker segment is empty.")
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(
            audio.astype(np.float32),
            orig_sr=sample_rate,
            target_sr=SAMPLE_RATE,
        )
    waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    classifier = load_classifier()
    with torch.no_grad():
        return classifier.encode_batch(waveform)


def classify_speaker(
    *,
    test_embedding: torch.Tensor,
    investigator_embedding: torch.Tensor,
    interviewee_embedding: torch.Tensor,
) -> SpeakerMatchResult:
    investigator_score = cosine_similarity(test_embedding, investigator_embedding)
    interviewee_score = cosine_similarity(test_embedding, interviewee_embedding)
    best_score = max(investigator_score, interviewee_score)
    score_gap = abs(investigator_score - interviewee_score)

    if best_score < UNKNOWN_THRESHOLD or score_gap < MIN_SCORE_GAP:
        return SpeakerMatchResult(
            matched_speaker="unknown",
            investigator_score=round(investigator_score, 3),
            interviewee_score=round(interviewee_score, 3),
            score_gap=round(score_gap, 3),
            speaker_match_status="unknown",
            exclusion_reason="speaker_match_unknown",
        )

    if investigator_score > interviewee_score:
        return SpeakerMatchResult(
            matched_speaker="investigator",
            investigator_score=round(investigator_score, 3),
            interviewee_score=round(interviewee_score, 3),
            score_gap=round(score_gap, 3),
            speaker_match_status="matched",
            exclusion_reason="investigator_speech_excluded",
        )

    return SpeakerMatchResult(
        matched_speaker="interviewee",
        investigator_score=round(investigator_score, 3),
        interviewee_score=round(interviewee_score, 3),
        score_gap=round(score_gap, 3),
        speaker_match_status="matched",
    )


def cosine_similarity(first: torch.Tensor, second: torch.Tensor) -> float:
    first = first.squeeze()
    second = second.squeeze()
    return F.cosine_similarity(first.unsqueeze(0), second.unsqueeze(0)).item()


def decode_base64_payload(value: str) -> bytes:
    payload = value.split(",", 1)[1] if "," in value else value
    try:
        return base64.b64decode(payload, validate=True)
    except binascii.Error as error:
        raise ValueError("Invalid base64 audio payload") from error
