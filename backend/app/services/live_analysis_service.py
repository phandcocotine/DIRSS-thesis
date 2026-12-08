import base64
import binascii
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import librosa
import numpy as np
import pandas as pd
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

try:
    import mediapipe as mp
except ImportError:
    mp = None

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.live_runtime import (
    audio_runtime,
    facial_runtime,
    speaker_runtime,
)
from app.models.event_model import FusionEvent
from app.schemas.event_schema import EventCreate
from app.schemas.live_schema import (
    LiveAnalyzeWindowRequest,
    LiveDebugMetadata,
    LiveMarker,
)
from app.services.session_service import get_session_by_id

from ml.audio.predict_audio_cnn import DEFAULT_BEST_MODEL_PATH, predict_audio_array
from ml.facial.extract_casme2_features import (
    EYE_INDICES,
    EYEBROW_INDICES,
    MOUTH_INDICES,
    SequenceInfo,
    compute_landmark_delta,
)
from ml.facial.extract_casme2_objective_motion_features import (
    FrameData,
    build_feature_row,
    resize_for_flow,
)
from ml.facial.predict_facial_event import DEFAULT_MODEL_PATH as FACIAL_MODEL_PATH
from ml.facial.predict_facial_event import load_model_bundle
from ml.shared.neutral_label_mapping import (
    map_audio_label,
    map_facial_label,
    map_fused_label,
)


LIVE_EVENT_SOURCE = "live_window_analysis"
LIVE_FACIAL_CONFIDENCE_THRESHOLD = facial_runtime.CONFIDENCE_THRESHOLD
LIVE_AUDIO_CONFIDENCE_THRESHOLD = audio_runtime.CONFIDENCE_THRESHOLD
LIVE_MARKER_COOLDOWN_SECONDS = 5.0
LIVE_FRAME_BUFFER_LIMIT = 140
LIVE_FRAME_BUFFER_MIN_SIZE = facial_runtime.CANDIDATE_FRAME_COUNT
LIVE_FACIAL_PRE_FRAMES = 20
LIVE_FACIAL_POST_FRAMES = 20
LIVE_FACIAL_CANDIDATE_FRAMES = (
    LIVE_FACIAL_PRE_FRAMES + 1 + LIVE_FACIAL_POST_FRAMES
)
LIVE_FACIAL_ABS_MOTION_THRESHOLD = 0.018
LIVE_FACIAL_BASELINE_MULTIPLIER = 2.5
LIVE_FACIAL_REGION_DOMINANCE_RATIO = 1.15
LIVE_FACIAL_MIN_MOTION_INTENSITY = 0.09
LIVE_FACIAL_MIN_GLOBAL_MOTION = 0.0045
LIVE_FACIAL_MIN_REGION_MOTION = 0.006
LIVE_UPPER_FACE_MOTION_WEIGHT = 1.0
LIVE_LOWER_FACE_MOTION_WEIGHT = 1.75
LIVE_LOWER_FACE_MIN_MOTION = 0.004
LIVE_LOWER_FACE_PATTERN_THRESHOLD = 0.012
LIVE_UPPER_FACE_PATTERN_THRESHOLD = 0.010
LIVE_HIGH_INTENSITY_REGION_THRESHOLD = 0.014
LIVE_HIGH_INTENSITY_GLOBAL_THRESHOLD = 0.010
LIVE_HIGH_INTENSITY_CONFIDENCE_THRESHOLD = 0.50
LIVE_LOW_LIGHTING_SCORE_THRESHOLD = 0.35
LIVE_FUSION_WINDOW_SECONDS = 2.0
LIVE_AUDIO_BASELINE_LIMIT = 8
LIVE_AUDIO_MIN_ENERGY_CHANGE = 0.18
LIVE_AUDIO_MIN_SPECTRAL_CHANGE = 0.16
LIVE_AUDIO_INPUT_SAMPLE_RATE = 44100
LIVE_AUDIO_BLOCK_SECONDS = 0.10
LIVE_AUDIO_PRE_ROLL_SECONDS = 1.0
LIVE_AUDIO_START_MULTIPLIER = 3.0
LIVE_AUDIO_END_MULTIPLIER = 1.6
LIVE_AUDIO_MIN_ABS_START_RMS = 0.012
LIVE_AUDIO_MIN_SPEECH_SECONDS = 0.45
LIVE_AUDIO_END_SILENCE_SECONDS = 0.70
LIVE_AUDIO_MAX_SEGMENT_SECONDS = 7.0


@dataclass
class FrameBufferEntry:
    timestamp: float
    frame_number: int
    landmarks: np.ndarray
    gray_frame: np.ndarray
    lighting_score: float


@dataclass
class AudioFeatureEntry:
    timestamp: float
    rms_energy: float
    spectral_centroid: float
    zero_crossing_rate: float
    silence_ratio: float


LIVE_FRAME_BUFFERS: dict[str, deque[FrameBufferEntry]] = {}
LIVE_FACIAL_MOTION_HISTORY: dict[str, deque[float]] = {}
LIVE_AUDIO_FEATURE_BUFFERS: dict[str, deque[AudioFeatureEntry]] = {}
LIVE_RECENT_SOURCE_MARKERS: dict[str, deque[tuple[float, LiveMarker]]] = {}
LIVE_FACE_MESH: Any | None = None


def should_trigger_live_candidate(
    *,
    upper_motion: float,
    lower_motion: float,
    global_motion: float,
    motion_history: deque[float],
) -> tuple[bool, str, float, float]:
    """Backward-compatible name for the operational V1 trigger contract."""

    return facial_runtime.should_trigger_candidate(
        upper_motion,
        lower_motion,
        global_motion,
        motion_history,
    )


@dataclass
class LiveAnalysisResult:
    markers: list[LiveMarker]
    debug_metadata: list[LiveDebugMetadata]


@dataclass
class CandidateMarkerResult:
    markers: list[LiveMarker]
    debug_metadata: list[LiveDebugMetadata]
    use_fallback: bool = False


def analyze_live_window(
    db: Session,
    session_id: str,
    window_data: LiveAnalyzeWindowRequest,
) -> LiveAnalysisResult:
    """Analyze one short live window and store neutral review-support markers.

    Live inference stores markers only when existing trained model checks produce
    a review-support candidate. If browser media is unavailable or unusable, the
    request returns debug metadata without creating a stored event.
    """

    session = get_session_by_id(db=db, session_id=session_id)
    if session is None:
        raise LookupError(f"Session not found: {session_id}")

    candidate_result = build_candidate_markers(session, window_data)
    candidates = candidate_result.markers
    stored_markers: list[LiveMarker] = []
    debug_metadata: list[LiveDebugMetadata] = list(candidate_result.debug_metadata)

    if not candidates:
        if debug_metadata:
            return LiveAnalysisResult(markers=[], debug_metadata=debug_metadata)
        return LiveAnalysisResult(
            markers=[],
            debug_metadata=[
                LiveDebugMetadata(
                    marker_type="none",
                    inference_mode="model",
                skipped_reason="no_marker_candidate",
                raw_confidence=None,
                confidence_source="model_raw",
            )
            ],
        )

    for marker in candidates:
        skipped_reason = get_marker_skip_reason(
            db=db,
            session_id=session_id,
            window_data=window_data,
            marker=marker,
        )

        if skipped_reason is None:
            stored_marker, skipped_reason = store_live_marker(
                db=db,
                session_id=session_id,
                window_data=window_data,
                marker=marker,
            )
            if stored_marker is not None and skipped_reason is None:
                stored_markers.append(marker)

        debug_metadata.append(
            LiveDebugMetadata(
                marker_type=marker.type,
                inference_mode=marker.inference_mode,
                skipped_reason=skipped_reason,
                raw_confidence=get_raw_confidence(marker),
                confidence_source=marker.confidence_source,
                feature_type=marker.feature_type,
                buffer_size=marker.buffer_size,
                predicted_class_index=marker.predicted_class_index,
                mapped_pattern_category=marker.mapped_pattern_category,
                lighting_score=marker.lighting_score,
                upper_motion=marker.upper_motion,
                lower_motion=marker.lower_motion,
                global_motion=marker.global_motion,
                mouth_motion=marker.mouth_motion,
                eyebrow_eye_motion=marker.eyebrow_eye_motion,
                dominant_region=marker.dominant_region,
                facial_response_score=marker.facial_response_score,
                audio_response_score=marker.audio_response_score,
                model_confidence=marker.model_confidence,
                local_motion_score=marker.local_motion_score,
                temporal_spike_score=marker.temporal_spike_score,
                region_specificity_score=marker.region_specificity_score,
                energy_change_score=marker.energy_change_score,
                pitch_or_spectral_change_score=marker.pitch_or_spectral_change_score,
                pause_or_silence_score=marker.pause_or_silence_score,
                speech_related_mouth_motion=marker.speech_related_mouth_motion,
                normal_voice_activity=marker.normal_voice_activity,
                fusion_candidate=marker.fusion_candidate,
                fusion_skipped_reason=marker.fusion_skipped_reason,
                final_live_label=marker.final_live_label,
                debug_warning=marker.debug_warning,
                facial_trigger_reason=marker.facial_trigger_reason,
                facial_apex_index=marker.facial_apex_index,
                facial_top3=marker.facial_top3,
        audio_vad_state=marker.audio_vad_state,
        audio_noise_floor=marker.audio_noise_floor,
        audio_segment_duration=marker.audio_segment_duration,
        speaker_label=marker.speaker_label,
        matched_speaker=marker.matched_speaker,
        speaker_match_confidence=marker.speaker_match_confidence,
        investigator_similarity=marker.investigator_similarity,
        interviewee_similarity=marker.interviewee_similarity,
        investigator_score=marker.investigator_score,
        interviewee_score=marker.interviewee_score,
        score_gap=marker.score_gap,
        speaker_match_status=marker.speaker_match_status,
        exclusion_reason=marker.exclusion_reason,
        raw_model_output=marker.raw_model_output,
            )
        )

    return LiveAnalysisResult(
        markers=stored_markers,
        debug_metadata=debug_metadata,
    )


def build_candidate_markers(
    session,
    window_data: LiveAnalyzeWindowRequest,
) -> CandidateMarkerResult:
    model_result = build_model_markers(session, window_data)
    return model_result


def build_model_markers(
    session,
    window_data: LiveAnalyzeWindowRequest,
) -> CandidateMarkerResult:
    session_id = session.session_id
    markers: list[LiveMarker] = []
    debug_metadata: list[LiveDebugMetadata] = []

    if getattr(session, "facial_machine_mode", "v1") != "v1":
        facial_marker = None
        facial_debug = LiveDebugMetadata(
            marker_type="facial",
            inference_mode="disabled",
            skipped_reason="facial_inference_unavailable_for_historical_session",
            confidence_source="unavailable",
        )
        facial_use_fallback = False
    else:
        facial_marker, facial_debug, facial_use_fallback = attempt_facial_marker(
            session_id=session_id,
            window_data=window_data,
        )
    if facial_marker is not None:
        markers.append(facial_marker)
    elif facial_debug is not None:
        debug_metadata.append(facial_debug)

    audio_marker, audio_debug = attempt_audio_marker(
        session_id=session_id,
        window_data=window_data,
    )
    if audio_marker is not None:
        markers.append(audio_marker)
    elif audio_debug is not None:
        debug_metadata.append(audio_debug)

    if (
        facial_marker is not None
        and facial_marker.speech_related_mouth_motion
        and audio_debug is not None
        and audio_debug.normal_voice_activity
    ):
        markers = [marker for marker in markers if marker is not facial_marker]
        debug_metadata.append(
            build_skipped_marker_debug(
                marker=facial_marker,
                skipped_reason="speech_related_mouth_motion",
            )
        )
        facial_marker = None

    if facial_marker is not None and audio_marker is not None:
        fused_marker, fused_debug = build_fused_marker(
            facial_marker=facial_marker,
            audio_marker=audio_marker,
            timestamp=window_data.timestamp,
        )
        if fused_marker is not None:
            markers.append(fused_marker)
        elif fused_debug is not None:
            debug_metadata.append(fused_debug)
    elif facial_marker is not None:
        facial_timestamp = window_data.timestamp
        recent_audio = find_recent_source_marker(
            session_id=session_id,
            marker_type="audio",
            timestamp=facial_timestamp,
        )
        if recent_audio is not None:
            fused_marker, fused_debug = build_fused_marker(
                facial_marker=facial_marker,
                audio_marker=recent_audio,
                timestamp=window_data.timestamp,
            )
            if fused_marker is not None:
                markers.append(fused_marker)
            elif fused_debug is not None:
                debug_metadata.append(fused_debug)
    elif audio_marker is not None:
        recent_facial = find_recent_source_marker(
            session_id=session_id,
            marker_type="facial",
            timestamp=window_data.timestamp,
        )
        if recent_facial is not None:
            fused_marker, fused_debug = build_fused_marker(
                facial_marker=recent_facial,
                audio_marker=audio_marker,
                timestamp=window_data.timestamp,
            )
            if fused_marker is not None:
                markers.append(fused_marker)
            elif fused_debug is not None:
                debug_metadata.append(fused_debug)

    remember_recent_source_markers(
        session_id=session_id,
        timestamp=window_data.timestamp,
        markers=[marker for marker in markers if marker.type in {"facial", "audio"}],
    )

    return CandidateMarkerResult(
        markers=markers,
        debug_metadata=debug_metadata,
        use_fallback=facial_use_fallback and audio_marker is None,
    )


def get_recent_source_marker_buffer(session_id: str) -> deque[tuple[float, LiveMarker]]:
    if session_id not in LIVE_RECENT_SOURCE_MARKERS:
        LIVE_RECENT_SOURCE_MARKERS[session_id] = deque(maxlen=10)
    return LIVE_RECENT_SOURCE_MARKERS[session_id]


def remember_recent_source_markers(
    *,
    session_id: str,
    timestamp: float,
    markers: list[LiveMarker],
) -> None:
    recent = get_recent_source_marker_buffer(session_id)
    for marker in markers:
        recent.append((float(timestamp), marker))


def find_recent_source_marker(
    *,
    session_id: str,
    marker_type: str,
    timestamp: float,
) -> LiveMarker | None:
    recent = get_recent_source_marker_buffer(session_id)
    for marker_timestamp, marker in reversed(recent):
        if marker.type != marker_type:
            continue
        if abs(float(timestamp) - float(marker_timestamp)) <= LIVE_FUSION_WINDOW_SECONDS:
            return marker
    return None


def build_fused_marker(
    *,
    facial_marker: LiveMarker,
    audio_marker: LiveMarker,
    timestamp: float,
) -> tuple[LiveMarker | None, LiveDebugMetadata | None]:
    fusion_skipped_reason = get_fusion_skipped_reason(
        facial_marker=facial_marker,
        audio_marker=audio_marker,
    )
    if fusion_skipped_reason is not None:
        return (
            None,
            LiveDebugMetadata(
                marker_type="fused",
                inference_mode="model",
                skipped_reason=fusion_skipped_reason,
                raw_confidence=round(
                    (get_raw_confidence(facial_marker) + get_raw_confidence(audio_marker))
                    / 2,
                    3,
                ),
                confidence_source="model_raw",
                feature_type="movement_window",
                buffer_size=facial_marker.buffer_size,
                facial_response_score=facial_marker.facial_response_score,
                audio_response_score=audio_marker.audio_response_score,
                speech_related_mouth_motion=facial_marker.speech_related_mouth_motion,
                normal_voice_activity=audio_marker.normal_voice_activity,
                fusion_candidate=False,
                fusion_skipped_reason=fusion_skipped_reason,
                final_live_label=None,
                debug_warning=facial_marker.debug_warning,
                raw_model_output={
                    "facial_response_score": facial_marker.facial_response_score,
                    "audio_response_score": audio_marker.audio_response_score,
                    "speech_related_mouth_motion": facial_marker.speech_related_mouth_motion,
                    "normal_voice_activity": audio_marker.normal_voice_activity,
                    "fusion_skipped_reason": fusion_skipped_reason,
                    "facial_debug_warning": facial_marker.debug_warning,
                },
            ),
        )

    fused_label = "synchronized facial-vocal response pattern"
    fused_confidence = round(
        (get_raw_confidence(facial_marker) + get_raw_confidence(audio_marker)) / 2,
        3,
    )
    return (
        LiveMarker(
            type="fused",
            label=fused_label,
            confidence=fused_confidence,
            inference_mode="model",
            raw_confidence=fused_confidence,
            confidence_source="model_raw",
            feature_type="movement_window",
            buffer_size=facial_marker.buffer_size,
            mapped_pattern_category=fused_label,
            facial_response_score=facial_marker.facial_response_score,
            audio_response_score=audio_marker.audio_response_score,
            speech_related_mouth_motion=facial_marker.speech_related_mouth_motion,
            normal_voice_activity=audio_marker.normal_voice_activity,
            fusion_candidate=True,
            fusion_skipped_reason=None,
            final_live_label=fused_label,
            debug_warning=facial_marker.debug_warning,
            raw_model_output={
                "facial_confidence": facial_marker.confidence,
                "audio_confidence": audio_marker.confidence,
                "experimental_facial_marker": False,
                "facial_response_score": facial_marker.facial_response_score,
                "audio_response_score": audio_marker.audio_response_score,
                "facial_pattern_category": facial_marker.mapped_pattern_category,
                "audio_pattern_category": audio_marker.mapped_pattern_category,
                "mapped_pattern_category": fused_label,
                "facial_threshold": LIVE_FACIAL_CONFIDENCE_THRESHOLD,
                "audio_threshold": LIVE_AUDIO_CONFIDENCE_THRESHOLD,
                "confidence_source": "average_model_raw",
                "fusion_candidate": True,
                "facial_debug_warning": facial_marker.debug_warning,
            },
        ),
        None,
    )


def get_fusion_skipped_reason(
    *,
    facial_marker: LiveMarker,
    audio_marker: LiveMarker,
) -> str | None:
    if audio_marker.normal_voice_activity:
        return "normal_voice_activity"
    if facial_marker.speech_related_mouth_motion:
        return "speech_related_mouth_motion"
    return None


def build_skipped_marker_debug(
    *,
    marker: LiveMarker,
    skipped_reason: str,
) -> LiveDebugMetadata:
    return LiveDebugMetadata(
        marker_type=marker.type,
        inference_mode=marker.inference_mode,
        skipped_reason=skipped_reason,
        raw_confidence=get_raw_confidence(marker),
        confidence_source=marker.confidence_source,
        feature_type=marker.feature_type,
        buffer_size=marker.buffer_size,
        predicted_class_index=marker.predicted_class_index,
        mapped_pattern_category=marker.mapped_pattern_category,
        lighting_score=marker.lighting_score,
        upper_motion=marker.upper_motion,
        lower_motion=marker.lower_motion,
        global_motion=marker.global_motion,
        mouth_motion=marker.mouth_motion,
        eyebrow_eye_motion=marker.eyebrow_eye_motion,
        dominant_region=marker.dominant_region,
        facial_response_score=marker.facial_response_score,
        audio_response_score=marker.audio_response_score,
        model_confidence=marker.model_confidence,
        local_motion_score=marker.local_motion_score,
        temporal_spike_score=marker.temporal_spike_score,
        region_specificity_score=marker.region_specificity_score,
        energy_change_score=marker.energy_change_score,
        pitch_or_spectral_change_score=marker.pitch_or_spectral_change_score,
        pause_or_silence_score=marker.pause_or_silence_score,
        speech_related_mouth_motion=marker.speech_related_mouth_motion,
        normal_voice_activity=marker.normal_voice_activity,
        fusion_candidate=False,
        final_live_label=None,
        debug_warning=marker.debug_warning,
        facial_trigger_reason=marker.facial_trigger_reason,
        facial_apex_index=marker.facial_apex_index,
        facial_top3=marker.facial_top3,
        audio_vad_state=marker.audio_vad_state,
        audio_noise_floor=marker.audio_noise_floor,
        audio_segment_duration=marker.audio_segment_duration,
        speaker_label=marker.speaker_label,
        matched_speaker=marker.matched_speaker,
        speaker_match_confidence=marker.speaker_match_confidence,
        investigator_similarity=marker.investigator_similarity,
        interviewee_similarity=marker.interviewee_similarity,
        investigator_score=marker.investigator_score,
        interviewee_score=marker.interviewee_score,
        score_gap=marker.score_gap,
        speaker_match_status=marker.speaker_match_status,
        exclusion_reason=marker.exclusion_reason,
        raw_model_output=marker.raw_model_output,
    )


def attempt_facial_marker(
    *,
    session_id: str,
    window_data: LiveAnalyzeWindowRequest,
) -> tuple[LiveMarker | None, LiveDebugMetadata | None, bool]:
    frame_payloads = get_frame_payloads(window_data)
    if not frame_payloads:
        return (
            None,
            LiveDebugMetadata(
                marker_type="facial",
                inference_mode="fallback",
                skipped_reason="no_frame_payload",
                confidence_source="model_raw",
                feature_type="movement_window",
                buffer_size=get_frame_buffer_size(session_id),
            ),
            True,
        )

    try:
        decode_started_at = time.perf_counter()
        frames_bgr = decode_frame_payloads_to_bgr(frame_payloads)
        decode_ms = (time.perf_counter() - decode_started_at) * 1000.0
        frame_metadata = dict(window_data.frame_metadata or {})
        timestamp_samples = list(frame_metadata.get("frame_timestamps") or [])
        analysis = facial_runtime.analyze_frame_sequence(
            frames_bgr,
            static_image_mode=True,
            mirror=False,
        )
        inference_ms = (time.perf_counter() - inference_started_at) * 1000.0
        timestamp_metrics = facial_runtime.summarize_capture_timestamps(
            frame_metadata.get("frame_timestamps"),
            expected_interval_ms=frame_metadata.get("capture_interval_ms"),
        )
        feature_debug = {
            **analysis.get("debug", {}),
            "transport_frame_count": len(frame_payloads),
            "decoded_frame_count": len(frames_bgr),
            "decode_time_ms": round(decode_ms, 2),
            "facial_inference_time_ms": round(inference_ms, 2),
            "end_to_end_backend_time_ms": round(decode_ms + inference_ms, 2),
            "capture_metrics": frame_metadata,
            "server_timestamp_metrics": timestamp_metrics,
        }
        buffer_size = int(feature_debug.get("buffer_size") or len(frames_bgr))
        if not analysis.get("ok"):
            skipped_reason = str(
                analysis.get("reason")
                or feature_debug.get("trigger_reason")
                or "motion_trigger_not_ready"
            )
            return (
                None,
                LiveDebugMetadata(
                    marker_type="facial",
                    inference_mode="model",
                    skipped_reason=skipped_reason,
                    raw_confidence=0.0,
                    confidence_source="model_raw",
                    feature_type="casme2_apex_motion",
                    buffer_size=buffer_size,
                    lighting_score=feature_debug.get("lighting_score"),
                    upper_motion=feature_debug.get("upper_motion"),
                    lower_motion=feature_debug.get("lower_motion"),
                    global_motion=feature_debug.get("global_motion"),
                    mouth_motion=feature_debug.get("mouth_motion"),
                    eyebrow_eye_motion=feature_debug.get("eyebrow_eye_motion"),
                    dominant_region=feature_debug.get("dominant_region"),
                    debug_warning=get_lighting_debug_warning(feature_debug),
                    facial_trigger_reason=feature_debug.get("trigger_reason"),
                    facial_apex_index=feature_debug.get("apex_index"),
                    raw_model_output=feature_debug,
                ),
                False,
            )

        prediction = analysis.get("prediction", {})
        raw_confidence = round(float(prediction.get("confidence", 0.0)), 3)
        mapped_pattern_category = prediction.get("neutral_facial_label") or (
            facial_runtime.map_facial_internal_label_to_neutral(
                prediction.get("internal_label")
            )
        )
        label = constrain_facial_label(mapped_pattern_category)
        predicted_class_index = get_predicted_class_index(prediction)
        speech_related_mouth_motion = (
            feature_debug.get("dominant_region") == "lower"
            and str(feature_debug.get("trigger_reason")) == "speech_like_repeated_mouth_motion"
        )
        if raw_confidence < LIVE_FACIAL_CONFIDENCE_THRESHOLD:
            skipped_reason = "low_confidence"
        else:
            skipped_reason = None

        if skipped_reason is not None:
            return (
                None,
                LiveDebugMetadata(
                    marker_type="facial",
                    inference_mode="model",
                    skipped_reason=skipped_reason,
                    raw_confidence=raw_confidence,
                    confidence_source="model_raw",
                    feature_type="casme2_apex_motion",
                    buffer_size=buffer_size,
                    predicted_class_index=predicted_class_index,
                    mapped_pattern_category=label,
                    lighting_score=feature_debug.get("lighting_score"),
                    upper_motion=feature_debug.get("upper_motion"),
                    lower_motion=feature_debug.get("lower_motion"),
                    global_motion=feature_debug.get("global_motion"),
                    mouth_motion=feature_debug.get("mouth_motion"),
                    eyebrow_eye_motion=feature_debug.get("eyebrow_eye_motion"),
                    dominant_region=feature_debug.get("dominant_region"),
                    model_confidence=raw_confidence,
                    speech_related_mouth_motion=speech_related_mouth_motion,
                    normal_voice_activity=False,
                    fusion_candidate=False,
                    final_live_label=None,
                    debug_warning=get_lighting_debug_warning(feature_debug),
                    facial_trigger_reason=feature_debug.get("trigger_reason"),
                    facial_apex_index=feature_debug.get("apex_index"),
                    facial_top3=prediction.get("top3"),
                    raw_model_output={
                        **feature_debug,
                        "raw_model_confidence": raw_confidence,
                        "confidence_threshold": LIVE_FACIAL_CONFIDENCE_THRESHOLD,
                        "predicted_class_index": predicted_class_index,
                        "mapped_pattern_category": label,
                        "confidence_source": "model_raw",
                        "label_mode": prediction.get("label_mode"),
                        "internal_label": prediction.get("internal_label"),
                        "top3": prediction.get("top3"),
                        "model_path": str(facial_runtime.MODEL_PATH),
                    },
                ),
                False,
            )
        return (
            LiveMarker(
                type="facial",
                label=label,
                class_scores=prediction.get("class_scores", []),
                confidence=raw_confidence,
                inference_mode="model",
                raw_confidence=raw_confidence,
                confidence_source="model_raw",
                feature_type="casme2_apex_motion",
                buffer_size=buffer_size,
                predicted_class_index=predicted_class_index,
                mapped_pattern_category=label,
                lighting_score=feature_debug.get("lighting_score"),
                upper_motion=feature_debug.get("upper_motion"),
                lower_motion=feature_debug.get("lower_motion"),
                global_motion=feature_debug.get("global_motion"),
                mouth_motion=feature_debug.get("mouth_motion"),
                eyebrow_eye_motion=feature_debug.get("eyebrow_eye_motion"),
                dominant_region=feature_debug.get("dominant_region"),
                model_confidence=raw_confidence,
                speech_related_mouth_motion=speech_related_mouth_motion,
                normal_voice_activity=False,
                fusion_candidate=False,
                final_live_label=label,
                debug_warning=get_lighting_debug_warning(feature_debug),
                facial_trigger_reason=feature_debug.get("trigger_reason"),
                facial_apex_index=feature_debug.get("apex_index"),
                facial_top3=prediction.get("top3"),
                raw_model_output={
                    **feature_debug,
                    "raw_model_confidence": raw_confidence,
                    "confidence_threshold": LIVE_FACIAL_CONFIDENCE_THRESHOLD,
                    "predicted_class_index": predicted_class_index,
                    "mapped_pattern_category": label,
                    "probabilities_flat": raw_confidence <= 0.35,
                    "confidence_source": "model_raw",
                    "label_mode": prediction.get("label_mode"),
                    "internal_label": prediction.get("internal_label"),
                    "top3": prediction.get("top3"),
                    "model_path": str(facial_runtime.MODEL_PATH),
                },
            ),
            None,
            False,
        )
    except Exception as error:
        error_message = str(error)
        return (
            None,
            LiveDebugMetadata(
                marker_type="facial",
                inference_mode="fallback",
                skipped_reason="facial_inference_unavailable",
                confidence_source="model_raw",
                feature_type="movement_window",
                buffer_size=get_frame_buffer_size(session_id),
                raw_model_output={
                    "error_type": type(error).__name__,
                    "error_message": error_message,
                    "model_path": str(facial_runtime.MODEL_PATH),
                },
            ),
            True,
        )


def attempt_audio_marker(
    *,
    session_id: str,
    window_data: LiveAnalyzeWindowRequest,
) -> tuple[LiveMarker | None, LiveDebugMetadata | None]:
    if not window_data.audio_blob_base64:
        return None, None

    try:
        audio_bytes = decode_base64_payload(window_data.audio_blob_base64)
        audio_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        try:
            audio_file.write(audio_bytes)
            audio_path = Path(audio_file.name)
        finally:
            audio_file.close()

        try:
            try:
                audio, sample_rate = librosa.load(
                    audio_path,
                    sr=audio_runtime.INPUT_SAMPLE_RATE,
                    mono=True,
                )
            except Exception as error:
                audio_result = {
                    "ok": False,
                    "reason": "audio_decode_unavailable",
                    "vad_state": "decode_error",
                    "noise_floor": 0.0,
                    "start_threshold": audio_runtime.MIN_ABS_START_RMS,
                    "end_threshold": 0.0,
                    "segment_duration": 0.0,
                    "error_type": type(error).__name__,
                }
                return (
                    None,
                    LiveDebugMetadata(
                        marker_type="audio",
                        inference_mode="model",
                        skipped_reason="audio_decode_unavailable",
                        confidence_source="model_raw",
                        audio_vad_state=audio_result["vad_state"],
                        audio_noise_floor=audio_result["noise_floor"],
                        audio_segment_duration=audio_result["segment_duration"],
                        fusion_candidate=False,
                        final_live_label=None,
                        raw_model_output=audio_result,
                    ),
                )

            vad_result = audio_runtime.extract_speech_segment_from_audio(
                np.asarray(audio, dtype=np.float32),
                int(sample_rate),
                noise_floor=(window_data.audio_metadata or {}).get("noise_floor"),
            )
            if not vad_result.get("ok"):
                return (
                    None,
                    LiveDebugMetadata(
                        marker_type="audio",
                        inference_mode="model",
                        skipped_reason=vad_result.get("reason", "vad_unavailable"),
                        confidence_source="model_raw",
                        audio_vad_state=vad_result.get("vad_state"),
                        audio_noise_floor=vad_result.get("noise_floor"),
                        audio_segment_duration=vad_result.get("segment_duration"),
                        fusion_candidate=False,
                        final_live_label=None,
                        raw_model_output=vad_result,
                    ),
                )

            audio_metadata = window_data.audio_metadata or {}
            capture_channel = str(audio_metadata.get("capture_channel") or "single")
            if capture_channel == "investigator":
                speaker_match = {
                    "capture_channel": "investigator",
                    "speaker_label": "investigator",
                    "matched_speaker": "investigator",
                    "speaker_match_confidence": None,
                    "investigator_similarity": None,
                    "interviewee_similarity": None,
                    "investigator_score": None,
                    "interviewee_score": None,
                    "score_gap": None,
                    "speaker_match_status": "dedicated_investigator_channel",
                    "exclusion_reason": "investigator_dedicated_channel_excluded",
                }
            else:
                speaker_match = speaker_runtime.match_completed_segment(
                    session_id=session_id,
                    current_audio=vad_result.get("audio"),
                    sample_rate=int(vad_result.get("sample_rate", 0) or 0),
                    audio_metadata=audio_metadata,
                ).as_debug_dict()
                if capture_channel == "interviewee":
                    speaker_match["capture_channel"] = "interviewee"
                    speaker_match["profile_match_status"] = speaker_match.get(
                        "speaker_match_status"
                    )
                    speaker_match["speaker_label"] = "interviewee"
                    speaker_match["matched_speaker"] = "interviewee"
                    speaker_match["speaker_match_status"] = "dedicated_interviewee_channel"
                    speaker_match["exclusion_reason"] = None
            try:
                from app.services.transcription_service import (
                    append_live_transcript_segment_async,
                )

                append_live_transcript_segment_async(
                    session_id=session_id,
                    audio=vad_result.get("audio"),
                    sample_rate=int(vad_result.get("sample_rate", 0) or 0),
                    timestamp=window_data.timestamp,
                    segment_duration=float(vad_result.get("segment_duration") or 0.0),
                    speaker_match=speaker_match,
                )
                speaker_match["transcript_status"] = "queued_live_segment"
            except Exception as error:
                speaker_match["transcript_status"] = "live_segment_unavailable"
                speaker_match["transcript_error_type"] = type(error).__name__
            if speaker_match.get("matched_speaker") in {"investigator", "unknown"}:
                skipped_reason = str(
                    speaker_match.get("exclusion_reason") or "speaker_match_unknown"
                )
                return (
                    None,
                    LiveDebugMetadata(
                        marker_type="audio",
                        inference_mode="model",
                        skipped_reason=skipped_reason,
                        confidence_source="model_raw",
                        audio_vad_state=vad_result.get("vad_state"),
                        audio_noise_floor=vad_result.get("noise_floor"),
                        audio_segment_duration=vad_result.get("segment_duration"),
                        fusion_candidate=False,
                        final_live_label=None,
                        speaker_label=speaker_match.get("speaker_label"),
                        matched_speaker=speaker_match.get("matched_speaker"),
                        speaker_match_confidence=speaker_match.get(
                            "speaker_match_confidence"
                        ),
                        investigator_similarity=speaker_match.get(
                            "investigator_similarity"
                        ),
                        interviewee_similarity=speaker_match.get(
                            "interviewee_similarity"
                        ),
                        investigator_score=speaker_match.get("investigator_score"),
                        interviewee_score=speaker_match.get("interviewee_score"),
                        score_gap=speaker_match.get("score_gap"),
                        speaker_match_status=speaker_match.get(
                            "speaker_match_status"
                        ),
                        exclusion_reason=skipped_reason,
                        raw_model_output={
                            **sanitize_audio_runtime_debug(vad_result),
                            **speaker_match,
                            "defense_note": (
                                "Session-only speaker profile matching reduces "
                                "investigator speech interference during vocal "
                                "response analysis. It does not perform permanent "
                                "biometric identification."
                            ),
                        },
                    ),
                )

            model_bundle = audio_runtime.load_audio_model()
            prediction = audio_runtime.predict_audio_array(
                model=model_bundle["model"],
                checkpoint=model_bundle["checkpoint"],
                audio=vad_result["audio"],
                input_sr=int(vad_result["sample_rate"]),
            )
            normal_voice_activity = audio_runtime.is_normal_voice_activity(prediction)
            audio_response_debug = {
                "vad_state": vad_result.get("vad_state"),
                "noise_floor": vad_result.get("noise_floor"),
                "start_threshold": vad_result.get("start_threshold"),
                "end_threshold": vad_result.get("end_threshold"),
                "segment_duration": vad_result.get("segment_duration"),
                "pre_roll_seconds": vad_result.get("pre_roll_seconds"),
                "normal_voice_activity": normal_voice_activity,
                "top3": prediction.get("top3", []),
                "model_path": str(audio_runtime.MODEL_PATH),
                "confidence_threshold": LIVE_AUDIO_CONFIDENCE_THRESHOLD,
                "aggregation": prediction.get("aggregation"),
                "segments_used": prediction.get("segments_used"),
                "model_sample_rate": prediction.get("model_sample_rate"),
                "n_mels": prediction.get("n_mels"),
                "segment_seconds": prediction.get("segment_seconds"),
                "target_frames": prediction.get("target_frames"),
                "audio_response_score": round(float(prediction.get("confidence", 0.0)), 3),
                "model_confidence": round(float(prediction.get("confidence", 0.0)), 3),
                "energy_change_score": None,
                "pitch_or_spectral_change_score": None,
                "pause_or_silence_score": None,
                **speaker_match,
            }
        finally:
            audio_path.unlink(missing_ok=True)

        mapped_pattern_category = prediction.get("display_label") or "vocal response detected"
        label = constrain_audio_label(mapped_pattern_category)
        raw_confidence = round(float(prediction.get("confidence", 0.0)), 3)
        predicted_class_index = get_predicted_class_index(prediction)
        if raw_confidence < LIVE_AUDIO_CONFIDENCE_THRESHOLD:
            skipped_reason = "low_confidence"
        elif audio_response_debug["normal_voice_activity"]:
            skipped_reason = "normal_voice_activity"
        else:
            skipped_reason = None

        if skipped_reason is not None:
            return (
                None,
                LiveDebugMetadata(
                    marker_type="audio",
                    inference_mode="model",
                    skipped_reason=skipped_reason,
                    raw_confidence=raw_confidence,
                    confidence_source="model_raw",
                    predicted_class_index=predicted_class_index,
                    mapped_pattern_category=label,
                    audio_response_score=audio_response_debug["audio_response_score"],
                    model_confidence=raw_confidence,
                    energy_change_score=audio_response_debug.get("energy_change_score"),
                    pitch_or_spectral_change_score=audio_response_debug.get(
                        "pitch_or_spectral_change_score"
                    ),
                    pause_or_silence_score=audio_response_debug.get("pause_or_silence_score"),
                    normal_voice_activity=audio_response_debug["normal_voice_activity"],
                    fusion_candidate=False,
                    final_live_label=None,
                    audio_vad_state=audio_response_debug["vad_state"],
                    audio_noise_floor=audio_response_debug["noise_floor"],
                    audio_segment_duration=audio_response_debug["segment_duration"],
                    speaker_label=audio_response_debug.get("speaker_label"),
                    matched_speaker=audio_response_debug.get("matched_speaker"),
                    speaker_match_confidence=audio_response_debug.get(
                        "speaker_match_confidence"
                    ),
                    investigator_similarity=audio_response_debug.get(
                        "investigator_similarity"
                    ),
                    interviewee_similarity=audio_response_debug.get(
                        "interviewee_similarity"
                    ),
                    investigator_score=audio_response_debug.get("investigator_score"),
                    interviewee_score=audio_response_debug.get("interviewee_score"),
                    score_gap=audio_response_debug.get("score_gap"),
                    speaker_match_status=audio_response_debug.get(
                        "speaker_match_status"
                    ),
                    exclusion_reason=audio_response_debug.get("exclusion_reason"),
                    raw_model_output={
                        **audio_response_debug,
                        "raw_model_confidence": raw_confidence,
                        "confidence_threshold": LIVE_AUDIO_CONFIDENCE_THRESHOLD,
                        "predicted_class_index": predicted_class_index,
                        "mapped_pattern_category": label,
                        "confidence_source": "model_raw",
                        "aggregation": prediction.get("aggregation"),
                        "segments_used": prediction.get("segments_used"),
                        "top3": prediction.get("top3"),
                        "model_path": str(audio_runtime.MODEL_PATH),
                    },
                ),
            )
        return LiveMarker(
            type="audio",
            label=label,
            class_scores=prediction.get("class_scores", []),
            confidence=raw_confidence,
            inference_mode="model",
            raw_confidence=raw_confidence,
            confidence_source="model_raw",
            predicted_class_index=predicted_class_index,
            mapped_pattern_category=label,
            audio_response_score=audio_response_debug["audio_response_score"],
            model_confidence=raw_confidence,
            energy_change_score=audio_response_debug.get("energy_change_score"),
            pitch_or_spectral_change_score=audio_response_debug.get(
                "pitch_or_spectral_change_score"
            ),
            pause_or_silence_score=audio_response_debug.get("pause_or_silence_score"),
            normal_voice_activity=audio_response_debug["normal_voice_activity"],
            fusion_candidate=False,
            final_live_label=label,
            audio_vad_state=audio_response_debug["vad_state"],
            audio_noise_floor=audio_response_debug["noise_floor"],
            audio_segment_duration=audio_response_debug["segment_duration"],
            speaker_label=audio_response_debug.get("speaker_label"),
            matched_speaker=audio_response_debug.get("matched_speaker"),
            speaker_match_confidence=audio_response_debug.get("speaker_match_confidence"),
            investigator_similarity=audio_response_debug.get("investigator_similarity"),
            interviewee_similarity=audio_response_debug.get("interviewee_similarity"),
            investigator_score=audio_response_debug.get("investigator_score"),
            interviewee_score=audio_response_debug.get("interviewee_score"),
            score_gap=audio_response_debug.get("score_gap"),
            speaker_match_status=audio_response_debug.get("speaker_match_status"),
            exclusion_reason=audio_response_debug.get("exclusion_reason"),
            raw_model_output={
                **audio_response_debug,
                "raw_model_confidence": raw_confidence,
                "confidence_threshold": LIVE_AUDIO_CONFIDENCE_THRESHOLD,
                "predicted_class_index": predicted_class_index,
                "mapped_pattern_category": label,
                "confidence_source": "model_raw",
                "aggregation": prediction.get("aggregation"),
                "segments_used": prediction.get("segments_used"),
                "top3": prediction.get("top3"),
                "model_path": str(audio_runtime.MODEL_PATH),
            },
        ), None
    except Exception:
        return None, None


def sanitize_audio_runtime_debug(value: dict[str, Any]) -> dict[str, Any]:
    return {
        key: item
        for key, item in value.items()
        if key not in {"audio"} and is_json_safe_debug_value(item)
    }


def is_json_safe_debug_value(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool, list, dict))


def decode_base64_payload(value: str) -> bytes:
    payload = value.split(",", 1)[1] if "," in value else value
    try:
        return base64.b64decode(payload, validate=True)
    except binascii.Error as error:
        raise ValueError("Invalid base64 media payload") from error


def decode_frame_payloads_to_bgr(frame_payloads: list[str]) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for payload in frame_payloads:
        image_bytes = decode_base64_payload(payload)
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image_bgr is not None:
            frames.append(image_bgr)
    return frames


def get_frame_payloads(window_data: LiveAnalyzeWindowRequest) -> list[str]:
    payloads = list(window_data.frame_sequence_base64 or [])
    # The browser's rolling sequence already includes the newest sampled frame.
    # Appending a separately captured image can duplicate/reorder the tail.
    if not payloads and window_data.frame_image_base64:
        payloads.append(window_data.frame_image_base64)
    return payloads[-LIVE_FRAME_BUFFER_LIMIT:]


def get_frame_buffer_size(session_id: str) -> int:
    return len(LIVE_FRAME_BUFFERS.get(session_id, []))

def get_dominant_region(*, upper_motion: float, lower_motion: float) -> str:
    if max(upper_motion, lower_motion) < LIVE_FACIAL_MIN_REGION_MOTION:
        return "none"
    if lower_motion >= upper_motion * 1.1 and lower_motion >= LIVE_LOWER_FACE_MIN_MOTION:
        return "lower"
    if upper_motion >= lower_motion * 1.1 and upper_motion >= LIVE_LOWER_FACE_MIN_MOTION:
        return "upper"
    return "mixed"


def facial_motion_is_too_low(feature_debug: dict[str, Any]) -> bool:
    motion_intensity = float(feature_debug.get("motion_intensity", 0.0))
    global_motion = float(feature_debug.get("global_motion", 0.0))
    upper_motion = float(feature_debug.get("upper_motion", 0.0))
    lower_motion = float(feature_debug.get("lower_motion", 0.0))
    region_motion = max(upper_motion, lower_motion)

    return (
        motion_intensity < LIVE_FACIAL_MIN_MOTION_INTENSITY
        and global_motion < LIVE_FACIAL_MIN_GLOBAL_MOTION
        and region_motion < LIVE_FACIAL_MIN_REGION_MOTION
    )


def clamp_score(value: float) -> float:
    return round(max(0.0, min(float(value), 1.0)), 3)


def get_lighting_debug_warning(feature_debug: dict[str, Any]) -> str | None:
    lighting_score = float(feature_debug.get("lighting_score", 1.0))
    if lighting_score < LIVE_LOW_LIGHTING_SCORE_THRESHOLD:
        return "low_lighting_quality"
    return None


def build_facial_signal_debug(
    *,
    model_confidence: float,
    feature_debug: dict[str, Any],
) -> dict[str, Any]:
    upper_motion = float(feature_debug.get("upper_motion", 0.0))
    lower_motion = float(feature_debug.get("lower_motion", 0.0))
    global_motion = float(feature_debug.get("global_motion", 0.0))
    mean_motion = float(feature_debug.get("mean_motion_intensity", 0.0))
    max_motion = float(feature_debug.get("max_motion_intensity", 0.0))
    spike_ratio = max_motion / max(global_motion, mean_motion, 0.001)
    speech_related_mouth_motion = (
        lower_motion > upper_motion * 1.35
        and upper_motion < LIVE_UPPER_FACE_PATTERN_THRESHOLD
        and spike_ratio < 2.25
        and global_motion < LIVE_HIGH_INTENSITY_GLOBAL_THRESHOLD
    )
    return {
        "model_confidence": round(model_confidence, 3),
        "speech_related_mouth_motion": speech_related_mouth_motion,
        "debug_warning": get_lighting_debug_warning(feature_debug),
        "camera_or_lighting_noise": facial_motion_has_noise_risk(feature_debug),
    }


def split_motion_values(motion_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if motion_values.size == 0:
        return motion_values, motion_values
    midpoint = max(1, motion_values.size // 2)
    second_half = motion_values[midpoint:]
    if second_half.size == 0:
        second_half = motion_values[-1:]
    return motion_values[:midpoint], second_half


def summarize_motion_regions(normalized_diffs: list[np.ndarray]) -> dict[str, float]:
    if not normalized_diffs:
        return {
            "eyebrow": 0.0,
            "left_eyebrow": 0.0,
            "right_eyebrow": 0.0,
            "eye": 0.0,
            "left_eye": 0.0,
            "right_eye": 0.0,
            "mouth": 0.0,
            "upper_lip": 0.0,
            "lower_lip": 0.0,
            "left_mouth": 0.0,
            "right_mouth": 0.0,
            "flow_eyebrow": 0.0,
            "flow_eye": 0.0,
            "flow_mouth": 0.0,
        }

    stacked = np.stack(normalized_diffs)
    height, width = stacked.shape[1], stacked.shape[2]
    left = slice(0, width // 2)
    right = slice(width // 2, width)
    eyebrow = slice(int(height * 0.18), int(height * 0.38))
    eye = slice(int(height * 0.32), int(height * 0.55))
    mouth = slice(int(height * 0.58), int(height * 0.9))
    upper_lip = slice(int(height * 0.58), int(height * 0.73))
    lower_lip = slice(int(height * 0.7), int(height * 0.9))

    return {
        "eyebrow": float(stacked[:, eyebrow, :].mean()),
        "left_eyebrow": float(stacked[:, eyebrow, left].mean()),
        "right_eyebrow": float(stacked[:, eyebrow, right].mean()),
        "eye": float(stacked[:, eye, :].mean()),
        "left_eye": float(stacked[:, eye, left].mean()),
        "right_eye": float(stacked[:, eye, right].mean()),
        "mouth": float(stacked[:, mouth, :].mean()),
        "upper_lip": float(stacked[:, upper_lip, :].mean()),
        "lower_lip": float(stacked[:, lower_lip, :].mean()),
        "left_mouth": float(stacked[:, mouth, left].mean()),
        "right_mouth": float(stacked[:, mouth, right].mean()),
        "flow_eyebrow": float(stacked[:, eyebrow, :].mean()),
        "flow_eye": float(stacked[:, eye, :].mean()),
        "flow_mouth": float(stacked[:, mouth, :].mean()),
    }


def build_flow_direction_bins(
    flow_magnitudes: list[np.ndarray],
    flow_angles: list[np.ndarray],
) -> list[float]:
    if not flow_magnitudes or not flow_angles:
        return [0.0] * 8

    magnitudes = np.concatenate([magnitude.reshape(-1) for magnitude in flow_magnitudes])
    angles = np.concatenate([angle.reshape(-1) for angle in flow_angles])
    bins, _ = np.histogram(
        angles,
        bins=8,
        range=(0, 2 * np.pi),
        weights=magnitudes,
    )
    total = float(bins.sum())
    if total <= 0:
        return [0.0] * 8
    return [float(value / total) for value in bins]


def build_basic_frame_features(image_bytes: bytes) -> dict[str, float]:
    byte_count = max(len(image_bytes), 1)
    sample = image_bytes[:4096]
    average_byte = sum(sample) / max(len(sample), 1)
    byte_range = max(sample, default=0) - min(sample, default=0)
    normalized_average = average_byte / 255
    normalized_range = byte_range / 255

    return {
        "average_landmark_displacement": normalized_average,
        "max_landmark_displacement": normalized_range,
        "displacement_std": normalized_range / 2,
        "eyebrow_roi_movement": normalized_average / 2,
        "eye_roi_movement": normalized_average / 3,
        "mouth_roi_movement": normalized_range / 3,
        "frame_count": float(byte_count % 30 or 1),
    }


def align_features_for_facial_model(feature_values: dict[str, float]) -> dict[str, float]:
    bundle = load_model_bundle(FACIAL_MODEL_PATH)
    feature_columns = bundle["feature_columns"]
    aligned: dict[str, float] = {}

    for index, feature_name in enumerate(feature_columns):
        if feature_name in feature_values:
            aligned[feature_name] = feature_values[feature_name]
        else:
            aligned[feature_name] = build_feature_fallback_value(
                feature_name=feature_name,
                index=index,
                feature_values=feature_values,
            )

    return aligned


def build_feature_fallback_value(
    *,
    feature_name: str,
    index: int,
    feature_values: dict[str, float],
) -> float:
    lower_name = feature_name.lower()
    if "max" in lower_name:
        return feature_values["max_landmark_displacement"]
    if "std" in lower_name:
        return feature_values["displacement_std"]
    if "mouth" in lower_name:
        return feature_values["mouth_roi_movement"]
    if "eye" in lower_name:
        return feature_values["eye_roi_movement"]
    if "brow" in lower_name:
        return feature_values["eyebrow_roi_movement"]
    if "frame" in lower_name:
        return feature_values["frame_count"]
    return feature_values["average_landmark_displacement"] * (1 + (index % 3) * 0.1)


def get_predicted_class_index(prediction: dict[str, Any]) -> int | None:
    predicted_class_index = prediction.get("predicted_class_index")
    if predicted_class_index is None:
        return None
    try:
        return int(predicted_class_index)
    except (TypeError, ValueError):
        return None


def map_live_facial_pattern_category(
    *,
    prediction: dict[str, Any],
    feature_values: dict[str, float],
    feature_debug: dict[str, Any],
    raw_confidence: float,
) -> str:
    upper_motion = float(
        feature_debug.get(
            "upper_motion",
            max(
                float(feature_values.get("eyebrow_roi_movement", 0.0)),
                float(feature_values.get("eye_roi_movement", 0.0)),
                float(feature_values.get("flow_eyebrow_mean_magnitude", 0.0)),
                float(feature_values.get("flow_eye_mean_magnitude", 0.0)),
            ),
        )
    )
    lower_motion = float(
        feature_debug.get(
            "lower_motion",
            max(
                float(feature_values.get("mouth_roi_movement", 0.0)),
                float(feature_values.get("flow_mouth_mean_magnitude", 0.0)),
            ),
        )
    )
    lower_motion_normalized = float(
        feature_debug.get(
            "lower_motion_normalized",
            feature_values.get("lower_motion_normalized", 0.0),
        )
    )
    mean_motion = float(feature_debug.get("mean_motion_intensity", 0.0))
    max_motion = float(feature_debug.get("max_motion_intensity", 0.0))
    std_motion = float(feature_debug.get("std_motion_intensity", 0.0))
    global_motion = float(feature_debug.get("global_motion", mean_motion))
    upper_is_meaningful = upper_motion >= LIVE_UPPER_FACE_PATTERN_THRESHOLD
    lower_is_meaningful = lower_motion >= LIVE_LOWER_FACE_PATTERN_THRESHOLD
    both_regions_meaningful = upper_is_meaningful and lower_is_meaningful
    both_regions_high = (
        upper_motion >= LIVE_HIGH_INTENSITY_REGION_THRESHOLD
        and lower_motion >= LIVE_HIGH_INTENSITY_REGION_THRESHOLD
    )
    spike_ratio = max_motion / max(global_motion, mean_motion, 0.001)
    lower_has_clear_share = lower_motion_normalized >= 0.52
    speech_related_mouth_motion = bool(
        feature_debug.get("speech_related_mouth_motion", False)
    )
    base_category = constrain_facial_label(
        map_facial_label(
            str(
                prediction.get("facial_response_category")
                or prediction.get("display_label")
                or ""
            ).strip()
        )
    )

    if high_intensity_is_allowed(
        raw_confidence=raw_confidence,
        feature_debug=feature_debug,
        upper_motion=upper_motion,
        lower_motion=lower_motion,
        global_motion=global_motion,
        speech_related_mouth_motion=speech_related_mouth_motion,
    ):
        return "high-intensity facial response pattern"
    if upper_motion > lower_motion * 1.1 and upper_is_meaningful:
        return "upper-face movement pattern"
    if lower_motion > upper_motion * 1.1 and (
        lower_is_meaningful or lower_has_clear_share
    ) and not speech_related_mouth_motion:
        return "lower-face movement pattern"
    if base_category not in {
        "facial response pattern detected",
        "high-intensity facial response pattern",
    }:
        return base_category
    if both_regions_meaningful:
        return "localized facial response pattern"
    if max(upper_motion, lower_motion) >= LIVE_FACIAL_MIN_REGION_MOTION:
        return "sustained facial movement pattern"

    return base_category


def map_live_facial_internal_label_to_neutral(internal_label: Any) -> str:
    return constrain_facial_label(map_facial_label(str(internal_label or "")))


def region_specificity_is_low(*, upper_motion: float, lower_motion: float) -> bool:
    total = max(upper_motion + lower_motion, 0.001)
    return abs(upper_motion - lower_motion) / total < 0.35


def facial_motion_has_noise_risk(feature_debug: dict[str, Any]) -> bool:
    lighting_score = float(feature_debug.get("lighting_score", 1.0))
    upper_motion = float(feature_debug.get("upper_motion", 0.0))
    lower_motion = float(feature_debug.get("lower_motion", 0.0))
    global_motion = float(feature_debug.get("global_motion", 0.0))
    max_motion = float(feature_debug.get("max_motion_intensity", 0.0))
    strongest_region = max(upper_motion, lower_motion, 0.001)
    return (
        lighting_score < LIVE_LOW_LIGHTING_SCORE_THRESHOLD
        or max_motion >= 0.85
        or global_motion > strongest_region * 1.4
    )


def high_intensity_is_allowed(
    *,
    raw_confidence: float,
    feature_debug: dict[str, Any],
    upper_motion: float,
    lower_motion: float,
    global_motion: float,
    speech_related_mouth_motion: bool,
) -> bool:
    return (
        raw_confidence >= LIVE_HIGH_INTENSITY_CONFIDENCE_THRESHOLD
        and upper_motion >= LIVE_HIGH_INTENSITY_REGION_THRESHOLD
        and lower_motion >= LIVE_HIGH_INTENSITY_REGION_THRESHOLD
        and global_motion >= LIVE_HIGH_INTENSITY_GLOBAL_THRESHOLD
        and not speech_related_mouth_motion
        and not facial_motion_has_noise_risk(feature_debug)
    )


def audio_rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))


def extract_vad_speech_segment(audio_path: Path) -> dict[str, Any]:
    try:
        audio, sample_rate = librosa.load(
            audio_path,
            sr=LIVE_AUDIO_INPUT_SAMPLE_RATE,
            mono=True,
        )
    except Exception as error:
        return {
            "ok": False,
            "reason": "audio_decode_unavailable",
            "vad_state": "decode_error",
            "noise_floor": 0.0,
            "start_threshold": LIVE_AUDIO_MIN_ABS_START_RMS,
            "end_threshold": 0.0,
            "segment_duration": 0.0,
            "error_type": type(error).__name__,
        }

    audio = np.asarray(audio, dtype=np.float32)
    block_size = max(1, int(round(sample_rate * LIVE_AUDIO_BLOCK_SECONDS)))
    blocks = [
        audio[start : start + block_size]
        for start in range(0, audio.size, block_size)
        if audio[start : start + block_size].size
    ]
    if not blocks:
        return {
            "ok": False,
            "reason": "vad_no_audio",
            "vad_state": "no_audio",
            "noise_floor": 0.0,
            "start_threshold": LIVE_AUDIO_MIN_ABS_START_RMS,
            "end_threshold": 0.0,
            "segment_duration": 0.0,
        }

    block_rms = [audio_rms(block) for block in blocks]
    calibration_count = min(max(3, int(1.0 / LIVE_AUDIO_BLOCK_SECONDS)), len(block_rms))
    quietest_blocks = sorted(block_rms)[:calibration_count]
    noise_floor = float(np.median(quietest_blocks))
    start_threshold = max(
        noise_floor * LIVE_AUDIO_START_MULTIPLIER,
        LIVE_AUDIO_MIN_ABS_START_RMS,
    )
    end_threshold = max(
        noise_floor * LIVE_AUDIO_END_MULTIPLIER,
        noise_floor + 0.002,
    )
    pre_roll_blocks = int(LIVE_AUDIO_PRE_ROLL_SECONDS / LIVE_AUDIO_BLOCK_SECONDS)
    end_silence_blocks = int(LIVE_AUDIO_END_SILENCE_SECONDS / LIVE_AUDIO_BLOCK_SECONDS)
    max_segment_blocks = int(LIVE_AUDIO_MAX_SEGMENT_SECONDS / LIVE_AUDIO_BLOCK_SECONDS)

    rms_history: deque[float] = deque(maxlen=10)
    start_index: int | None = None
    end_index: int | None = None
    silence_count = 0
    for index, current_rms in enumerate(block_rms):
        rms_history.append(current_rms)
        smoothed_rms = float(np.mean(rms_history))
        if start_index is None:
            if smoothed_rms >= start_threshold:
                start_index = max(0, index - pre_roll_blocks)
            continue

        if smoothed_rms < end_threshold:
            silence_count += 1
        else:
            silence_count = 0

        if silence_count >= end_silence_blocks:
            end_index = index + 1
            break
        if index - start_index >= max_segment_blocks:
            end_index = index + 1
            break

    if start_index is None:
        return {
            "ok": False,
            "reason": "vad_no_voice",
            "vad_state": "waiting_for_voice",
            "noise_floor": round(noise_floor, 5),
            "start_threshold": round(start_threshold, 5),
            "end_threshold": round(end_threshold, 5),
            "segment_duration": 0.0,
        }
    if end_index is None:
        end_index = len(blocks)

    segment = np.concatenate(blocks[start_index:end_index]).astype(np.float32)
    segment_duration = float(segment.size / sample_rate) if sample_rate else 0.0
    if segment_duration < LIVE_AUDIO_MIN_SPEECH_SECONDS:
        return {
            "ok": False,
            "reason": "vad_segment_too_short",
            "vad_state": "segment_too_short",
            "noise_floor": round(noise_floor, 5),
            "start_threshold": round(start_threshold, 5),
            "end_threshold": round(end_threshold, 5),
            "segment_duration": round(segment_duration, 3),
        }

    return {
        "ok": True,
        "reason": None,
        "vad_state": "speech_segment_ready",
        "audio": segment,
        "sample_rate": sample_rate,
        "noise_floor": round(noise_floor, 5),
        "start_threshold": round(start_threshold, 5),
        "end_threshold": round(end_threshold, 5),
        "segment_duration": round(segment_duration, 3),
        "pre_roll_seconds": LIVE_AUDIO_PRE_ROLL_SECONDS,
    }

def extract_live_audio_features_from_array(
    *,
    audio: np.ndarray,
    sample_rate: int,
) -> dict[str, float]:
    if audio.size == 0:
        return {
            "rms_energy": 0.0,
            "spectral_centroid": 0.0,
            "zero_crossing_rate": 0.0,
            "silence_ratio": 1.0,
        }

    rms_frames = librosa.feature.rms(y=audio)[0]
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate)[0]
    zero_crossing_rate = librosa.feature.zero_crossing_rate(audio)[0]
    rms_energy = float(np.mean(rms_frames))
    silence_threshold = max(float(np.percentile(rms_frames, 30)), 0.005)
    silence_ratio = float(np.mean(rms_frames <= silence_threshold))
    return {
        "rms_energy": round(rms_energy, 5),
        "spectral_centroid": round(float(np.mean(spectral_centroid)), 3),
        "zero_crossing_rate": round(float(np.mean(zero_crossing_rate)), 5),
        "silence_ratio": round(silence_ratio, 3),
    }


def build_audio_baseline(audio_buffer: deque[AudioFeatureEntry]) -> dict[str, float | None]:
    if not audio_buffer:
        return {
            "rms_energy": None,
            "spectral_centroid": None,
            "zero_crossing_rate": None,
        }
    return {
        "rms_energy": float(np.mean([entry.rms_energy for entry in audio_buffer])),
        "spectral_centroid": float(
            np.mean([entry.spectral_centroid for entry in audio_buffer])
        ),
        "zero_crossing_rate": float(
            np.mean([entry.zero_crossing_rate for entry in audio_buffer])
        ),
    }


def calculate_relative_change_score(
    *,
    current: float,
    baseline: float | None,
    scale: float,
) -> float:
    if baseline is None or baseline <= 0:
        return 0.0
    relative_change = abs(float(current) - float(baseline)) / max(abs(float(baseline)), 0.001)
    return clamp_score(relative_change / scale)


def normalize_live_category(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def map_live_audio_pattern_category(
    *,
    prediction: dict[str, Any],
    audio_response_debug: dict[str, Any] | None = None,
) -> str:
    if audio_response_debug and audio_response_debug.get("normal_voice_activity"):
        return "normal voice activity"

    category = normalize_live_category(
        prediction.get("vocal_response_category") or prediction.get("display_label")
    )

    category_map = {
        "elevated_vocal_response": "elevated vocal response pattern",
        "low_energy_vocal_response": "reduced vocal energy pattern",
        "low-energy_vocal_response": "reduced vocal energy pattern",
        "vocal_tension_indicator": "vocal tension indicator",
        "voice_activity_change": "voice activity change",
        "irregular_vocal_response_pattern": "voice activity change",
        "neutral_vocal_pattern": "voice activity change",
        "vocal_response_detected": "voice activity change",
        "speech_hesitation_pattern": "speech pause pattern",
    }
    if category in category_map:
        return category_map[category]

    mapped_label = map_audio_label(category)
    return constrain_audio_label(mapped_label)


def constrain_facial_label(label: str) -> str:
    allowed_labels = {
        "facial response pattern detected",
        "brief facial response pattern",
        "upper-face movement pattern",
        "lower-face movement pattern",
        "localized facial response pattern",
        "sustained facial movement pattern",
        "brief facial movement pattern",
        "high-intensity facial response pattern",
        "sudden facial response pattern",
        "facial tension indicator",
        "intensified facial response pattern",
        "reduced facial activity pattern",
        "sustained facial response pattern",
        "mixed facial response pattern",
        "lip-corner movement pattern",
        "brow and eyelid movement pattern",
        "brow-lowering movement pattern",
        "mixed brow and lower-face movement pattern",
        "lip-tightening movement pattern",
        "mixed facial movement pattern",
    }
    if label in allowed_labels:
        return label
    return "facial response pattern detected"


def constrain_audio_label(label: str) -> str:
    allowed_labels = {
        "normal voice activity",
        "vocal response pattern detected",
        "elevated vocal response pattern",
        "reduced vocal energy pattern",
        "vocal tension indicator",
        "voice activity change",
        "speech pause pattern",
    }
    if label in allowed_labels:
        return label
    return "vocal response pattern detected"


def get_raw_confidence(marker: LiveMarker) -> float:
    if marker.raw_confidence is not None:
        return round(marker.raw_confidence, 3)
    return round(marker.confidence, 3)


def build_live_event_id(
    *,
    session_id: str,
    marker: LiveMarker,
    timestamp: float,
) -> str:
    rounded_timestamp = round(timestamp, 1)
    return (
        f"LIVE-{session_id}-{marker.type}-"
        f"{str(rounded_timestamp).replace('.', '_')}"
    )


def get_marker_skip_reason(
    *,
    db: Session,
    session_id: str,
    window_data: LiveAnalyzeWindowRequest,
    marker: LiveMarker,
) -> str | None:
    confidence_skip_reason = get_confidence_skip_reason(marker)
    if confidence_skip_reason is not None:
        return confidence_skip_reason

    event_timestamp = float(window_data.timestamp)
    event_id = build_live_event_id(
        session_id=session_id,
        marker=marker,
        timestamp=event_timestamp,
    )
    existing_event = (
        db.query(FusionEvent)
        .filter(FusionEvent.event_id == event_id)
        .first()
    )
    if existing_event is not None:
        return "duplicate_event_id"

    if marker_is_in_cooldown(
        db=db,
        session_id=session_id,
        marker=marker,
        timestamp=event_timestamp,
    ):
        return "cooldown_active"

    return None


def get_confidence_skip_reason(marker: LiveMarker) -> str | None:
    if marker.type == "facial":
        if get_raw_confidence(marker) < LIVE_FACIAL_CONFIDENCE_THRESHOLD:
            return "low_confidence"
        return None

    if marker.type == "audio":
        if get_raw_confidence(marker) < LIVE_AUDIO_CONFIDENCE_THRESHOLD:
            return "low_confidence"
        return None

    source_confidences = get_fused_source_confidences(marker)
    if source_confidences is not None:
        facial_confidence, audio_confidence = source_confidences
        if facial_confidence < LIVE_FACIAL_CONFIDENCE_THRESHOLD:
            return "low_confidence"
        if audio_confidence < LIVE_AUDIO_CONFIDENCE_THRESHOLD:
            return "low_confidence"
        return None

    if get_raw_confidence(marker) < LIVE_AUDIO_CONFIDENCE_THRESHOLD:
        return "low_confidence"
    return None


def get_fused_source_confidences(marker: LiveMarker) -> tuple[float, float] | None:
    if marker.type != "fused" or marker.raw_model_output is None:
        return None

    raw_output = marker.raw_model_output
    facial_confidence = raw_output.get("facial_confidence")
    audio_confidence = raw_output.get("audio_confidence")
    if facial_confidence is None or audio_confidence is None:
        return None

    return round(float(facial_confidence), 3), round(float(audio_confidence), 3)


def marker_is_in_cooldown(
    *,
    db: Session,
    session_id: str,
    marker: LiveMarker,
    timestamp: float,
) -> bool:
    rounded_timestamp = round(timestamp, 1)
    cooldown_start = rounded_timestamp - LIVE_MARKER_COOLDOWN_SECONDS
    cooldown_end = rounded_timestamp + LIVE_MARKER_COOLDOWN_SECONDS

    recent_marker = (
        db.query(FusionEvent)
        .filter(FusionEvent.session_id == session_id)
        .filter(FusionEvent.source == LIVE_EVENT_SOURCE)
        .filter(FusionEvent.event_type == build_event_type(marker.type))
        .filter(FusionEvent.timestamp >= cooldown_start)
        .filter(FusionEvent.timestamp <= cooldown_end)
        .first()
    )
    return recent_marker is not None


def store_live_marker(
    *,
    db: Session,
    session_id: str,
    window_data: LiveAnalyzeWindowRequest,
    marker: LiveMarker,
) -> tuple[FusionEvent | None, str | None]:
    event_timestamp = float(window_data.timestamp)
    rounded_timestamp = round(event_timestamp, 1)
    event_id = build_live_event_id(
        session_id=session_id,
        marker=marker,
        timestamp=event_timestamp,
    )

    candidate = (marker.raw_model_output or {}).get("candidate") or {}
    marker_duration = candidate.get("duration_s", window_data.duration)

    event_data = EventCreate(
        event_id=event_id,
        session_id=session_id,
        timestamp=rounded_timestamp,
        duration=round(float(marker_duration), 1),
        event_type=build_event_type(marker.type),
        user_facing_label=marker.label,
        confidence=marker.confidence,
        priority="medium" if marker.type == "fused" else "low",
        source=LIVE_EVENT_SOURCE,
        review_start_time=max(0.0, rounded_timestamp - 2.0),
        review_end_time=round(rounded_timestamp + float(marker_duration) + 2.0, 1),
        related_child_events=[],
        reason=f"Live window marker stored for review: {marker.label}",
        notes="Live analysis marker stored for review support.",
        class_scores=marker.class_scores,
    )

    event_model = FusionEvent(**event_data.model_dump())
    db.add(event_model)
    try:
        db.commit()
        db.refresh(event_model)
    except IntegrityError:
        db.rollback()
        existing_event = (
            db.query(FusionEvent)
            .filter(FusionEvent.event_id == event_id)
            .first()
        )
        if existing_event is not None:
            return None, "duplicate_event_id"
        return None, "storage_integrity_error"
    return event_model, None


def build_event_type(marker_type: str) -> str:
    if marker_type == "fused":
        return "live_fused_response_marker"
    if marker_type == "audio":
        return "live_vocal_response_marker"
    return "live_facial_response_marker"
