from __future__ import annotations

from collections import deque
import os
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd

try:
    import mediapipe as mp
except ImportError:
    mp = None

from ml.facial.extract_casme2_features import (
    EYE_INDICES,
    EYEBROW_INDICES,
    MOUTH_INDICES,
    SequenceInfo,
    compute_landmark_delta,
    extract_landmarks,
)
from ml.facial.extract_casme2_objective_motion_features import (
    FrameData,
    build_feature_row,
    normalize_landmarks,
    resize_for_flow,
)
from app.desktop_paths import resource_path
from ml.facial.model_bundles import load_bundle
from ml.shared.neutral_label_mapping import map_facial_label
MODEL_PATH = resource_path("ml", "facial", "models", "facial_optimized_rf_model.pkl")
PRE_FRAMES = 20
POST_FRAMES = 20
CANDIDATE_FRAME_COUNT = PRE_FRAMES + 1 + POST_FRAMES
BUFFER_SIZE = 140
COOLDOWN_FRAMES = 30
ABS_MOTION_THRESHOLD = 0.018
BASELINE_MULTIPLIER = 2.5
REGION_DOMINANCE_RATIO = 1.15
CONFIDENCE_THRESHOLD = 0.36

DOT_RADIUS = 1
_MODEL_CACHE: dict[Path, dict[str, Any]] = {}


def summarize_capture_timestamps(
    samples: list[dict[str, Any]] | None,
    *,
    expected_interval_ms: float | None = None,
) -> dict[str, Any]:
    """Recompute capture quality from browser-provided monotonic samples."""

    values = list(samples or [])
    capture = np.asarray(
        [item.get("capture_time_ms") for item in values], dtype=np.float64
    ) if values else np.asarray([], dtype=np.float64)
    source = [item.get("source_time_seconds") for item in values]
    if len(capture) < 2 or not np.all(np.isfinite(capture)) or np.any(np.diff(capture) <= 0):
        return {
            "timestamp_quality": "insufficient_or_non_monotonic",
            "timestamp_sample_count": len(values),
        }
    elapsed_seconds = float((capture[-1] - capture[0]) / 1000.0)
    capture_fps = float((len(capture) - 1) / elapsed_seconds) if elapsed_seconds > 0 else 0.0
    duplicate_count = 0
    valid_source = [float(value) if value is not None else None for value in source]
    for previous, current in zip(valid_source, valid_source[1:]):
        if previous is not None and current is not None and current <= previous + 1e-4:
            duplicate_count += 1
    dropped = 0
    if expected_interval_ms and expected_interval_ms > 0:
        dropped = int(
            sum(max(0, round(gap / expected_interval_ms) - 1) for gap in np.diff(capture))
        )
    return {
        "timestamp_quality": "ok",
        "timestamp_sample_count": len(values),
        "timestamp_span_seconds": round(elapsed_seconds, 4),
        "effective_capture_fps": round(capture_fps, 3),
        "duplicate_source_frame_count": duplicate_count,
        "estimated_dropped_frame_count": dropped,
        "max_capture_gap_ms": round(float(np.max(np.diff(capture))), 3),
    }


def require_mediapipe() -> None:
    if mp is None:
        raise RuntimeError("MediaPipe is not available for live facial tracking")


def create_face_mesh(*, static_image_mode: bool = False) -> Any:
    require_mediapipe()
    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode=static_image_mode,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def load_facial_model(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    version = os.environ.get("FACIAL_MODEL_VERSION", "v1")
    if version != "v1":
        raise RuntimeError(f"Unknown facial model version {version!r}; use FACIAL_MODEL_VERSION=v1")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    cache_key = model_path.resolve()
    if cache_key not in _MODEL_CACHE:
        _MODEL_CACHE[cache_key] = load_bundle(model_path)
    return _MODEL_CACHE[cache_key]


def extract_points(face_landmarks: Any, width: int, height: int) -> np.ndarray:
    points = [
        [landmark.x * width, landmark.y * height, landmark.z * width]
        for landmark in face_landmarks.landmark
    ]
    return np.asarray(points, dtype=np.float32)


def region_delta(prev: np.ndarray, curr: np.ndarray, indices: list[int]) -> float:
    valid = [idx for idx in indices if idx < prev.shape[0] and idx < curr.shape[0]]
    if not valid:
        return 0.0
    return compute_landmark_delta(prev, curr, valid)


def draw_used_landmarks(frame: np.ndarray, landmarks: np.ndarray) -> None:
    for idx in set(EYEBROW_INDICES + EYE_INDICES + MOUTH_INDICES):
        if idx >= landmarks.shape[0]:
            continue
        x, y = int(landmarks[idx][0]), int(landmarks[idx][1])
        if idx in EYEBROW_INDICES:
            color = (0, 255, 255)
        elif idx in EYE_INDICES:
            color = (255, 255, 0)
        elif idx in MOUTH_INDICES:
            color = (0, 255, 0)
        else:
            color = (255, 255, 255)
        cv2.circle(frame, (x, y), DOT_RADIUS, color, -1)


def calculate_lighting_score(gray_frame: np.ndarray) -> float:
    brightness = float(gray_frame.mean()) / 255.0
    contrast = min(float(gray_frame.std()) / 64.0, 1.0)
    return round((brightness * 0.7) + (contrast * 0.3), 3)


def get_dominant_region(upper_motion: float, lower_motion: float) -> str:
    if upper_motion > lower_motion * REGION_DOMINANCE_RATIO:
        return "upper"
    if lower_motion > upper_motion * REGION_DOMINANCE_RATIO:
        return "lower"
    if upper_motion > 0 and lower_motion > 0:
        return "mixed"
    return "none"


def should_trigger_candidate(
    upper_motion: float,
    lower_motion: float,
    global_motion: float,
    motion_history: deque[float],
) -> tuple[bool, str, float, float]:
    current_motion = max(upper_motion, lower_motion)
    baseline = float(np.median(motion_history)) if len(motion_history) >= 8 else 0.0
    adaptive_threshold = max(ABS_MOTION_THRESHOLD, baseline * BASELINE_MULTIPLIER)
    dominant_region = get_dominant_region(upper_motion, lower_motion)

    region_gap = abs(upper_motion - lower_motion)
    if global_motion > 0.04 and region_gap < 0.01:
        return False, "camera_or_head_motion", current_motion, adaptive_threshold

    if dominant_region == "lower" and lower_motion > upper_motion * 1.5:
        recent_lower_like = sum(
            1
            for motion in list(motion_history)[-10:]
            if baseline > 0 and motion > baseline * 1.2
        )
        if recent_lower_like >= 5:
            return (
                False,
                "speech_like_repeated_mouth_motion",
                current_motion,
                adaptive_threshold,
            )

    if current_motion < adaptive_threshold:
        return False, "below_motion_threshold", current_motion, adaptive_threshold

    if global_motion < ABS_MOTION_THRESHOLD * 0.5:
        return False, "low_global_motion", current_motion, adaptive_threshold

    return True, "motion_trigger_passed", current_motion, adaptive_threshold


def estimate_deformation_peak_index(candidate_frames: list[FrameData]) -> int:
    """Estimate the strongest localized deformation relative to a pre-event baseline.

    CASME II training uses an annotated apex. Live video has no such annotation,
    so this is explicitly a deformation-peak proxy, not a verified expression
    apex. Translation and face scale are normalized before scoring.
    """

    if not candidate_frames:
        return 0
    if len(candidate_frames) == 1:
        return 0

    normalized = np.stack(
        [normalize_landmarks(frame.landmarks) for frame in candidate_frames]
    )
    baseline_count = min(3, max(1, len(candidate_frames) // 4))
    baseline = np.median(normalized[:baseline_count], axis=0)
    displacement = np.linalg.norm(normalized - baseline, axis=2)

    upper_indices = [
        index
        for index in EYEBROW_INDICES + EYE_INDICES
        if index < displacement.shape[1]
    ]
    lower_indices = [
        index for index in MOUTH_INDICES if index < displacement.shape[1]
    ]
    upper_scores = (
        np.mean(displacement[:, upper_indices], axis=1)
        if upper_indices
        else np.zeros(len(candidate_frames), dtype=np.float32)
    )
    lower_scores = (
        np.mean(displacement[:, lower_indices], axis=1)
        if lower_indices
        else np.zeros(len(candidate_frames), dtype=np.float32)
    )
    localized_scores = np.maximum(upper_scores, lower_scores)
    return int(np.argmax(localized_scores))


def make_live_sequence(frame_count: int, apex_index: int) -> SequenceInfo:
    apex_index = max(0, min(apex_index, frame_count - 1))
    return SequenceInfo(
        subject="live",
        sequence_id="live_candidate",
        filename="live_candidate",
        label="unknown",
        onset_frame=0,
        apex_frame=apex_index,
        offset_frame=max(0, frame_count - 1),
        action_units="",
        path=Path("live_camera"),
        frame_paths=[],
        frame_numbers=list(range(frame_count)),
    )


def map_facial_internal_label_to_neutral(internal_label: Any) -> str:
    return map_facial_label(str(internal_label or ""))


def _top3_as_dicts(top3: list[tuple[str, float]]) -> list[dict[str, Any]]:
    return [{"label": label, "probability": probability} for label, probability in top3]


def predict_candidate(
    model_bundle: dict[str, Any],
    candidate_frames: list[FrameData],
    apex_index: int,
) -> dict[str, Any]:
    sequence = make_live_sequence(len(candidate_frames), apex_index)
    if any(b.frame_number != a.frame_number + 1
           for a, b in zip(candidate_frames, candidate_frames[1:])):
        return {"ok": False, "error": "insufficient_evidence_missing_face_frames"}
    # Feature extraction looks up annotation indices against frame_number.
    # Candidate frames carry request-global indices; rebase to candidate-local.
    candidate_frames = [
        FrameData(frame_number=index, landmarks=frame.landmarks, gray=frame.gray)
        for index, frame in enumerate(candidate_frames)
    ]
    row = build_feature_row(
        sequence=sequence,
        objective_lookup={"live_candidate": "objective_unknown"},
        frames=candidate_frames,
    )
    if row is None:
        return {"ok": False, "error": "feature_row_unavailable"}

    model = model_bundle["model"]
    label_encoder = model_bundle["label_encoder"]
    feature_columns = model_bundle["feature_columns"]

    feature_values: dict[str, float] = {}
    missing: list[str] = []
    for column in feature_columns:
        if column in row:
            feature_values[column] = float(row[column] or 0.0)
        else:
            feature_values[column] = 0.0
            missing.append(column)

    if missing or not all(np.isfinite(value) for value in feature_values.values()):
        return {"ok": False, "error": "insufficient_evidence_feature_contract",
                "missing_features": missing}

    x_row = pd.DataFrame(
        [[feature_values[column] for column in feature_columns]],
        columns=feature_columns,
    )
    predicted_class = model.predict(x_row)[0]
    probabilities = model.predict_proba(x_row)[0]

    internal_label = str(label_encoder.inverse_transform([predicted_class])[0])
    confidence = float(np.max(probabilities))
    top_indices = np.argsort(probabilities)[::-1][:3]
    top3_tuples = [
        (
            str(label_encoder.inverse_transform([model.classes_[index]])[0]),
            float(probabilities[index]),
        )
        for index in top_indices
    ]

    debug_features = {
        "score_interpretation": "uncalibrated_random_forest_class_score",
        "onset_to_apex_avg_displacement": feature_values.get(
            "onset_to_apex_avg_displacement",
            0.0,
        ),
        "apex_to_offset_avg_displacement": feature_values.get(
            "apex_to_offset_avg_displacement",
            0.0,
        ),
        "onset_to_apex_eyebrow_movement": feature_values.get(
            "onset_to_apex_eyebrow_movement",
            0.0,
        ),
        "onset_to_apex_mouth_movement": feature_values.get(
            "onset_to_apex_mouth_movement",
            0.0,
        ),
        "apex_to_offset_eyebrow_movement": feature_values.get(
            "apex_to_offset_eyebrow_movement",
            0.0,
        ),
        "apex_to_offset_mouth_movement": feature_values.get(
            "apex_to_offset_mouth_movement",
            0.0,
        ),
        "flow_mean": feature_values.get("flow_mean_magnitude", feature_values.get("flow_mean", 0.0)),
        "flow_max": feature_values.get("flow_max_magnitude", feature_values.get("flow_max", 0.0)),
        "flow_std": feature_values.get("flow_std_magnitude", feature_values.get("flow_std", 0.0)),
    }

    return {
        "ok": True,
        "internal_label": internal_label,
        "predicted_class_index": int(predicted_class),
        "neutral_facial_label": map_facial_internal_label_to_neutral(internal_label),
        "display_label": map_facial_internal_label_to_neutral(internal_label),
        "confidence": confidence,
        "top3": _top3_as_dicts(top3_tuples),
        "class_scores": [
            {
                "label": map_facial_internal_label_to_neutral(
                    label_encoder.inverse_transform([model.classes_[index]])[0]
                ),
                "probability": float(probabilities[index]),
            }
            for index in np.argsort(probabilities)[::-1]
        ],
        "top3_tuples": top3_tuples,
        "missing_feature_count": len(missing),
        "apex_index": apex_index,
        "debug_features": debug_features,
        "label_mode": model_bundle.get("label_mode", "objective"),
    }


def frame_to_frame_data(
    frame_bgr: np.ndarray,
    frame_index: int,
    face_mesh: Any,
    *,
    mirror: bool = False,
    draw_landmarks_for_flow: bool = True,
) -> tuple[FrameData | None, dict[str, Any]]:
    frame = cv2.flip(frame_bgr, 1) if mirror else frame_bgr.copy()
    landmarks = extract_landmarks(face_mesh, frame)
    if landmarks is None:
        return None, {
            "face_detected": False,
            "frame_number": frame_index,
            "lighting_score": calculate_lighting_score(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)),
        }

    flow_frame = frame.copy()
    if draw_landmarks_for_flow:
        draw_used_landmarks(flow_frame, landmarks)
    gray = cv2.cvtColor(flow_frame, cv2.COLOR_BGR2GRAY)
    frame_data = FrameData(
        frame_number=frame_index,
        landmarks=landmarks,
        gray=resize_for_flow(gray),
    )
    return frame_data, {
        "face_detected": True,
        "frame_number": frame_index,
        "lighting_score": calculate_lighting_score(gray),
        "landmark_count": int(landmarks.shape[0]),
    }


def analyze_frame_sequence(
    frames_bgr: list[np.ndarray],
    *,
    model_bundle: dict[str, Any] | None = None,
    static_image_mode: bool = True,
    mirror: bool = False,
) -> dict[str, Any]:
    if not frames_bgr:
        return {
            "ok": False,
            "triggered": False,
            "reason": "no_frame_payload",
            "vad_state": None,
            "debug": {"buffer_size": 0},
        }

    if model_bundle is None:
        model_bundle = load_facial_model()

    frame_buffer: deque[FrameData] = deque(maxlen=BUFFER_SIZE)
    motion_history: deque[float] = deque(maxlen=40)
    pending_trigger: dict[str, Any] | None = None
    debug = _empty_debug(len(frames_bgr))
    face_detected_count = 0
    lighting_scores: list[float] = []

    with create_face_mesh(static_image_mode=static_image_mode) as face_mesh:
        for frame_index, frame in enumerate(frames_bgr):
            frame_data, frame_debug = frame_to_frame_data(
                frame,
                frame_index,
                face_mesh,
                mirror=mirror,
                # Training optical flow uses untouched grayscale frames. The
                # landmark overlay is display-only and must not enter features.
                draw_landmarks_for_flow=False,
            )
            lighting_scores.append(float(frame_debug.get("lighting_score", 0.0)))
            if frame_data is None:
                debug.update(
                    {
                        "trigger_reason": "no_face_detected",
                        "lighting_score": round(float(np.mean(lighting_scores)), 3),
                    }
                )
                continue

            face_detected_count += 1
            frame_buffer.append(frame_data)

            if len(frame_buffer) >= 2:
                prev = frame_buffer[-2].landmarks
                curr = frame_buffer[-1].landmarks
                upper_motion = region_delta(prev, curr, EYEBROW_INDICES + EYE_INDICES)
                lower_motion = region_delta(prev, curr, MOUTH_INDICES)
                global_motion = compute_landmark_delta(prev, curr)
                dominant_region = get_dominant_region(upper_motion, lower_motion)
                trigger, reason, current_motion, adaptive_threshold = should_trigger_candidate(
                    upper_motion=upper_motion,
                    lower_motion=lower_motion,
                    global_motion=global_motion,
                    motion_history=motion_history,
                )
                motion_history.append(current_motion)
                if current_motion >= float(debug.get("current_motion", 0.0)):
                    debug.update(
                        {
                            "upper_motion": round(upper_motion, 5),
                            "lower_motion": round(lower_motion, 5),
                            "global_motion": round(global_motion, 5),
                            "mouth_motion": round(lower_motion, 5),
                            "eyebrow_eye_motion": round(upper_motion, 5),
                            "dominant_region": dominant_region,
                            "trigger_reason": reason,
                            "current_motion": round(current_motion, 5),
                            "adaptive_threshold": round(adaptive_threshold, 5),
                        }
                    )

                if (
                    pending_trigger is None
                    and trigger
                    and len(frame_buffer) >= PRE_FRAMES + 1
                ):
                    pending_trigger = {
                        "trigger_frame": frame_index,
                        "trigger_valid_frame_count": face_detected_count,
                        "dominant_region": dominant_region,
                        "trigger_reason": reason,
                        "upper_motion": upper_motion,
                        "lower_motion": lower_motion,
                        "global_motion": global_motion,
                        "current_motion": current_motion,
                        "adaptive_threshold": adaptive_threshold,
                    }
                elif pending_trigger is None and trigger:
                    debug["trigger_reason"] = "collecting_candidate_frames"

            if pending_trigger:
                valid_post_frames = (
                    face_detected_count
                    - int(pending_trigger["trigger_valid_frame_count"])
                )
                if valid_post_frames < POST_FRAMES:
                    debug["trigger_reason"] = "collecting_post_trigger_frames"
                    continue
                if len(frame_buffer) < CANDIDATE_FRAME_COUNT:
                    debug["trigger_reason"] = "candidate_window_incomplete"
                    continue
                candidate_frames = list(frame_buffer)[-CANDIDATE_FRAME_COUNT:]
                estimated_peak_index = estimate_deformation_peak_index(
                    candidate_frames
                )
                prediction = predict_candidate(
                    model_bundle=model_bundle,
                    candidate_frames=candidate_frames,
                    apex_index=estimated_peak_index,
                )
                trigger_debug = {
                    **debug,
                    "trigger_reason": pending_trigger["trigger_reason"],
                    "upper_motion": round(float(pending_trigger["upper_motion"]), 5),
                    "lower_motion": round(float(pending_trigger["lower_motion"]), 5),
                    "global_motion": round(float(pending_trigger["global_motion"]), 5),
                    "mouth_motion": round(float(pending_trigger["lower_motion"]), 5),
                    "eyebrow_eye_motion": round(float(pending_trigger["upper_motion"]), 5),
                    "dominant_region": pending_trigger["dominant_region"],
                    "current_motion": round(float(pending_trigger["current_motion"]), 5),
                    "adaptive_threshold": round(float(pending_trigger["adaptive_threshold"]), 5),
                    "trigger_index": PRE_FRAMES,
                    "estimated_peak_index": estimated_peak_index,
                    "apex_index": estimated_peak_index,
                    "peak_estimation_method": "normalized_local_deformation_from_pre_event_baseline",
                    "peak_interpretation": "estimated_deformation_peak_not_annotated_apex",
                    "trigger_frame": int(pending_trigger["trigger_frame"]),
                    "buffer_size": len(frame_buffer),
                    "lighting_score": round(float(np.mean(lighting_scores)), 3)
                    if lighting_scores
                    else 0.0,
                    "face_detected_frames": face_detected_count,
                    "pre_frames": PRE_FRAMES,
                    "post_frames": POST_FRAMES,
                    "model_path": str(MODEL_PATH),
                }
                if not prediction.get("ok"):
                    return {
                        "ok": False,
                        "triggered": True,
                        "reason": prediction.get("error", "prediction_unavailable"),
                        "debug": trigger_debug,
                    }
                return {
                    "ok": True,
                    "triggered": True,
                    "prediction": prediction,
                    "debug": {
                        **trigger_debug,
                        **prediction.get("debug_features", {}),
                        "missing_feature_count": prediction.get("missing_feature_count", 0),
                        "top3": prediction.get("top3", []),
                    },
                }

    debug.update(
        {
            "buffer_size": len(frame_buffer),
            "lighting_score": round(float(np.mean(lighting_scores)), 3)
            if lighting_scores
            else 0.0,
            "face_detected_frames": face_detected_count,
        }
    )
    if face_detected_count == 0:
        debug["trigger_reason"] = "no_face_detected"
    elif pending_trigger is not None:
        debug["trigger_reason"] = "collecting_post_trigger_frames"
        debug["valid_post_frames_collected"] = max(
            0,
            face_detected_count
            - int(pending_trigger["trigger_valid_frame_count"]),
        )

    return {
        "ok": False,
        "triggered": pending_trigger is not None,
        "reason": debug.get("trigger_reason", "below_motion_threshold"),
        "debug": debug,
    }


def _empty_debug(buffer_size: int) -> dict[str, Any]:
    return {
        "feature_type": "casme2_apex_motion",
        "buffer_size": buffer_size,
        "lighting_score": 0.0,
        "upper_motion": 0.0,
        "lower_motion": 0.0,
        "global_motion": 0.0,
        "mouth_motion": 0.0,
        "eyebrow_eye_motion": 0.0,
        "dominant_region": "none",
        "trigger_reason": "below_motion_threshold",
        "current_motion": 0.0,
        "adaptive_threshold": ABS_MOTION_THRESHOLD,
        "pre_frames": PRE_FRAMES,
        "post_frames": POST_FRAMES,
        "candidate_frame_count": CANDIDATE_FRAME_COUNT,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
    }
