"""Extract apex-focused CASME2 motion features with emotion and objective labels.

This script creates one explainable motion-feature row per CASME2 sequence.
It keeps both label sources:
- emotion_label from CASME2-coding-20140508.xlsx
- objective_label from CASME2-ObjectiveClasses.xlsx
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LOCAL_CACHE_DIR = PROJECT_ROOT / ".cache" / "matplotlib"
LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(LOCAL_CACHE_DIR))

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from ml.facial.extract_casme2_features import (
    DEFAULT_ANNOTATION_FILENAME,
    DEFAULT_DATASET_ROOT,
    DEFAULT_SHEET_NAME,
    EYE_INDICES,
    EYEBROW_INDICES,
    LEFT_EYE,
    LEFT_EYE_INDICES,
    LEFT_EYEBROW_INDICES,
    LEFT_MOUTH_CORNER_INDICES,
    LOWER_LIP_INDICES,
    MOUTH_INDICES,
    RIGHT_EYE_INDICES,
    RIGHT_EYE,
    RIGHT_EYEBROW_INDICES,
    RIGHT_MOUTH_CORNER_INDICES,
    UPPER_LIP_INDICES,
    SequenceInfo,
    build_annotation_key,
    compute_landmark_delta,
    configure_logging,
    discover_sequences,
    extract_landmarks,
    load_annotation_lookup,
    load_frame_bgr,
    normalize_subject,
)


DEFAULT_OBJECTIVE_FILENAME = "CASME2-ObjectiveClasses.xlsx"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "ml" / "facial" / "features" / "casme2_objective_motion_features.csv"
DEFAULT_LOG_PATH = PROJECT_ROOT / "ml" / "facial" / "logs" / "objective_motion_skipped_sequences.log"
FLOW_WIDTH = 160
FLOW_BINS = 8


@dataclass
class FrameData:
    """One frame with landmarks and a small grayscale image for optical flow."""

    frame_number: int
    landmarks: np.ndarray
    gray: np.ndarray


def load_objective_lookup(objective_file: Path) -> dict[str, str]:
    """Read objective class labels and map Subject+Filename to objective_N."""
    if not objective_file.exists():
        raise FileNotFoundError(f"Objective class file not found: {objective_file}")

    rows = pd.read_excel(objective_file, sheet_name="Sheet1")
    rows.columns = [str(column).strip() for column in rows.columns]
    required = {"Subject", "Filename", "Objective Class"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"Objective class file missing columns: {sorted(missing)}")

    lookup: dict[str, str] = {}
    for row in rows.to_dict(orient="records"):
        subject = normalize_subject(row.get("Subject"))
        filename = str(row.get("Filename", "")).strip()
        objective_value = row.get("Objective Class")
        if subject == "unknown" or not filename or pd.isna(objective_value):
            continue
        objective_label = f"objective_{int(objective_value)}"
        lookup[build_annotation_key(subject, filename)] = objective_label

    logging.info("Loaded %s objective class rows from %s", len(lookup), objective_file)
    return lookup


def resize_for_flow(gray: np.ndarray) -> np.ndarray:
    """Resize grayscale frames so dense optical flow stays fast enough."""
    height, width = gray.shape[:2]
    if width <= FLOW_WIDTH:
        return gray
    scale = FLOW_WIDTH / float(width)
    return cv2.resize(gray, (FLOW_WIDTH, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)


def load_sequence_frames(face_mesh, sequence: SequenceInfo) -> list[FrameData]:
    """Load usable frames, landmarks, and grayscale images for one sequence."""
    frames: list[FrameData] = []
    for frame_path, frame_number in zip(sequence.frame_paths, sequence.frame_numbers):
        image = load_frame_bgr(frame_path)
        if image is None:
            continue
        landmarks = extract_landmarks(face_mesh, image)
        if landmarks is None:
            continue
        gray = resize_for_flow(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        frames.append(FrameData(frame_number=frame_number, landmarks=landmarks, gray=gray))
    return frames


def safe_region_mean(values: np.ndarray, indices: list[int]) -> float:
    """Average selected landmark values safely."""
    valid = [index for index in indices if index < values.shape[0]]
    if not valid:
        return 0.0
    return float(np.mean(values[valid]))


def displacement_stats(start: np.ndarray, end: np.ndarray, prefix: str) -> dict[str, float]:
    """Compute average/max/ROI displacement between two landmark frames."""
    movement = np.linalg.norm(end - start, axis=1)
    return {
        f"{prefix}_avg_displacement": float(np.mean(movement)),
        f"{prefix}_max_displacement": float(np.max(movement)),
        f"{prefix}_eyebrow_movement": safe_region_mean(movement, EYEBROW_INDICES),
        f"{prefix}_left_eyebrow_movement": safe_region_mean(movement, LEFT_EYEBROW_INDICES),
        f"{prefix}_right_eyebrow_movement": safe_region_mean(movement, RIGHT_EYEBROW_INDICES),
        f"{prefix}_eye_movement": safe_region_mean(movement, EYE_INDICES),
        f"{prefix}_left_eye_movement": safe_region_mean(movement, LEFT_EYE_INDICES),
        f"{prefix}_right_eye_movement": safe_region_mean(movement, RIGHT_EYE_INDICES),
        f"{prefix}_mouth_movement": safe_region_mean(movement, MOUTH_INDICES),
        f"{prefix}_upper_lip_movement": safe_region_mean(movement, UPPER_LIP_INDICES),
        f"{prefix}_lower_lip_movement": safe_region_mean(movement, LOWER_LIP_INDICES),
        f"{prefix}_left_mouth_corner_movement": safe_region_mean(movement, LEFT_MOUTH_CORNER_INDICES),
        f"{prefix}_right_mouth_corner_movement": safe_region_mean(movement, RIGHT_MOUTH_CORNER_INDICES),
    }


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Translate to nose-tip origin and scale by inter-ocular distance.

    This makes features less sensitive to face size and crop position. A small
    epsilon avoids division by zero on unusual detections.
    """
    nose_tip_index = 1
    origin = landmarks[nose_tip_index]
    left_eye_center = np.mean(landmarks[sorted(LEFT_EYE), :3], axis=0)
    right_eye_center = np.mean(landmarks[sorted(RIGHT_EYE), :3], axis=0)
    inter_ocular_distance = np.linalg.norm(left_eye_center - right_eye_center)
    scale = max(float(inter_ocular_distance), 1e-6)
    return (landmarks - origin) / scale


def normalized_displacement_stats(start: np.ndarray, end: np.ndarray, prefix: str) -> dict[str, float]:
    """Compute displacement features after landmark normalization."""
    return {
        f"normalized_{key}": value
        for key, value in displacement_stats(
            normalize_landmarks(start),
            normalize_landmarks(end),
            prefix,
        ).items()
    }


def closest_frame_index(frames: list[FrameData], target: int | None) -> int | None:
    """Find the frame closest to onset, apex, or offset."""
    if target is None or not frames:
        return None
    return min(range(len(frames)), key=lambda index: abs(frames[index].frame_number - target))


def bbox_from_landmarks(landmarks: np.ndarray, indices: list[int], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Make a simple bounding box around landmark ROI points."""
    valid = [index for index in indices if index < landmarks.shape[0]]
    if not valid:
        return (0, 0, shape[1], shape[0])

    # Landmarks are from original frame scale, so normalize them to flow image size.
    points = landmarks[valid, :2]
    max_x = max(float(np.max(points[:, 0])), 1.0)
    max_y = max(float(np.max(points[:, 1])), 1.0)
    scale_x = shape[1] / max_x
    scale_y = shape[0] / max_y
    xs = np.clip(points[:, 0] * scale_x, 0, shape[1] - 1).astype(int)
    ys = np.clip(points[:, 1] * scale_y, 0, shape[0] - 1).astype(int)
    pad = 3
    return (
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(shape[1], int(xs.max()) + pad + 1),
        min(shape[0], int(ys.max()) + pad + 1),
    )


def roi_flow_mean(magnitude: np.ndarray, landmarks: np.ndarray, indices: list[int]) -> float:
    """Average optical-flow magnitude inside a landmark ROI box."""
    x1, y1, x2, y2 = bbox_from_landmarks(landmarks, indices, magnitude.shape)
    region = magnitude[y1:y2, x1:x2]
    if region.size == 0:
        return 0.0
    return float(np.mean(region))


def optical_flow_features(frames: list[FrameData]) -> dict[str, float]:
    """Compute magnitude, direction histogram, and ROI optical-flow features."""
    if len(frames) < 2:
        return empty_flow_features()

    magnitudes: list[np.ndarray] = []
    angles: list[np.ndarray] = []
    eyebrow_roi: list[float] = []
    eye_roi: list[float] = []
    mouth_roi: list[float] = []

    for previous, current in zip(frames, frames[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            previous.gray,
            current.gray,
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=15,
            iterations=2,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        magnitudes.append(magnitude)
        angles.append(angle)
        eyebrow_roi.append(roi_flow_mean(magnitude, previous.landmarks, EYEBROW_INDICES))
        eye_roi.append(roi_flow_mean(magnitude, previous.landmarks, EYE_INDICES))
        mouth_roi.append(roi_flow_mean(magnitude, previous.landmarks, MOUTH_INDICES))

    all_magnitudes = np.concatenate([magnitude.reshape(-1) for magnitude in magnitudes])
    all_angles = np.concatenate([angle.reshape(-1) for angle in angles])
    histogram, _ = np.histogram(all_angles, bins=FLOW_BINS, range=(0, 2 * np.pi), density=True)

    features = {
        "flow_mean_magnitude": float(np.mean(all_magnitudes)),
        "flow_max_magnitude": float(np.max(all_magnitudes)),
        "flow_std_magnitude": float(np.std(all_magnitudes)),
        "flow_eyebrow_mean_magnitude": float(np.mean(eyebrow_roi)),
        "flow_eye_mean_magnitude": float(np.mean(eye_roi)),
        "flow_mouth_mean_magnitude": float(np.mean(mouth_roi)),
    }
    for index, value in enumerate(histogram):
        features[f"flow_direction_bin_{index}"] = float(value)
    return features


def empty_flow_features() -> dict[str, float]:
    """Return zeros for all optical flow fields."""
    features = {
        "flow_mean_magnitude": 0.0,
        "flow_max_magnitude": 0.0,
        "flow_std_magnitude": 0.0,
        "flow_eyebrow_mean_magnitude": 0.0,
        "flow_eye_mean_magnitude": 0.0,
        "flow_mouth_mean_magnitude": 0.0,
    }
    for index in range(FLOW_BINS):
        features[f"flow_direction_bin_{index}"] = 0.0
    return features


def apex_centered_features(frames: list[FrameData], apex_index: int | None, radius: int = 3) -> dict[str, float]:
    """Compute movement around a small window centered on the apex frame."""
    if apex_index is None or len(frames) < 2:
        return {
            "apex_centered_avg_displacement": 0.0,
            "apex_centered_max_displacement": 0.0,
        }

    start = max(0, apex_index - radius)
    end = min(len(frames), apex_index + radius + 1)
    window = frames[start:end]
    if len(window) < 2:
        return {
            "apex_centered_avg_displacement": 0.0,
            "apex_centered_max_displacement": 0.0,
        }

    landmark_stack = np.stack([frame.landmarks for frame in window])
    displacement = np.linalg.norm(np.diff(landmark_stack, axis=0), axis=2)
    return {
        "apex_centered_avg_displacement": float(np.mean(displacement)),
        "apex_centered_max_displacement": float(np.max(displacement)),
    }


def normalized_apex_centered_features(
    frames: list[FrameData],
    apex_index: int | None,
    radius: int = 3,
) -> dict[str, float]:
    """Apex-centered motion after normalizing landmarks frame by frame."""
    if apex_index is None or len(frames) < 2:
        return {
            "normalized_apex_centered_avg_displacement": 0.0,
            "normalized_apex_centered_max_displacement": 0.0,
        }

    start = max(0, apex_index - radius)
    end = min(len(frames), apex_index + radius + 1)
    window = frames[start:end]
    if len(window) < 2:
        return {
            "normalized_apex_centered_avg_displacement": 0.0,
            "normalized_apex_centered_max_displacement": 0.0,
        }

    landmark_stack = np.stack([normalize_landmarks(frame.landmarks) for frame in window])
    displacement = np.linalg.norm(np.diff(landmark_stack, axis=0), axis=2)
    return {
        "normalized_apex_centered_avg_displacement": float(np.mean(displacement)),
        "normalized_apex_centered_max_displacement": float(np.max(displacement)),
    }


def safe_ratio(numerator: float, denominator: float) -> float:
    """Divide safely and return 0 when the denominator is unavailable."""
    if abs(denominator) < 1e-9:
        return 0.0
    return float(numerator / denominator)


def build_feature_row(
    sequence: SequenceInfo,
    objective_lookup: dict[str, str],
    frames: list[FrameData],
) -> dict[str, str | float | int | None] | None:
    """Create one objective/emotion motion feature row for one sequence."""
    if len(frames) < 2:
        logging.warning("Skipping sequence with fewer than 2 detected frames: %s", sequence.sequence_id)
        return None

    onset_index = closest_frame_index(frames, sequence.onset_frame)
    apex_index = closest_frame_index(frames, sequence.apex_frame)
    offset_index = closest_frame_index(frames, sequence.offset_frame)
    if onset_index is None:
        onset_index = 0
    if apex_index is None:
        apex_index = len(frames) // 2
    if offset_index is None:
        offset_index = len(frames) - 1

    onset = frames[onset_index].landmarks
    apex = frames[apex_index].landmarks
    offset = frames[offset_index].landmarks
    objective_label = objective_lookup.get(sequence.sequence_id, "objective_unknown")

    row: dict[str, str | float | int | None] = {
        "subject": sequence.subject,
        "sequence_id": sequence.sequence_id,
        "emotion_label": sequence.label,
        "objective_label": objective_label,
        "onset_frame": sequence.onset_frame,
        "apex_frame": sequence.apex_frame,
        "offset_frame": sequence.offset_frame,
        "action_units": sequence.action_units,
        "frame_count": float(len(frames)),
        "duration_onset_to_offset": float(max(0, frames[-1].frame_number - frames[0].frame_number)),
        "source_path": str(sequence.path),
    }
    row.update(displacement_stats(onset, apex, "onset_to_apex"))
    row.update(displacement_stats(apex, offset, "apex_to_offset"))
    row.update(normalized_displacement_stats(onset, apex, "onset_to_apex"))
    row.update(normalized_displacement_stats(apex, offset, "apex_to_offset"))

    total_displacement = compute_landmark_delta(onset, offset)
    onset_to_apex_displacement = compute_landmark_delta(onset, apex)
    apex_to_offset_displacement = compute_landmark_delta(apex, offset)
    normalized_total_displacement = compute_landmark_delta(
        normalize_landmarks(onset),
        normalize_landmarks(offset),
    )
    normalized_onset_to_apex_displacement = compute_landmark_delta(
        normalize_landmarks(onset),
        normalize_landmarks(apex),
    )
    normalized_apex_to_offset_displacement = compute_landmark_delta(
        normalize_landmarks(apex),
        normalize_landmarks(offset),
    )

    total_duration = float(max(0, frames[offset_index].frame_number - frames[onset_index].frame_number))
    onset_to_apex_duration = float(max(0, frames[apex_index].frame_number - frames[onset_index].frame_number))
    apex_to_offset_duration = float(max(0, frames[offset_index].frame_number - frames[apex_index].frame_number))

    row["total_displacement"] = total_displacement
    row["apex_from_onset_landmark_difference"] = onset_to_apex_displacement
    row["apex_from_offset_landmark_difference"] = compute_landmark_delta(offset, apex)
    row["normalized_total_displacement"] = normalized_total_displacement
    row["normalized_apex_from_onset_landmark_difference"] = normalized_onset_to_apex_displacement
    row["normalized_apex_from_offset_landmark_difference"] = compute_landmark_delta(
        normalize_landmarks(offset),
        normalize_landmarks(apex),
    )
    row["onset_to_apex_displacement_ratio"] = safe_ratio(onset_to_apex_displacement, total_displacement)
    row["apex_to_offset_displacement_ratio"] = safe_ratio(apex_to_offset_displacement, total_displacement)
    row["normalized_onset_to_apex_displacement_ratio"] = safe_ratio(
        normalized_onset_to_apex_displacement,
        normalized_total_displacement,
    )
    row["normalized_apex_to_offset_displacement_ratio"] = safe_ratio(
        normalized_apex_to_offset_displacement,
        normalized_total_displacement,
    )
    row["onset_to_apex_duration"] = onset_to_apex_duration
    row["apex_to_offset_duration"] = apex_to_offset_duration
    row["onset_to_apex_duration_ratio"] = safe_ratio(onset_to_apex_duration, total_duration)
    row["apex_to_offset_duration_ratio"] = safe_ratio(apex_to_offset_duration, total_duration)
    row.update(apex_centered_features(frames, apex_index))
    row.update(normalized_apex_centered_features(frames, apex_index))
    row.update(optical_flow_features(frames))
    return row


def write_csv(rows: list[dict[str, str | float | int | None]], output_path: Path) -> None:
    """Save feature rows to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No feature rows to write.")

    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract objective-label apex/flow motion features from CASME2."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--annotation-file", type=Path, default=None)
    parser.add_argument("--objective-file", type=Path, default=None)
    parser.add_argument("--sheet-name", default=DEFAULT_SHEET_NAME)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--minimum-frames", type=int, default=2)
    parser.add_argument("--max-sequences", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_file)

    dataset_root = args.dataset_root.resolve()
    annotation_file = args.annotation_file.resolve() if args.annotation_file else dataset_root / DEFAULT_ANNOTATION_FILENAME
    objective_file = args.objective_file.resolve() if args.objective_file else dataset_root / DEFAULT_OBJECTIVE_FILENAME

    annotation_lookup = load_annotation_lookup(annotation_file, args.sheet_name)
    objective_lookup = load_objective_lookup(objective_file)
    sequences = discover_sequences(dataset_root, annotation_lookup, args.minimum_frames)
    if args.max_sequences is not None:
        sequences = sequences[: args.max_sequences]

    rows: list[dict[str, str | float | int | None]] = []
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        for index, sequence in enumerate(sequences, start=1):
            logging.info("Processing sequence %s/%s: %s", index, len(sequences), sequence.sequence_id)
            frames = load_sequence_frames(face_mesh, sequence)
            row = build_feature_row(sequence, objective_lookup, frames)
            if row is not None:
                rows.append(row)

    write_csv(rows, args.output)
    logging.info("Saved %s objective motion feature rows to %s", len(rows), args.output)


if __name__ == "__main__":
    main()
