"""Extract facial landmark movement features from CASME2 frame sequences.

Phase 1A only prepares a CSV for later Random Forest training. It does not
train a model, open a live camera, change the frontend, or change the event
contract.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
LOCAL_CACHE_DIR = PROJECT_ROOT / ".cache" / "matplotlib"
LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(LOCAL_CACHE_DIR))

import cv2
import mediapipe as mp
import numpy as np


from ml.facial.dataset_paths import dataset_directory
DEFAULT_DATASET_ROOT = dataset_directory()
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "ml" / "facial" / "features" / "casme2_facial_features.csv"
DEFAULT_LOG_PATH = PROJECT_ROOT / "ml" / "facial" / "logs" / "skipped_sequences.log"
DEFAULT_ANNOTATION_FILENAME = "CASME2-coding-20140508.xlsx"
DEFAULT_SHEET_NAME = "Sheet1"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# MediaPipe Face Mesh landmark groups. These approximate regions summarize
# movement around eyebrows, eyes, and mouth.
LEFT_EYEBROW = {46, 52, 53, 55, 65, 66, 70, 105, 107}
RIGHT_EYEBROW = {276, 282, 283, 285, 295, 296, 300, 334, 336}
LEFT_EYE = {33, 133, 159, 145, 153, 154, 155, 157, 158, 160, 161, 163}
RIGHT_EYE = {263, 362, 386, 374, 380, 381, 382, 384, 385, 387, 388, 390}
UPPER_LIP = {0, 13, 37, 39, 40, 78, 80, 81, 82, 267, 269, 270, 308, 310, 311, 312}
LOWER_LIP = {14, 17, 84, 87, 88, 91, 95, 146, 178, 181, 314, 317, 318, 321, 324, 375, 402, 405}
LEFT_MOUTH_CORNER = {57, 61, 76, 91, 146, 185}
RIGHT_MOUTH_CORNER = {287, 291, 306, 321, 375, 409}
NOSE = {1, 2, 4, 5, 6, 45, 98, 195, 197, 275, 327, 440}
MOUTH = {
    0,
    13,
    14,
    17,
    37,
    39,
    40,
    61,
    78,
    80,
    81,
    82,
    84,
    87,
    88,
    91,
    95,
    146,
    178,
    181,
    185,
    191,
    267,
    269,
    270,
    291,
    308,
    310,
    311,
    312,
    314,
    317,
    318,
    321,
    324,
    375,
    402,
    405,
    409,
    415,
}

EYEBROW_INDICES = sorted(LEFT_EYEBROW | RIGHT_EYEBROW)
EYE_INDICES = sorted(LEFT_EYE | RIGHT_EYE)
MOUTH_INDICES = sorted(MOUTH)
LEFT_EYEBROW_INDICES = sorted(LEFT_EYEBROW)
RIGHT_EYEBROW_INDICES = sorted(RIGHT_EYEBROW)
LEFT_EYE_INDICES = sorted(LEFT_EYE)
RIGHT_EYE_INDICES = sorted(RIGHT_EYE)
UPPER_LIP_INDICES = sorted(UPPER_LIP)
LOWER_LIP_INDICES = sorted(LOWER_LIP)
LEFT_MOUTH_CORNER_INDICES = sorted(LEFT_MOUTH_CORNER)
RIGHT_MOUTH_CORNER_INDICES = sorted(RIGHT_MOUTH_CORNER)
NOSE_INDICES = sorted(NOSE)


@dataclass
class AnnotationInfo:
    """One row from the CASME2 Excel annotation file."""

    subject: str
    filename: str
    label: str
    onset_frame: int | None
    apex_frame: int | None
    offset_frame: int | None
    action_units: str


@dataclass
class SequenceInfo:
    """Basic information about one CASME2 frame sequence folder."""

    subject: str
    sequence_id: str
    filename: str
    label: str
    onset_frame: int | None
    apex_frame: int | None
    offset_frame: int | None
    action_units: str
    path: Path
    frame_paths: list[Path]
    frame_numbers: list[int]


def configure_logging(log_path: Path) -> None:
    """Write skipped-sequence messages to both terminal and a log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def normalize_subject(value: Any) -> str:
    """Convert Excel subject values like 1 or '01' into '01'."""
    if value is None:
        return "unknown"

    text = str(value).strip()
    if not text or text.lower() == "nan":
        return "unknown"

    if text.endswith(".0"):
        text = text[:-2]

    digits = re.sub(r"\D", "", text)
    if digits:
        return digits.zfill(2)

    return text


def normalize_filename(value: Any) -> str:
    """Convert the Excel Filename cell into the folder name text."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() == "nan":
        return ""
    return text


def normalize_optional_int(value: Any) -> int | None:
    """Convert Excel frame cells into integers when available."""
    if value is None:
        return None

    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None

    try:
        return int(float(text))
    except ValueError:
        return None


def normalize_text(value: Any) -> str:
    """Convert optional Excel text cells into clean strings."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() == "nan":
        return ""
    return text


def build_annotation_key(subject: str, filename: str) -> str:
    """Build the lookup key used to match Excel rows to folders."""
    return f"{normalize_subject(subject)}_{filename.strip()}"


def load_annotation_lookup(annotation_file: Path, sheet_name: str) -> dict[str, AnnotationInfo]:
    """Read CASME2-coding-20140508.xlsx and build a Subject+Filename lookup."""
    if not annotation_file.exists():
        raise FileNotFoundError(f"Annotation file does not exist: {annotation_file}")

    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "Reading CASME2 Excel annotations requires pandas and openpyxl. "
            "Install project requirements before running extraction."
        ) from exc

    try:
        rows = pd.read_excel(annotation_file, sheet_name=sheet_name)
    except ImportError as exc:
        raise ImportError(
            "Reading .xlsx files requires openpyxl. Run: "
            ".\\venv\\Scripts\\pip.exe install openpyxl"
        ) from exc

    rows.columns = [str(column).strip() for column in rows.columns]
    required_columns = {
        "Subject",
        "Filename",
        "OnsetFrame",
        "ApexFrame",
        "OffsetFrame",
        "Action Units",
        "Estimated Emotion",
    }
    missing_columns = required_columns - set(rows.columns)
    if missing_columns:
        raise ValueError(
            f"Annotation file is missing required columns: {sorted(missing_columns)}"
        )

    lookup: dict[str, AnnotationInfo] = {}
    for row in rows.to_dict(orient="records"):
        subject = normalize_subject(row.get("Subject"))
        filename = normalize_filename(row.get("Filename"))
        if subject == "unknown" or not filename:
            continue

        annotation = AnnotationInfo(
            subject=subject,
            filename=filename,
            label=normalize_text(row.get("Estimated Emotion")) or "unknown",
            onset_frame=normalize_optional_int(row.get("OnsetFrame")),
            apex_frame=normalize_optional_int(row.get("ApexFrame")),
            offset_frame=normalize_optional_int(row.get("OffsetFrame")),
            action_units=normalize_text(row.get("Action Units")),
        )
        lookup[build_annotation_key(subject, filename)] = annotation

    logging.info("Loaded %s annotation rows from %s", len(lookup), annotation_file)
    return lookup


def natural_sort_key(path: Path) -> list[int | str]:
    """Sort frame filenames like img1, img2, img10 in the expected order."""
    parts: list[int | str] = []
    current = ""
    for character in path.stem:
        if character.isdigit():
            current += character
        else:
            if current:
                parts.append(int(current))
                current = ""
            parts.append(character.lower())
    if current:
        parts.append(int(current))
    return parts


def find_image_files(folder: Path) -> list[Path]:
    """Return image files directly inside one folder."""
    return sorted(
        [
            child
            for child in folder.iterdir()
            if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=natural_sort_key,
    )


def extract_subject_from_path(sequence_folder: Path) -> str:
    """Find the nearest parent folder named like sub01 and return '01'."""
    for part in reversed(sequence_folder.parts):
        match = re.fullmatch(r"sub(\d+)", part.lower())
        if match:
            return normalize_subject(match.group(1))
    return "unknown"


def extract_frame_number(frame_path: Path, fallback_position: int) -> int:
    """Get a frame number from the filename, or use 1-based sorted position."""
    numbers = re.findall(r"\d+", frame_path.stem)
    if not numbers:
        return fallback_position
    return int(numbers[-1])


def filter_frames_by_annotation(
    frame_paths: list[Path],
    onset_frame: int | None,
    offset_frame: int | None,
) -> list[Path]:
    """Keep only onset-to-offset frames when both frame numbers are available."""
    if onset_frame is None or offset_frame is None:
        return frame_paths

    selected_frames = [
        frame_path
        for position, frame_path in enumerate(frame_paths, start=1)
        if onset_frame <= extract_frame_number(frame_path, position) <= offset_frame
    ]

    return selected_frames or frame_paths


def get_frame_numbers(frame_paths: list[Path]) -> list[int]:
    """Get frame numbers for each selected image file."""
    return [
        extract_frame_number(frame_path, position)
        for position, frame_path in enumerate(frame_paths, start=1)
    ]


def find_scan_root(dataset_root: Path) -> Path:
    """Use datasets/casme2/Cropped when available, otherwise use the given root."""
    cropped_root = dataset_root / "Cropped"
    if cropped_root.exists() and cropped_root.is_dir():
        return cropped_root
    return dataset_root


def discover_sequences(
    dataset_root: Path,
    annotation_lookup: dict[str, AnnotationInfo],
    minimum_frames: int,
) -> list[SequenceInfo]:
    """Find Cropped/subXX/EPXX_XX folders and attach Excel annotations."""
    sequences: list[SequenceInfo] = []
    scan_root = find_scan_root(dataset_root)

    for folder in scan_root.rglob("*"):
        if not folder.is_dir():
            continue

        frame_paths = find_image_files(folder)
        if len(frame_paths) < minimum_frames:
            continue

        # A sequence folder should be a leaf image folder. This avoids treating
        # a parent folder as one giant sequence when images are nested below it.
        has_child_sequence = any(
            child.is_dir() and len(find_image_files(child)) >= minimum_frames
            for child in folder.iterdir()
        )
        if has_child_sequence:
            continue

        subject = extract_subject_from_path(folder)
        filename = folder.name.strip()
        annotation_key = build_annotation_key(subject, filename)
        annotation = annotation_lookup.get(annotation_key)

        if annotation is None:
            logging.warning(
                "Annotation missing for sequence %s. Key searched: %s",
                folder,
                annotation_key,
            )
            label = "unknown"
            onset_frame = None
            apex_frame = None
            offset_frame = None
            action_units = ""
        else:
            label = annotation.label
            onset_frame = annotation.onset_frame
            apex_frame = annotation.apex_frame
            offset_frame = annotation.offset_frame
            action_units = annotation.action_units

        selected_frames = filter_frames_by_annotation(
            frame_paths,
            onset_frame,
            offset_frame,
        )

        if len(selected_frames) < minimum_frames:
            logging.warning(
                "Sequence skipped because onset-to-offset frame range has "
                "fewer than %s frames: %s",
                minimum_frames,
                folder,
            )
            continue

        sequence_id = annotation_key if subject != "unknown" else folder.name
        sequences.append(
            SequenceInfo(
                subject=subject,
                sequence_id=sequence_id,
                filename=filename,
                label=label,
                onset_frame=onset_frame,
                apex_frame=apex_frame,
                offset_frame=offset_frame,
                action_units=action_units,
                path=folder,
                frame_paths=selected_frames,
                frame_numbers=get_frame_numbers(selected_frames),
            )
        )

    return sorted(sequences, key=lambda sequence: sequence.sequence_id)


def load_frame_bgr(frame_path: Path) -> np.ndarray | None:
    """Load one image with OpenCV and return None if the file is unreadable."""
    image = cv2.imread(str(frame_path))
    if image is None:
        logging.warning("Unreadable image skipped: %s", frame_path)
    return image


def extract_landmarks(face_mesh, image_bgr: np.ndarray) -> np.ndarray | None:
    """Detect one face and return MediaPipe landmarks as pixel coordinates."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    height, width = image_bgr.shape[:2]
    result = face_mesh.process(image_rgb)

    if not result.multi_face_landmarks:
        return None

    face_landmarks = result.multi_face_landmarks[0]
    coordinates = [
        [landmark.x * width, landmark.y * height, landmark.z * width]
        for landmark in face_landmarks.landmark
    ]
    return np.asarray(coordinates, dtype=np.float32)


def compute_roi_movement(displacement_matrix: np.ndarray, indices: list[int]) -> float:
    """Average movement for one facial region of interest."""
    valid_indices = [index for index in indices if index < displacement_matrix.shape[1]]
    if not valid_indices:
        return 0.0
    return float(np.mean(displacement_matrix[:, valid_indices]))


def compute_landmark_delta(
    start_landmarks: np.ndarray,
    end_landmarks: np.ndarray,
    indices: list[int] | None = None,
) -> float:
    """Average landmark displacement between two specific frames."""
    if indices is None:
        return float(np.mean(np.linalg.norm(end_landmarks - start_landmarks, axis=1)))

    valid_indices = [index for index in indices if index < start_landmarks.shape[0]]
    if not valid_indices:
        return 0.0

    differences = end_landmarks[valid_indices] - start_landmarks[valid_indices]
    return float(np.mean(np.linalg.norm(differences, axis=1)))


def find_closest_frame_index(frame_numbers: list[int], target_frame: int | None) -> int | None:
    """Find the detected frame closest to onset, apex, or offset metadata."""
    if target_frame is None or not frame_numbers:
        return None
    return min(
        range(len(frame_numbers)),
        key=lambda index: abs(frame_numbers[index] - target_frame),
    )


def compute_duration_features(sequence: SequenceInfo) -> dict[str, float]:
    """Compute simple timing features from onset, apex, and offset metadata."""
    if sequence.onset_frame is None or sequence.offset_frame is None:
        duration = float(len(sequence.frame_paths))
    else:
        duration = float(max(0, sequence.offset_frame - sequence.onset_frame))

    if sequence.onset_frame is None or sequence.apex_frame is None:
        onset_to_apex_duration = 0.0
    else:
        onset_to_apex_duration = float(max(0, sequence.apex_frame - sequence.onset_frame))

    if sequence.apex_frame is None or sequence.offset_frame is None:
        apex_to_offset_duration = 0.0
    else:
        apex_to_offset_duration = float(max(0, sequence.offset_frame - sequence.apex_frame))

    return {
        "duration_onset_to_offset": duration,
        "onset_to_apex_duration": onset_to_apex_duration,
        "apex_to_offset_duration": apex_to_offset_duration,
    }


def compute_sequence_features(
    landmark_frames: list[np.ndarray],
    frame_numbers: list[int],
    sequence: SequenceInfo,
) -> dict[str, float]:
    """Turn frame-by-frame landmarks into one row of sequence-level features."""
    stacked_landmarks = np.stack(landmark_frames)

    # Consecutive frame differences show how much each landmark moved over time.
    coordinate_differences = np.diff(stacked_landmarks, axis=0)
    displacement_matrix = np.linalg.norm(coordinate_differences, axis=2)

    return {
        "average_landmark_displacement": float(np.mean(displacement_matrix)),
        "max_landmark_displacement": float(np.max(displacement_matrix)),
        "displacement_std": float(np.std(displacement_matrix)),
        "eyebrow_roi_movement": compute_roi_movement(displacement_matrix, EYEBROW_INDICES),
        "eye_roi_movement": compute_roi_movement(displacement_matrix, EYE_INDICES),
        "mouth_roi_movement": compute_roi_movement(displacement_matrix, MOUTH_INDICES),
        "left_eyebrow_movement": compute_roi_movement(displacement_matrix, LEFT_EYEBROW_INDICES),
        "right_eyebrow_movement": compute_roi_movement(displacement_matrix, RIGHT_EYEBROW_INDICES),
        "left_eye_movement": compute_roi_movement(displacement_matrix, LEFT_EYE_INDICES),
        "right_eye_movement": compute_roi_movement(displacement_matrix, RIGHT_EYE_INDICES),
        "upper_lip_movement": compute_roi_movement(displacement_matrix, UPPER_LIP_INDICES),
        "lower_lip_movement": compute_roi_movement(displacement_matrix, LOWER_LIP_INDICES),
        "left_mouth_corner_movement": compute_roi_movement(
            displacement_matrix,
            LEFT_MOUTH_CORNER_INDICES,
        ),
        "right_mouth_corner_movement": compute_roi_movement(
            displacement_matrix,
            RIGHT_MOUTH_CORNER_INDICES,
        ),
        "nose_region_movement": compute_roi_movement(displacement_matrix, NOSE_INDICES),
        **compute_apex_features(stacked_landmarks, frame_numbers, sequence),
        **compute_duration_features(sequence),
        "frame_count": float(len(landmark_frames)),
    }


def compute_apex_features(
    stacked_landmarks: np.ndarray,
    frame_numbers: list[int],
    sequence: SequenceInfo,
) -> dict[str, float]:
    """Measure total movement into and out of the apex frame when available."""
    onset_index = find_closest_frame_index(frame_numbers, sequence.onset_frame)
    apex_index = find_closest_frame_index(frame_numbers, sequence.apex_frame)
    offset_index = find_closest_frame_index(frame_numbers, sequence.offset_frame)

    if onset_index is None or apex_index is None:
        onset_to_apex_displacement = 0.0
    else:
        onset_to_apex_displacement = compute_landmark_delta(
            stacked_landmarks[onset_index],
            stacked_landmarks[apex_index],
        )

    if apex_index is None or offset_index is None:
        apex_to_offset_displacement = 0.0
    else:
        apex_to_offset_displacement = compute_landmark_delta(
            stacked_landmarks[apex_index],
            stacked_landmarks[offset_index],
        )

    return {
        "onset_to_apex_displacement": onset_to_apex_displacement,
        "apex_to_offset_displacement": apex_to_offset_displacement,
    }


def extract_features_for_sequence(face_mesh, sequence: SequenceInfo) -> dict[str, str | float | int | None] | None:
    """Extract one CSV row for one annotated sequence folder."""
    landmark_frames: list[np.ndarray] = []
    detected_frame_numbers: list[int] = []
    unreadable_count = 0
    no_face_count = 0

    for frame_path, frame_number in zip(sequence.frame_paths, sequence.frame_numbers):
        image_bgr = load_frame_bgr(frame_path)
        if image_bgr is None:
            unreadable_count += 1
            continue

        landmarks = extract_landmarks(face_mesh, image_bgr)
        if landmarks is None:
            no_face_count += 1
            continue

        landmark_frames.append(landmarks)
        detected_frame_numbers.append(frame_number)

    if len(landmark_frames) < 2:
        logging.warning(
            "Sequence skipped because fewer than 2 frames had detected faces: %s "
            "(issues: %s unreadable, %s no face)",
            sequence.path,
            unreadable_count,
            no_face_count,
        )
        return None

    features = compute_sequence_features(
        landmark_frames=landmark_frames,
        frame_numbers=detected_frame_numbers,
        sequence=sequence,
    )
    return {
        "subject": sequence.subject,
        "sequence_id": sequence.sequence_id,
        "label": sequence.label,
        "onset_frame": sequence.onset_frame,
        "apex_frame": sequence.apex_frame,
        "offset_frame": sequence.offset_frame,
        "action_units": sequence.action_units,
        **features,
        "source_path": str(sequence.path),
    }


def write_feature_csv(rows: list[dict[str, str | float | int | None]], output_path: Path) -> None:
    """Save extracted sequence features to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "subject",
        "sequence_id",
        "label",
        "onset_frame",
        "apex_frame",
        "offset_frame",
        "action_units",
        "average_landmark_displacement",
        "max_landmark_displacement",
        "displacement_std",
        "eyebrow_roi_movement",
        "eye_roi_movement",
        "mouth_roi_movement",
        "left_eyebrow_movement",
        "right_eyebrow_movement",
        "left_eye_movement",
        "right_eye_movement",
        "upper_lip_movement",
        "lower_lip_movement",
        "left_mouth_corner_movement",
        "right_mouth_corner_movement",
        "nose_region_movement",
        "onset_to_apex_displacement",
        "apex_to_offset_displacement",
        "duration_onset_to_offset",
        "onset_to_apex_duration",
        "apex_to_offset_duration",
        "frame_count",
        "source_path",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract MediaPipe facial landmark displacement features from "
            "CASME2 Preprocessed v2 Cropped/subXX/sequence folders."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=f"Path to the CASME2 folder. Default: {DEFAULT_DATASET_ROOT}",
    )
    parser.add_argument(
        "--annotation-file",
        type=Path,
        default=None,
        help=(
            "Path to CASME2-coding-20140508.xlsx. Default: "
            "<dataset-root>/CASME2-coding-20140508.xlsx"
        ),
    )
    parser.add_argument(
        "--sheet-name",
        default=DEFAULT_SHEET_NAME,
        help=f"Excel sheet name. Default: {DEFAULT_SHEET_NAME}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"CSV output path. Default: {DEFAULT_OUTPUT_PATH}",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help=f"Skipped sequence log path. Default: {DEFAULT_LOG_PATH}",
    )
    parser.add_argument(
        "--minimum-frames",
        type=int,
        default=2,
        help="Minimum number of images required for a folder to count as a sequence.",
    )
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Optional small limit for testing before processing the full dataset.",
    )
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="Only list discovered sequences. Do not run MediaPipe or write features.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_file)

    dataset_root = args.dataset_root.resolve()
    if not dataset_root.exists() or not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root folder does not exist: {dataset_root}")

    annotation_file = (
        args.annotation_file.resolve()
        if args.annotation_file is not None
        else dataset_root / DEFAULT_ANNOTATION_FILENAME
    )
    annotation_lookup = load_annotation_lookup(annotation_file, args.sheet_name)

    sequences = discover_sequences(
        dataset_root=dataset_root,
        annotation_lookup=annotation_lookup,
        minimum_frames=args.minimum_frames,
    )
    if args.max_sequences is not None:
        sequences = sequences[: args.max_sequences]

    logging.info("Discovered %s candidate frame sequences.", len(sequences))

    if args.scan_only:
        for sequence in sequences:
            logging.info(
                "Sequence: %s | subject: %s | label: %s | frames selected: %s | "
                "onset/apex/offset: %s/%s/%s",
                sequence.sequence_id,
                sequence.subject,
                sequence.label,
                len(sequence.frame_paths),
                sequence.onset_frame,
                sequence.apex_frame,
                sequence.offset_frame,
            )
        return

    rows: list[dict[str, str | float | int | None]] = []
    face_mesh_solution = mp.solutions.face_mesh

    with face_mesh_solution.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        for index, sequence in enumerate(sequences, start=1):
            logging.info(
                "Processing sequence %s/%s: %s",
                index,
                len(sequences),
                sequence.sequence_id,
            )
            row = extract_features_for_sequence(face_mesh, sequence)
            if row is not None:
                rows.append(row)

    write_feature_csv(rows, args.output)
    logging.info("Saved %s feature rows to %s", len(rows), args.output)
    logging.info("Skipped sequence details were written to %s", args.log_file)


if __name__ == "__main__":
    main()
