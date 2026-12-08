"""Predict a neutral vocal indicator with the CNN audio model.

The CNN may predict an internal CREMA-D training label, but UI code should use
the neutral display fields returned by this helper.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import librosa
import numpy as np

try:
    import torch
except ImportError as exc:
    torch = None
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.audio.train_cnn_audio import (
    DEFAULT_MODEL_PATH,
    NEUTRAL_AUDIO_DISPLAY_LABEL,
    SimpleAudioCNN,
    audio_to_log_mel,
    get_neutral_category,
    load_audio_segment,
)

DEFAULT_V2_MODEL_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_cnn_model_v2.pth"
DEFAULT_AUGMENTED_MODEL_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_cnn_model_augmented.pth"
DEFAULT_BEST_MODEL_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_best_model.pth"
DEFAULT_V1_EVALUATION_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_cnn_evaluation.json"
DEFAULT_V2_EVALUATION_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_cnn_evaluation_v2.json"
DEFAULT_AUGMENTED_EVALUATION_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_cnn_augmented_evaluation.json"
DEFAULT_COMBINED_EVALUATION_PATH = (
    PROJECT_ROOT / "ml" / "audio" / "models" / "audio_combined_dataset_evaluation.json"
)


def load_file_level_f1(evaluation_path: Path) -> float:
    """Read file-level weighted F1 from a CNN evaluation file."""
    if not evaluation_path.exists():
        return -1.0
    payload = json.loads(evaluation_path.read_text(encoding="utf-8"))
    average_metrics = payload.get("file_average_probability_metrics")
    if average_metrics is not None:
        return float(average_metrics.get("f1_weighted", -1.0))
    return float(payload.get("file_majority_vote_metrics", {}).get("f1_weighted", -1.0))


def load_combined_cremad_f1(evaluation_path: Path) -> float:
    """Read CREMA-D-held-out weighted F1 from the combined dataset experiment."""
    if not evaluation_path.exists():
        return -1.0
    payload = json.loads(evaluation_path.read_text(encoding="utf-8"))
    cremad_eval = (
        payload.get("combined", {})
        .get("evaluations", {})
        .get("cremad_heldout_test", {})
    )
    average_metrics = cremad_eval.get("file_average_probability_metrics")
    if average_metrics is not None:
        return float(average_metrics.get("f1_weighted", -1.0))
    return float(cremad_eval.get("file_majority_vote_metrics", {}).get("f1_weighted", -1.0))


def choose_best_default_model() -> Path:
    """Pick the best available CNN checkpoint from saved evaluations."""
    candidates = [
        (DEFAULT_MODEL_PATH, load_file_level_f1(DEFAULT_V1_EVALUATION_PATH)),
        (DEFAULT_V2_MODEL_PATH, load_file_level_f1(DEFAULT_V2_EVALUATION_PATH)),
        (
            DEFAULT_AUGMENTED_MODEL_PATH,
            load_file_level_f1(DEFAULT_AUGMENTED_EVALUATION_PATH),
        ),
        (
            DEFAULT_BEST_MODEL_PATH,
            load_combined_cremad_f1(DEFAULT_COMBINED_EVALUATION_PATH),
        ),
    ]
    existing_candidates = [
        (model_path, f1_score) for model_path, f1_score in candidates if model_path.exists()
    ]
    if not existing_candidates:
        return DEFAULT_MODEL_PATH
    return max(existing_candidates, key=lambda item: item[1])[0]


def require_torch() -> None:
    """Raise a helpful error when PyTorch is not installed."""
    if TORCH_IMPORT_ERROR is not None:
        raise ImportError(
            "PyTorch is required for CNN audio prediction. Install it in the "
            "project virtual environment, then rerun this script. Example: "
            ".\\venv\\Scripts\\pip.exe install torch"
        ) from TORCH_IMPORT_ERROR


def load_checkpoint(model_path: Path) -> dict:
    """Load the saved CNN checkpoint."""
    if model_path == DEFAULT_MODEL_PATH:
        model_path = choose_best_default_model()
    if not model_path.exists():
        raise FileNotFoundError(f"CNN model file not found: {model_path}")
    return torch.load(model_path, map_location="cpu")


def predict_audio_file(
    model_path: Path,
    audio_path: Path,
    start_seconds: float = 0.0,
    aggregation: str = "average_probability",
) -> dict:
    """Predict one audio segment and return neutral review-support fields."""
    require_torch()
    checkpoint = load_checkpoint(model_path)
    classes = checkpoint["classes"]
    model_state = checkpoint["model_state_dict"]
    uses_conv_dropout = checkpoint.get(
        "uses_conv_dropout",
        "features.12.weight" in model_state,
    )
    model = SimpleAudioCNN(
        num_classes=len(classes),
        use_conv_dropout=uses_conv_dropout,
    )
    model.load_state_dict(model_state)
    model.eval()

    sample_rate = int(checkpoint["sample_rate"])
    n_mels = int(checkpoint["n_mels"])
    segment_seconds = float(checkpoint["segment_seconds"])
    target_frames = int(checkpoint["target_frames"])
    label_to_display = checkpoint.get("label_to_display_label", {})
    label_to_category = checkpoint.get("label_to_category", {})
    neutral_display_label = checkpoint.get(
        "neutral_display_label",
        NEUTRAL_AUDIO_DISPLAY_LABEL,
    )

    if aggregation == "segment":
        start_times = [start_seconds]
    elif aggregation == "average_probability":
        duration = float(librosa.get_duration(path=audio_path))
        stride_seconds = segment_seconds / 2.0
        if duration <= segment_seconds:
            start_times = [0.0]
        else:
            last_start = max(0.0, duration - segment_seconds)
            count = int(math.floor(last_start / stride_seconds)) + 1
            start_times = [index * stride_seconds for index in range(count)]
            if start_times[-1] < last_start:
                start_times.append(last_start)
    else:
        raise ValueError(f"Unknown aggregation mode: {aggregation}")

    input_tensors = []
    for current_start in start_times:
        audio = load_audio_segment(
            path=audio_path,
            start_seconds=current_start,
            segment_seconds=segment_seconds,
            sample_rate=sample_rate,
        )
        spectrogram = audio_to_log_mel(
            audio=audio,
            sample_rate=sample_rate,
            n_mels=n_mels,
            target_frames=target_frames,
        )
        input_tensors.append(torch.from_numpy(spectrogram).unsqueeze(0))
    input_tensor = torch.stack(input_tensors, dim=0)

    with torch.no_grad():
        logits = model(input_tensor)
        segment_probabilities = torch.softmax(logits, dim=1).numpy()

    if aggregation == "average_probability":
        probabilities = np.mean(segment_probabilities, axis=0)
    else:
        probabilities = segment_probabilities[0]

    predicted_index = int(np.argmax(probabilities))
    internal_label = classes[predicted_index]
    confidence = float(probabilities[predicted_index])
    display_label = label_to_display.get(internal_label, neutral_display_label)

    return {
        "internal_label": internal_label,
        "predicted_class_index": predicted_index,
        "neutral_vocal_indicator": display_label,
        "display_label": display_label,
        "confidence": confidence,
        "vocal_response_category": label_to_category.get(
            internal_label,
            get_neutral_category(internal_label),
        ),
        "aggregation": aggregation,
        "segments_used": len(start_times),
        "model_type": checkpoint.get("model_type", "cnn_log_mel"),
        "usage_note": (
            "Use neutral_vocal_indicator, display_label, and "
            "vocal_response_category for review support. internal_label is "
            "model metadata, not a user-facing conclusion."
        ),
    }


def predict_audio_array(
    model_path: Path,
    audio: np.ndarray,
    input_sample_rate: int,
) -> dict[str, Any]:
    """Predict a full live speech segment already isolated by VAD."""
    require_torch()
    checkpoint = load_checkpoint(model_path)
    classes = checkpoint["classes"]
    model_state = checkpoint["model_state_dict"]
    uses_conv_dropout = checkpoint.get(
        "uses_conv_dropout",
        "features.12.weight" in model_state,
    )
    model = SimpleAudioCNN(
        num_classes=len(classes),
        use_conv_dropout=uses_conv_dropout,
    )
    model.load_state_dict(model_state)
    model.eval()

    sample_rate = int(checkpoint["sample_rate"])
    n_mels = int(checkpoint["n_mels"])
    segment_seconds = float(checkpoint["segment_seconds"])
    target_frames = int(checkpoint["target_frames"])
    label_to_display = checkpoint.get("label_to_display_label", {})
    label_to_category = checkpoint.get("label_to_category", {})
    neutral_display_label = checkpoint.get(
        "neutral_display_label",
        NEUTRAL_AUDIO_DISPLAY_LABEL,
    )

    audio = np.asarray(audio, dtype=np.float32)
    if input_sample_rate != sample_rate:
        audio = librosa.resample(
            audio,
            orig_sr=input_sample_rate,
            target_sr=sample_rate,
        )

    if audio.size:
        audio = audio - float(np.mean(audio))
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-6:
            audio = audio / max(1.0, peak)

    expected_samples = int(round(segment_seconds * sample_rate))
    stride_samples = max(1, expected_samples // 2)
    if audio.size <= expected_samples:
        starts = [0]
    else:
        starts = list(range(0, max(1, audio.size - expected_samples + 1), stride_samples))
        last_start = max(0, audio.size - expected_samples)
        if starts[-1] != last_start:
            starts.append(last_start)

    input_tensors = []
    for start in starts:
        segment = audio[start : start + expected_samples]
        if segment.size < expected_samples:
            segment = np.pad(segment, (0, expected_samples - segment.size))
        elif segment.size > expected_samples:
            segment = segment[:expected_samples]

        spectrogram = audio_to_log_mel(
            audio=segment,
            sample_rate=sample_rate,
            n_mels=n_mels,
            target_frames=target_frames,
        )
        input_tensors.append(torch.from_numpy(spectrogram).unsqueeze(0))

    input_tensor = torch.stack(input_tensors, dim=0)
    with torch.no_grad():
        logits = model(input_tensor)
        segment_probabilities = torch.softmax(logits, dim=1).cpu().numpy()

    probabilities = np.mean(segment_probabilities, axis=0)
    predicted_index = int(np.argmax(probabilities))
    internal_label = classes[predicted_index]
    confidence = float(probabilities[predicted_index])
    display_label = label_to_display.get(internal_label, neutral_display_label)
    top_indices = np.argsort(probabilities)[::-1][:3]

    return {
        "internal_label": internal_label,
        "predicted_class_index": predicted_index,
        "neutral_vocal_indicator": display_label,
        "display_label": display_label,
        "confidence": confidence,
        "vocal_response_category": label_to_category.get(
            internal_label,
            get_neutral_category(internal_label),
        ),
        "aggregation": "vad_segment_average_probability",
        "segments_used": len(starts),
        "duration_seconds": float(audio.size / sample_rate) if sample_rate else 0.0,
        "top3": [
            {
                "label": str(classes[index]),
                "probability": float(probabilities[index]),
            }
            for index in top_indices
        ],
        "model_type": checkpoint.get("model_type", "cnn_log_mel"),
        "model_sample_rate": sample_rate,
        "n_mels": n_mels,
        "segment_seconds": segment_seconds,
        "target_frames": target_frames,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict a neutral vocal indicator from an audio file with the CNN model."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--audio-path", type=Path, required=True)
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument(
        "--aggregation",
        choices=["segment", "average_probability"],
        default="average_probability",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction = predict_audio_file(
        model_path=args.model,
        audio_path=args.audio_path,
        start_seconds=args.start_seconds,
        aggregation=args.aggregation,
    )
    print(json.dumps(prediction, indent=2))


if __name__ == "__main__":
    main()
