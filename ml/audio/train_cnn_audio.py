"""Train a CNN audio classifier from CREMA-D log-mel spectrograms.

This script adds a deep-learning comparison model for offline thesis
experiments. It does not touch the frontend, live microphone code, facial
integration, or the event contract.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:
    torch = None
    nn = None
    DataLoader = object
    Dataset = object
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None

DATASET_BASE = Dataset if TORCH_IMPORT_ERROR is None else object
MODULE_BASE = nn.Module if TORCH_IMPORT_ERROR is None else object


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "datasets" / "crema_d" / "AudioWAV"
FALLBACK_DATASET_ROOT = PROJECT_ROOT / "datasets" / "cremad" / "AudioWAV"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_cnn_model.pth"
DEFAULT_EVALUATION_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_cnn_evaluation.json"
DEFAULT_RF_EVALUATION_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_optimized_evaluation.json"
DEFAULT_CNN_V1_EVALUATION_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_cnn_evaluation.json"
DEFAULT_CNN_V2_EVALUATION_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_cnn_evaluation_v2.json"

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
SAMPLE_RATE = 22_050
DEFAULT_N_MELS = 64
DEFAULT_SEGMENT_SECONDS = 2.0
DEFAULT_STRIDE_SECONDS = 1.0
DEFAULT_EPOCHS = 12

CREMAD_EMOTION_CODES = {
    "ANG": "anger",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happiness",
    "NEU": "neutral",
    "SAD": "sadness",
}

NEUTRAL_AUDIO_DISPLAY_LABEL = "vocal response detected"
INTERNAL_LABEL_TO_NEUTRAL_CATEGORY = {
    "anger": "elevated_vocal_response",
    "disgust": "vocal_tension_indicator",
    "fear": "vocal_tension_indicator",
    "happiness": "elevated_vocal_response",
    "neutral": "neutral_vocal_pattern",
    "sadness": "low_energy_vocal_response",
}
NEUTRAL_CATEGORY_TO_DISPLAY_LABEL = {
    "elevated_vocal_response": "elevated vocal response",
    "low_energy_vocal_response": "low-energy vocal response",
    "vocal_tension_indicator": "vocal tension indicator",
    "neutral_vocal_pattern": "neutral vocal pattern",
    "vocal_response_detected": "vocal response detected",
}


@dataclass(frozen=True)
class AudioFileInfo:
    """One parsed CREMA-D audio file."""

    file_id: str
    path: Path
    label: str


@dataclass(frozen=True)
class AudioSegment:
    """One fixed-duration training segment from an audio file."""

    file_id: str
    path: Path
    label: str
    start_seconds: float
    duration_seconds: float


def require_torch() -> None:
    """Raise a helpful error when PyTorch is not installed."""
    if TORCH_IMPORT_ERROR is not None:
        raise ImportError(
            "PyTorch is required for the CNN audio model. Install it in the "
            "project virtual environment, then rerun this script. Example: "
            ".\\venv\\Scripts\\pip.exe install torch"
        ) from TORCH_IMPORT_ERROR


def normalize_label(value: object) -> str:
    """Convert labels into comparable internal training text."""
    if value is None:
        return "unknown"
    text = str(value).strip().lower()
    if not text or text == "nan":
        return "unknown"
    return text


def get_neutral_category(internal_label: str) -> str:
    """Map an internal dataset label to a neutral vocal response category."""
    return INTERNAL_LABEL_TO_NEUTRAL_CATEGORY.get(
        normalize_label(internal_label),
        "vocal_response_detected",
    )


def get_display_label(internal_label: str) -> str:
    """Return UI-safe wording for a predicted internal label."""
    category = get_neutral_category(internal_label)
    return NEUTRAL_CATEGORY_TO_DISPLAY_LABEL.get(category, NEUTRAL_AUDIO_DISPLAY_LABEL)


def parse_cremad_filename(audio_path: Path) -> AudioFileInfo | None:
    """Parse filenames like 1001_DFA_ANG_XX.wav."""
    parts = audio_path.stem.split("_")
    if len(parts) < 4:
        return None

    emotion_code = parts[2].upper()
    label = CREMAD_EMOTION_CODES.get(emotion_code)
    if label is None:
        return None

    return AudioFileInfo(
        file_id=audio_path.stem,
        path=audio_path,
        label=label,
    )


def discover_audio_files(dataset_root: Path) -> list[AudioFileInfo]:
    """Find CREMA-D audio files in nested folders."""
    files: list[AudioFileInfo] = []
    for audio_path in sorted(dataset_root.rglob("*")):
        if not audio_path.is_file() or audio_path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        file_info = parse_cremad_filename(audio_path)
        if file_info is not None:
            files.append(file_info)
    return files


def build_segments(
    files: list[AudioFileInfo],
    segment_seconds: float,
    stride_seconds: float,
) -> list[AudioSegment]:
    """Split files into fixed-length segments while preserving file identity."""
    segments: list[AudioSegment] = []
    for file_info in files:
        try:
            duration = float(librosa.get_duration(path=file_info.path))
        except Exception:
            continue

        if duration <= 0.0:
            continue

        if duration <= segment_seconds:
            starts = [0.0]
        else:
            last_start = max(0.0, duration - segment_seconds)
            count = int(math.floor(last_start / stride_seconds)) + 1
            starts = [index * stride_seconds for index in range(count)]
            if starts[-1] < last_start:
                starts.append(last_start)

        for start_seconds in starts:
            segments.append(
                AudioSegment(
                    file_id=file_info.file_id,
                    path=file_info.path,
                    label=file_info.label,
                    start_seconds=float(start_seconds),
                    duration_seconds=float(segment_seconds),
                )
            )
    return segments


def load_audio_segment(
    path: Path,
    start_seconds: float,
    segment_seconds: float,
    sample_rate: int,
) -> np.ndarray:
    """Load a segment and pad/truncate it to a fixed number of samples."""
    expected_samples = int(round(segment_seconds * sample_rate))
    audio, _ = librosa.load(
        path,
        sr=sample_rate,
        mono=True,
        offset=max(0.0, start_seconds),
        duration=segment_seconds,
    )

    if audio.size < expected_samples:
        audio = np.pad(audio, (0, expected_samples - audio.size))
    elif audio.size > expected_samples:
        audio = audio[:expected_samples]

    return audio.astype(np.float32)


def audio_to_log_mel(
    audio: np.ndarray,
    sample_rate: int,
    n_mels: int,
    target_frames: int,
) -> np.ndarray:
    """Convert audio into a normalized log-mel spectrogram image."""
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_mels=n_mels,
        n_fft=1024,
        hop_length=512,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    if log_mel.shape[1] < target_frames:
        log_mel = np.pad(log_mel, ((0, 0), (0, target_frames - log_mel.shape[1])))
    elif log_mel.shape[1] > target_frames:
        log_mel = log_mel[:, :target_frames]

    mean = float(np.mean(log_mel))
    std = float(np.std(log_mel))
    if std < 1e-6:
        std = 1.0
    normalized = (log_mel - mean) / std
    return normalized.astype(np.float32)


class CremaDSpectrogramDataset(DATASET_BASE):
    """PyTorch dataset that creates log-mel spectrograms on demand."""

    def __init__(
        self,
        segments: list[AudioSegment],
        label_encoder: LabelEncoder,
        sample_rate: int,
        n_mels: int,
        segment_seconds: float,
        target_frames: int,
        preload: bool,
        augment: bool = False,
        time_mask_count: int = 0,
        time_mask_width: int = 0,
        freq_mask_count: int = 0,
        freq_mask_width: int = 0,
        noise_std: float = 0.0,
    ) -> None:
        self.segments = segments
        self.label_encoder = label_encoder
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.segment_seconds = segment_seconds
        self.target_frames = target_frames
        self.augment = augment
        self.time_mask_count = time_mask_count
        self.time_mask_width = time_mask_width
        self.freq_mask_count = freq_mask_count
        self.freq_mask_width = freq_mask_width
        self.noise_std = noise_std
        self.preloaded_rows: list[tuple[Any, Any]] | None = None
        if preload:
            self.preloaded_rows = [
                self._load_row(index, apply_augmentation=False)
                for index in range(len(self.segments))
            ]

    def __len__(self) -> int:
        return len(self.segments)

    def _load_row(self, index: int, apply_augmentation: bool) -> tuple[Any, Any]:
        segment = self.segments[index]
        audio = load_audio_segment(
            path=segment.path,
            start_seconds=segment.start_seconds,
            segment_seconds=self.segment_seconds,
            sample_rate=self.sample_rate,
        )
        spectrogram = audio_to_log_mel(
            audio=audio,
            sample_rate=self.sample_rate,
            n_mels=self.n_mels,
            target_frames=self.target_frames,
        )
        label = self.label_encoder.transform([segment.label])[0]
        if apply_augmentation:
            spectrogram = apply_specaugment(
                spectrogram=spectrogram,
                time_mask_count=self.time_mask_count,
                time_mask_width=self.time_mask_width,
                freq_mask_count=self.freq_mask_count,
                freq_mask_width=self.freq_mask_width,
                noise_std=self.noise_std,
            )
        return torch.from_numpy(spectrogram).unsqueeze(0), torch.tensor(label, dtype=torch.long)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        if self.preloaded_rows is not None:
            spectrogram_tensor, label_tensor = self.preloaded_rows[index]
            if self.augment:
                spectrogram = spectrogram_tensor.squeeze(0).numpy()
                spectrogram = apply_specaugment(
                    spectrogram=spectrogram,
                    time_mask_count=self.time_mask_count,
                    time_mask_width=self.time_mask_width,
                    freq_mask_count=self.freq_mask_count,
                    freq_mask_width=self.freq_mask_width,
                    noise_std=self.noise_std,
                )
                return torch.from_numpy(spectrogram).unsqueeze(0), label_tensor
            return spectrogram_tensor, label_tensor
        return self._load_row(index, apply_augmentation=self.augment)


def apply_specaugment(
    spectrogram: np.ndarray,
    time_mask_count: int,
    time_mask_width: int,
    freq_mask_count: int,
    freq_mask_width: int,
    noise_std: float,
) -> np.ndarray:
    """Apply simple SpecAugment-style masks and small noise for training only."""
    augmented = np.array(spectrogram, copy=True)
    mel_count, frame_count = augmented.shape

    for _ in range(max(0, freq_mask_count)):
        width = np.random.randint(0, min(freq_mask_width, mel_count) + 1)
        if width == 0:
            continue
        start = np.random.randint(0, max(1, mel_count - width + 1))
        augmented[start : start + width, :] = 0.0

    for _ in range(max(0, time_mask_count)):
        width = np.random.randint(0, min(time_mask_width, frame_count) + 1)
        if width == 0:
            continue
        start = np.random.randint(0, max(1, frame_count - width + 1))
        augmented[:, start : start + width] = 0.0

    if noise_std > 0.0:
        augmented += np.random.normal(0.0, noise_std, size=augmented.shape).astype(np.float32)

    return augmented.astype(np.float32)


class SimpleAudioCNN(MODULE_BASE):
    """Small CNN for log-mel spectrogram classification."""

    def __init__(self, num_classes: int, use_conv_dropout: bool = True) -> None:
        super().__init__()
        layers: list[Any] = [
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        ]
        if use_conv_dropout:
            layers.append(nn.Dropout2d(0.1))
        layers.extend(
            [
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
        )
        if use_conv_dropout:
            layers.append(nn.Dropout2d(0.1))
        layers.extend(
            [
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
        )
        if use_conv_dropout:
            layers.append(nn.Dropout2d(0.15))
        layers.extend(
            [
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(),
            ]
        )
        if use_conv_dropout:
            layers.append(nn.Dropout2d(0.15))
        layers.append(nn.AdaptiveAvgPool2d((4, 4)))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: Any) -> Any:
        x = self.features(x)
        return self.classifier(x)


def split_file_ids(
    files: list[AudioFileInfo],
    test_size: float,
    random_state: int,
) -> tuple[set[str], set[str], bool]:
    """Split by original file so segments from one file do not leak."""
    file_ids = np.asarray([file_info.file_id for file_info in files])
    labels = np.asarray([file_info.label for file_info in files])
    class_counts = Counter(labels)
    estimated_test_rows = max(1, int(round(len(files) * test_size)))
    can_stratify = min(class_counts.values()) >= 2 and estimated_test_rows >= len(class_counts)
    stratify = labels if can_stratify else None
    train_ids, test_ids = train_test_split(
        file_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    return set(train_ids.tolist()), set(test_ids.tolist()), can_stratify


def class_weights_from_segments(
    segments: list[AudioSegment],
    label_encoder: LabelEncoder,
    device: Any,
) -> Any:
    """Build balanced class weights for CrossEntropyLoss."""
    labels = [segment.label for segment in segments]
    counts = Counter(labels)
    total = sum(counts.values())
    class_count = len(label_encoder.classes_)
    weights = []
    for label in label_encoder.classes_:
        weights.append(total / (class_count * counts[str(label)]))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one_epoch(
    model: Any,
    data_loader: Any,
    criterion: Any,
    optimizer: Any,
    device: Any,
) -> float:
    """Train for one epoch and return average loss."""
    model.train()
    total_loss = 0.0
    total_rows = 0
    for inputs, targets in data_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = int(inputs.shape[0])
        total_loss += float(loss.item()) * batch_size
        total_rows += batch_size

    return total_loss / max(1, total_rows)


def predict_segments(
    model: Any,
    data_loader: Any,
    device: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return true labels, predicted labels, and probabilities for segments."""
    model.eval()
    all_true: list[int] = []
    all_pred: list[int] = []
    all_probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
            predictions = np.argmax(probabilities, axis=1).tolist()
            all_pred.extend(predictions)
            all_probabilities.extend(list(probabilities))
            all_true.extend(targets.numpy().tolist())
    return np.asarray(all_true), np.asarray(all_pred), np.asarray(all_probabilities)


def majority_vote_by_file(
    segments: list[AudioSegment],
    segment_predictions: np.ndarray,
    label_encoder: LabelEncoder,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate segment predictions into one prediction per original file."""
    predictions_by_file: dict[str, list[int]] = defaultdict(list)
    truth_by_file: dict[str, str] = {}
    for segment, prediction in zip(segments, segment_predictions):
        predictions_by_file[segment.file_id].append(int(prediction))
        truth_by_file[segment.file_id] = segment.label

    y_true: list[int] = []
    y_pred: list[int] = []
    for file_id in sorted(predictions_by_file):
        vote_counts = Counter(predictions_by_file[file_id])
        y_pred.append(vote_counts.most_common(1)[0][0])
        y_true.append(label_encoder.transform([truth_by_file[file_id]])[0])
    return np.asarray(y_true), np.asarray(y_pred)


def average_probability_by_file(
    segments: list[AudioSegment],
    segment_probabilities: np.ndarray,
    label_encoder: LabelEncoder,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate segment softmax probabilities into one prediction per file."""
    probabilities_by_file: dict[str, list[np.ndarray]] = defaultdict(list)
    truth_by_file: dict[str, str] = {}
    for segment, probabilities in zip(segments, segment_probabilities):
        probabilities_by_file[segment.file_id].append(probabilities)
        truth_by_file[segment.file_id] = segment.label

    y_true: list[int] = []
    y_pred: list[int] = []
    for file_id in sorted(probabilities_by_file):
        average_probabilities = np.mean(probabilities_by_file[file_id], axis=0)
        y_pred.append(int(np.argmax(average_probabilities)))
        y_true.append(label_encoder.transform([truth_by_file[file_id]])[0])
    return np.asarray(y_true), np.asarray(y_pred)


def evaluate_model(
    model: Any,
    data_loader: Any,
    segments: list[AudioSegment],
    label_encoder: LabelEncoder,
    device: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Evaluate at segment, majority-vote, and average-probability levels."""
    segment_y_true, segment_y_pred, segment_probabilities = predict_segments(
        model,
        data_loader,
        device,
    )
    segment_metrics = build_metrics(segment_y_true, segment_y_pred, label_encoder)
    majority_y_true, majority_y_pred = majority_vote_by_file(
        segments=segments,
        segment_predictions=segment_y_pred,
        label_encoder=label_encoder,
    )
    average_y_true, average_y_pred = average_probability_by_file(
        segments=segments,
        segment_probabilities=segment_probabilities,
        label_encoder=label_encoder,
    )
    majority_metrics = build_metrics(majority_y_true, majority_y_pred, label_encoder)
    average_probability_metrics = build_metrics(
        average_y_true,
        average_y_pred,
        label_encoder,
    )
    return segment_metrics, majority_metrics, average_probability_metrics


def build_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_encoder: LabelEncoder,
) -> dict[str, Any]:
    """Build accuracy, weighted F1, and confusion matrix metrics."""
    labels = list(range(len(label_encoder.classes_)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "classes": label_encoder.classes_.tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "confusion_matrix_labels": label_encoder.classes_.tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=label_encoder.classes_,
            zero_division=0,
            output_dict=True,
        ),
    }


def load_rf_comparison(evaluation_path: Path) -> dict[str, Any] | None:
    """Load existing optimized RF metrics when available."""
    if not evaluation_path.exists():
        return None
    payload = json.loads(evaluation_path.read_text(encoding="utf-8"))
    comparison = payload.get("comparison", {})
    sequence = comparison.get("sequence", {})
    return {
        "accuracy": sequence.get("accuracy"),
        "f1_weighted": sequence.get("f1_weighted"),
        "source": str(evaluation_path),
    }


def load_cnn_v1_comparison(evaluation_path: Path) -> dict[str, Any] | None:
    """Load the first CNN run metrics when available."""
    if not evaluation_path.exists():
        return None
    payload = json.loads(evaluation_path.read_text(encoding="utf-8"))
    file_metrics = payload.get("file_majority_vote_metrics", {})
    segment_metrics = payload.get("segment_level_metrics", {})
    return {
        "file_accuracy": file_metrics.get("accuracy"),
        "file_f1_weighted": file_metrics.get("f1_weighted"),
        "segment_accuracy": segment_metrics.get("accuracy"),
        "segment_f1_weighted": segment_metrics.get("f1_weighted"),
        "source": str(evaluation_path),
    }


def load_cnn_v2_comparison(evaluation_path: Path) -> dict[str, Any] | None:
    """Load the second CNN run metrics when available."""
    if not evaluation_path.exists():
        return None
    payload = json.loads(evaluation_path.read_text(encoding="utf-8"))
    file_metrics = payload.get("file_average_probability_metrics")
    if file_metrics is None:
        file_metrics = payload.get("file_majority_vote_metrics", {})
    segment_metrics = payload.get("segment_level_metrics", {})
    return {
        "file_accuracy": file_metrics.get("accuracy"),
        "file_f1_weighted": file_metrics.get("f1_weighted"),
        "segment_accuracy": segment_metrics.get("accuracy"),
        "segment_f1_weighted": segment_metrics.get("f1_weighted"),
        "source": str(evaluation_path),
    }


def save_model(
    model: Any,
    label_encoder: LabelEncoder,
    args: argparse.Namespace,
    target_frames: int,
    model_path: Path,
) -> None:
    """Save a PyTorch checkpoint with preprocessing metadata."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    classes = label_encoder.classes_.tolist()
    label_to_category = {label: get_neutral_category(label) for label in classes}
    label_to_display = {label: get_display_label(label) for label in classes}
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "sample_rate": args.sample_rate,
            "n_mels": args.n_mels,
            "segment_seconds": args.segment_seconds,
            "target_frames": target_frames,
            "label_to_category": label_to_category,
            "label_to_display_label": label_to_display,
            "neutral_display_label": NEUTRAL_AUDIO_DISPLAY_LABEL,
            "model_type": "cnn_log_mel",
            "uses_conv_dropout": True,
            "default_aggregation": "average_probability",
        },
        model_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CNN audio classifier from CREMA-D log-mel spectrograms."
    )
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--evaluation-output", type=Path, default=DEFAULT_EVALUATION_PATH)
    parser.add_argument("--rf-evaluation", type=Path, default=DEFAULT_RF_EVALUATION_PATH)
    parser.add_argument("--cnn-v1-evaluation", type=Path, default=DEFAULT_CNN_V1_EVALUATION_PATH)
    parser.add_argument("--cnn-v2-evaluation", type=Path, default=DEFAULT_CNN_V2_EVALUATION_PATH)
    parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE)
    parser.add_argument("--n-mels", type=int, default=DEFAULT_N_MELS)
    parser.add_argument("--segment-seconds", type=float, default=DEFAULT_SEGMENT_SECONDS)
    parser.add_argument("--stride-seconds", type=float, default=DEFAULT_STRIDE_SECONDS)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--time-mask-count", type=int, default=2)
    parser.add_argument("--time-mask-width", type=int, default=12)
    parser.add_argument("--freq-mask-count", type=int, default=2)
    parser.add_argument("--freq-mask-width", type=int, default=8)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument(
        "--no-preload-spectrograms",
        action="store_true",
        help="Load audio during each epoch instead of precomputing spectrogram tensors.",
    )
    return parser.parse_args()


def resolve_dataset_root(dataset_root: Path | None) -> Path:
    """Choose the project's current CREMA-D folder by default."""
    if dataset_root is not None:
        return dataset_root.resolve()
    if DEFAULT_DATASET_ROOT.exists():
        return DEFAULT_DATASET_ROOT
    return FALLBACK_DATASET_ROOT


def main() -> None:
    args = parse_args()
    require_torch()
    torch.manual_seed(args.random_state)
    np.random.seed(args.random_state)

    dataset_root = resolve_dataset_root(args.dataset_root)
    if not dataset_root.exists():
        raise FileNotFoundError(f"CREMA-D AudioWAV folder not found: {dataset_root}")

    files = discover_audio_files(dataset_root)
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise ValueError(f"No CREMA-D audio files found under {dataset_root}")

    train_file_ids, test_file_ids, used_stratified_split = split_file_ids(
        files=files,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    train_pool_files = [
        file_info for file_info in files if file_info.file_id in train_file_ids
    ]
    test_files = [file_info for file_info in files if file_info.file_id in test_file_ids]
    final_train_file_ids, validation_file_ids, used_stratified_validation_split = split_file_ids(
        files=train_pool_files,
        test_size=args.validation_size,
        random_state=args.random_state + 1,
    )
    train_files = [
        file_info for file_info in train_pool_files if file_info.file_id in final_train_file_ids
    ]
    validation_files = [
        file_info for file_info in train_pool_files if file_info.file_id in validation_file_ids
    ]
    train_segments = build_segments(train_files, args.segment_seconds, args.stride_seconds)
    validation_segments = build_segments(
        validation_files,
        args.segment_seconds,
        args.stride_seconds,
    )
    test_segments = build_segments(test_files, args.segment_seconds, args.stride_seconds)

    label_encoder = LabelEncoder()
    label_encoder.fit([file_info.label for file_info in files])

    target_frames = 1 + int(round(args.segment_seconds * args.sample_rate)) // 512
    preload = not args.no_preload_spectrograms
    if preload:
        print("Preloading log-mel spectrogram tensors into memory...")
    train_dataset = CremaDSpectrogramDataset(
        segments=train_segments,
        label_encoder=label_encoder,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        segment_seconds=args.segment_seconds,
        target_frames=target_frames,
        preload=preload,
        augment=args.augment,
        time_mask_count=args.time_mask_count,
        time_mask_width=args.time_mask_width,
        freq_mask_count=args.freq_mask_count,
        freq_mask_width=args.freq_mask_width,
        noise_std=args.noise_std,
    )
    test_dataset = CremaDSpectrogramDataset(
        segments=test_segments,
        label_encoder=label_encoder,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        segment_seconds=args.segment_seconds,
        target_frames=target_frames,
        preload=preload,
        augment=False,
    )
    validation_dataset = CremaDSpectrogramDataset(
        segments=validation_segments,
        label_encoder=label_encoder,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        segment_seconds=args.segment_seconds,
        target_frames=target_frames,
        preload=preload,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    if args.device == "cuda":
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SimpleAudioCNN(num_classes=len(label_encoder.classes_)).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights_from_segments(train_segments, label_encoder, device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    history: list[dict[str, float]] = []
    best_validation_f1 = -1.0
    best_epoch = 0
    best_state_dict: dict[str, Any] | None = None
    epochs_without_improvement = 0
    print(f"Training CNN on {device} with {len(train_segments)} train segments.")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        (
            validation_segment_metrics,
            validation_majority_metrics,
            validation_average_probability_metrics,
        ) = evaluate_model(
            model=model,
            data_loader=validation_loader,
            segments=validation_segments,
            label_encoder=label_encoder,
            device=device,
        )
        validation_f1 = validation_average_probability_metrics["f1_weighted"]
        improved = validation_f1 > best_validation_f1 + args.min_delta
        if improved:
            best_validation_f1 = validation_f1
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "validation_majority_vote_accuracy": validation_majority_metrics["accuracy"],
                "validation_majority_vote_f1_weighted": validation_majority_metrics["f1_weighted"],
                "validation_average_probability_accuracy": validation_average_probability_metrics["accuracy"],
                "validation_average_probability_f1_weighted": validation_average_probability_metrics["f1_weighted"],
                "validation_segment_accuracy": validation_segment_metrics["accuracy"],
                "validation_segment_f1_weighted": validation_segment_metrics["f1_weighted"],
                "best_validation_average_probability_f1_weighted": best_validation_f1,
                "epochs_without_improvement": float(epochs_without_improvement),
            }
        )
        print(
            f"Epoch {epoch}/{args.epochs} | loss: {train_loss:.4f} | "
            f"val avg-prob acc: {validation_average_probability_metrics['accuracy']:.4f} | "
            f"val avg-prob F1: {validation_average_probability_metrics['f1_weighted']:.4f} | "
            f"best F1: {best_validation_f1:.4f}"
        )

        if epochs_without_improvement >= args.patience:
            print(
                f"Early stopping at epoch {epoch}; no validation F1 improvement "
                f"for {args.patience} epochs."
            )
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    segment_metrics, majority_metrics, average_probability_metrics = evaluate_model(
        model=model,
        data_loader=test_loader,
        segments=test_segments,
        label_encoder=label_encoder,
        device=device,
    )
    (
        validation_segment_metrics,
        validation_majority_metrics,
        validation_average_probability_metrics,
    ) = evaluate_model(
        model=model,
        data_loader=validation_loader,
        segments=validation_segments,
        label_encoder=label_encoder,
        device=device,
    )
    rf_metrics = load_rf_comparison(args.rf_evaluation)
    cnn_v1_metrics = load_cnn_v1_comparison(args.cnn_v1_evaluation)
    cnn_v2_metrics = load_cnn_v2_comparison(args.cnn_v2_evaluation)

    save_model(model, label_encoder, args, target_frames, args.model_output)

    comparison = {
        "cnn_file_majority_vote": {
            "accuracy": majority_metrics["accuracy"],
            "f1_weighted": majority_metrics["f1_weighted"],
        },
        "cnn_file_average_probability": {
            "accuracy": average_probability_metrics["accuracy"],
            "f1_weighted": average_probability_metrics["f1_weighted"],
        },
        "cnn_segment_level": {
            "accuracy": segment_metrics["accuracy"],
            "f1_weighted": segment_metrics["f1_weighted"],
        },
        "optimized_random_forest": rf_metrics,
        "cnn_v1": cnn_v1_metrics,
        "cnn_v2": cnn_v2_metrics,
    }
    evaluation_payload = {
        "model_type": "cnn_log_mel",
        "model_path": str(args.model_output),
        "dataset_root": str(dataset_root),
        "sample_rate": args.sample_rate,
        "n_mels": args.n_mels,
        "segment_seconds": args.segment_seconds,
        "stride_seconds": args.stride_seconds,
        "epochs": args.epochs,
        "epochs_trained": len(history),
        "early_stopping_patience": args.patience,
        "early_stopping_min_delta": args.min_delta,
        "best_epoch": best_epoch,
        "best_validation_average_probability_f1_weighted": best_validation_f1,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "preloaded_spectrograms": preload,
        "augmentation": {
            "enabled": args.augment,
            "time_mask_count": args.time_mask_count,
            "time_mask_width": args.time_mask_width,
            "freq_mask_count": args.freq_mask_count,
            "freq_mask_width": args.freq_mask_width,
            "noise_std": args.noise_std,
            "applied_to": "training_only",
        },
        "device": str(device),
        "train_files": len(train_files),
        "validation_files": len(validation_files),
        "test_files": len(test_files),
        "train_segments": len(train_segments),
        "validation_segments": len(validation_segments),
        "test_segments": len(test_segments),
        "used_stratified_file_split": used_stratified_split,
        "used_stratified_validation_split": used_stratified_validation_split,
        "class_distribution": {
            label: int(count) for label, count in Counter(file_info.label for file_info in files).items()
        },
        "validation_segment_level_metrics": validation_segment_metrics,
        "validation_file_majority_vote_metrics": validation_majority_metrics,
        "validation_file_average_probability_metrics": validation_average_probability_metrics,
        "segment_level_metrics": segment_metrics,
        "file_majority_vote_metrics": majority_metrics,
        "file_average_probability_metrics": average_probability_metrics,
        "training_history": history,
        "comparison": comparison,
        "neutral_output_note": (
            "Dataset labels are internal training targets. User-facing outputs "
            "should use display_label and vocal_response_category."
        ),
    }
    args.evaluation_output.parent.mkdir(parents=True, exist_ok=True)
    args.evaluation_output.write_text(
        json.dumps(evaluation_payload, indent=2),
        encoding="utf-8",
    )

    print("\nCNN evaluation:")
    print(
        "CNN file majority vote | "
        f"accuracy: {majority_metrics['accuracy']:.4f} | "
        f"weighted F1: {majority_metrics['f1_weighted']:.4f}"
    )
    print(
        "CNN file average probability | "
        f"accuracy: {average_probability_metrics['accuracy']:.4f} | "
        f"weighted F1: {average_probability_metrics['f1_weighted']:.4f}"
    )
    print(
        "CNN segment level | "
        f"accuracy: {segment_metrics['accuracy']:.4f} | "
        f"weighted F1: {segment_metrics['f1_weighted']:.4f}"
    )
    if rf_metrics is not None:
        print(
            "Optimized RF | "
            f"accuracy: {rf_metrics['accuracy']:.4f} | "
            f"weighted F1: {rf_metrics['f1_weighted']:.4f}"
        )
    if cnn_v1_metrics is not None:
        print(
            "CNN v1 file majority vote | "
            f"accuracy: {cnn_v1_metrics['file_accuracy']:.4f} | "
            f"weighted F1: {cnn_v1_metrics['file_f1_weighted']:.4f}"
        )
    if cnn_v2_metrics is not None:
        print(
            "CNN v2 file level | "
            f"accuracy: {cnn_v2_metrics['file_accuracy']:.4f} | "
            f"weighted F1: {cnn_v2_metrics['file_f1_weighted']:.4f}"
        )
    print(f"Best validation epoch: {best_epoch}")
    print(f"\nSaved CNN model to: {args.model_output}")
    print(f"Saved CNN evaluation to: {args.evaluation_output}")


if __name__ == "__main__":
    main()
