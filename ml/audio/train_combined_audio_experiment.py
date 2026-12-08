"""Run CREMA-D and TESS combined-dataset audio CNN experiments.

This script is offline-only. It does not touch frontend code, live microphone
capture, facial integration, or the event contract.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import LabelEncoder

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
except ImportError as exc:
    torch = None
    nn = None
    DataLoader = object
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.audio.train_cnn_audio import (
    DEFAULT_CNN_V1_EVALUATION_PATH,
    DEFAULT_DATASET_ROOT,
    DEFAULT_MODEL_PATH as DEFAULT_CNN_V1_MODEL_PATH,
    NEUTRAL_AUDIO_DISPLAY_LABEL,
    SAMPLE_RATE,
    AudioFileInfo,
    AudioSegment,
    CremaDSpectrogramDataset,
    SimpleAudioCNN,
    build_metrics,
    build_segments,
    discover_audio_files,
    evaluate_model,
    get_display_label,
    get_neutral_category,
    predict_segments,
    split_file_ids,
    train_one_epoch,
)

DEFAULT_TESS_ROOT = PROJECT_ROOT / "datasets" / "tess"
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "ml" / "audio" / "models" / "audio_combined_dataset_evaluation.json"
)
DEFAULT_BEST_MODEL_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_best_model.pth"
DEFAULT_COMBINED_MODEL_PATH = (
    PROJECT_ROOT / "ml" / "audio" / "models" / "audio_combined_dataset_model.pth"
)
DEFAULT_TESS_MODEL_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_tess_cnn_model.pth"
DEFAULT_SPLIT_METADATA_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_split_metadata.json"
DEFAULT_PREDICTION_RECORDS_PATH = PROJECT_ROOT / "ml" / "audio" / "models" / "audio_prediction_records.json"
CREMAD_BASELINE_F1 = 0.5735

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
TESS_LABEL_MAP = {
    "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happiness",
    "neutral": "neutral",
    "sad": "sadness",
    "ps": "surprise",
    "pleasant_surprise": "surprise",
    "pleasant_surprised": "surprise",
}


@dataclass(frozen=True)
class TessFileMetadata:
    """Extra TESS metadata kept for documentation and auditing."""

    file_id: str
    source_dataset: str
    actor_id: str
    word: str
    label: str
    path: str


def require_torch() -> None:
    """Raise a helpful error when PyTorch is not installed."""
    if TORCH_IMPORT_ERROR is not None:
        raise ImportError("PyTorch is required for the combined audio experiment.") from TORCH_IMPORT_ERROR


def normalize_tess_label(folder_label: str) -> str | None:
    """Normalize a TESS folder label to the internal training label set."""
    text = folder_label.strip().lower().replace("-", "_")
    return TESS_LABEL_MAP.get(text)


def parse_tess_file(audio_path: Path) -> tuple[AudioFileInfo, TessFileMetadata] | None:
    """Parse TESS paths like datasets/tess/OAF_angry/OAF_back_angry.wav."""
    folder = audio_path.parent.name
    if "_" not in folder:
        return None
    actor_id, folder_label = folder.split("_", 1)
    actor_id = actor_id.upper()
    label = normalize_tess_label(folder_label)
    if label is None:
        return None

    stem_parts = audio_path.stem.split("_")
    word = ""
    if len(stem_parts) >= 3:
        word = "_".join(stem_parts[1:-1])
    elif len(stem_parts) >= 2:
        word = stem_parts[1]

    file_id = f"TESS_{audio_path.parent.name}_{audio_path.stem}"
    file_info = AudioFileInfo(
        file_id=file_id,
        path=audio_path,
        label=label,
    )
    metadata = TessFileMetadata(
        file_id=file_id,
        source_dataset="TESS",
        actor_id=actor_id,
        word=word,
        label=label,
        path=str(audio_path),
    )
    return file_info, metadata


def discover_tess_files(
    tess_root: Path,
    label_mode: str,
) -> tuple[list[AudioFileInfo], list[TessFileMetadata], dict[str, Any]]:
    """Find and parse TESS files, optionally excluding surprise for 6-class mode."""
    files: list[AudioFileInfo] = []
    metadata_rows: list[TessFileMetadata] = []
    skipped_surprise = 0
    skipped_unreadable_name = 0

    for audio_path in sorted(tess_root.rglob("*")):
        if not audio_path.is_file() or audio_path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        parsed = parse_tess_file(audio_path)
        if parsed is None:
            skipped_unreadable_name += 1
            continue
        file_info, metadata = parsed
        if label_mode == "6class" and file_info.label == "surprise":
            skipped_surprise += 1
            continue
        files.append(file_info)
        metadata_rows.append(metadata)

    summary = {
        "source_dataset": "TESS",
        "root": str(tess_root),
        "files_loaded": len(files),
        "skipped_surprise_for_6class": skipped_surprise,
        "skipped_unparsed_names": skipped_unreadable_name,
        "actor_distribution": dict(Counter(row.actor_id for row in metadata_rows)),
        "class_distribution": dict(Counter(file_info.label for file_info in files)),
    }
    return files, metadata_rows, summary


def prefix_cremad_file_ids(files: list[AudioFileInfo]) -> list[AudioFileInfo]:
    """Prefix CREMA-D file IDs so they cannot collide with another dataset."""
    return [
        AudioFileInfo(
            file_id=f"CREMAD_{file_info.file_id}",
            path=file_info.path,
            label=file_info.label,
        )
        for file_info in files
    ]


def filter_files_for_label_mode(files: list[AudioFileInfo], label_mode: str) -> list[AudioFileInfo]:
    """Keep files compatible with the selected class mode."""
    if label_mode == "7class":
        return files
    return [file_info for file_info in files if file_info.label != "surprise"]


def make_loader(
    segments: list[AudioSegment],
    label_encoder: LabelEncoder,
    args: argparse.Namespace,
    target_frames: int,
    shuffle: bool,
) -> Any:
    """Create a log-mel dataset/data loader with the CNN v1 preprocessing."""
    if DataLoader is object:
        raise RuntimeError("PyTorch DataLoader is unavailable.")
    dataset = CremaDSpectrogramDataset(
        segments=segments,
        label_encoder=label_encoder,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        segment_seconds=args.segment_seconds,
        target_frames=target_frames,
        preload=not args.no_preload_spectrograms,
        augment=False,
    )
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle)


def safe_class_weights_from_segments(
    segments: list[AudioSegment],
    label_encoder: LabelEncoder,
    device: Any,
) -> Any:
    """Build balanced class weights while tolerating absent classes in small runs."""
    if torch is None:
        raise RuntimeError("PyTorch is unavailable.")
    labels = [segment.label for segment in segments]
    counts = Counter(labels)
    total = sum(counts.values())
    class_count = len(label_encoder.classes_)
    weights = []
    for label in label_encoder.classes_:
        label_count = counts.get(str(label), 0)
        if label_count == 0:
            weights.append(0.0)
        else:
            weights.append(total / (class_count * label_count))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def save_cnn_checkpoint(
    model: Any,
    label_encoder: LabelEncoder,
    args: argparse.Namespace,
    target_frames: int,
    model_path: Path,
    experiment_name: str,
) -> None:
    """Save a CNN v1-compatible checkpoint with neutral-label metadata."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    classes = label_encoder.classes_.tolist()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "sample_rate": args.sample_rate,
            "n_mels": args.n_mels,
            "segment_seconds": args.segment_seconds,
            "target_frames": target_frames,
            "label_to_category": {label: get_neutral_category(label) for label in classes},
            "label_to_display_label": {label: get_display_label(label) for label in classes},
            "neutral_display_label": NEUTRAL_AUDIO_DISPLAY_LABEL,
            "model_type": "cnn_log_mel_combined_dataset",
            "uses_conv_dropout": True,
            "default_aggregation": "average_probability",
            "experiment_name": experiment_name,
        },
        model_path,
    )


def dataset_source_for_file(file_id: str) -> str:
    """Infer dataset source from the prefixed file ID."""
    if file_id.startswith("TESS_"):
        return "TESS"
    if file_id.startswith("CREMAD_"):
        return "CREMA-D"
    return "unknown"


def source_map_for_files(files: list[AudioFileInfo]) -> dict[str, str]:
    """Build a source-dataset map for file IDs."""
    return {file_info.file_id: dataset_source_for_file(file_info.file_id) for file_info in files}


def build_file_prediction_records(
    model: Any,
    data_loader: Any,
    segments: list[AudioSegment],
    label_encoder: LabelEncoder,
    device: Any,
    model_name: str,
    split_name: str,
    dataset_source_by_file: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build file-level prediction records using average segment probabilities."""
    _, _, segment_probabilities = predict_segments(model, data_loader, device)
    probabilities_by_file: dict[str, list[np.ndarray]] = {}
    truth_by_file: dict[str, str] = {}
    for segment, probabilities in zip(segments, segment_probabilities):
        probabilities_by_file.setdefault(segment.file_id, []).append(probabilities)
        truth_by_file[segment.file_id] = segment.label

    records: list[dict[str, Any]] = []
    class_names = label_encoder.classes_.tolist()
    for file_id in sorted(probabilities_by_file):
        average_probabilities = np.mean(probabilities_by_file[file_id], axis=0)
        predicted_index = int(np.argmax(average_probabilities))
        predicted_label = str(class_names[predicted_index])
        true_label = str(truth_by_file[file_id])
        records.append(
            {
                "sample_id": file_id,
                "file_id": file_id,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "predicted_probability": float(average_probabilities[predicted_index]),
                "probability_vector": {
                    str(label): float(probability)
                    for label, probability in zip(class_names, average_probabilities)
                },
                "model_name": model_name,
                "split_name": split_name,
                "dataset_source": (
                    dataset_source_by_file.get(file_id, "unknown")
                    if dataset_source_by_file is not None
                    else dataset_source_for_file(file_id)
                ),
            }
        )
    return records


def train_cnn_experiment(
    experiment_name: str,
    train_files: list[AudioFileInfo],
    test_sets: dict[str, list[AudioFileInfo]],
    label_encoder: LabelEncoder,
    args: argparse.Namespace,
    device: Any,
    save_model_path: Path | None = None,
    dataset_source_by_file: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Train one CNN v1 model and evaluate it on one or more file-level test sets."""
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is unavailable.")
    target_frames = int(np.ceil(args.segment_seconds * args.sample_rate / 512.0)) + 1
    train_segments = build_segments(train_files, args.segment_seconds, args.stride_seconds)
    if not train_segments:
        raise RuntimeError(f"{experiment_name}: no train segments were created.")

    train_loader = make_loader(
        segments=train_segments,
        label_encoder=label_encoder,
        args=args,
        target_frames=target_frames,
        shuffle=True,
    )
    model = SimpleAudioCNN(num_classes=len(label_encoder.classes_), use_conv_dropout=True).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=safe_class_weights_from_segments(train_segments, label_encoder, device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_state = copy.deepcopy(model.state_dict())
    training_history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        training_history.append({"epoch": epoch, "train_loss": float(train_loss)})
        print(f"{experiment_name} epoch {epoch}/{args.epochs} - loss={train_loss:.4f}")
        best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)

    evaluations: dict[str, Any] = {}
    for test_name, test_files in test_sets.items():
        test_segments = build_segments(test_files, args.segment_seconds, args.stride_seconds)
        if not test_segments:
            evaluations[test_name] = {"error": "No test segments were created."}
            continue
        test_loader = make_loader(
            segments=test_segments,
            label_encoder=label_encoder,
            args=args,
            target_frames=target_frames,
            shuffle=False,
        )
        segment_metrics, majority_metrics, average_metrics = evaluate_model(
            model=model,
            data_loader=test_loader,
            segments=test_segments,
            label_encoder=label_encoder,
            device=device,
        )
        evaluations[test_name] = {
            "files": len(test_files),
            "segments": len(test_segments),
            "segment_level_metrics": segment_metrics,
            "file_majority_vote_metrics": majority_metrics,
            "file_average_probability_metrics": average_metrics,
            "prediction_records": build_file_prediction_records(
                model=model,
                data_loader=test_loader,
                segments=test_segments,
                label_encoder=label_encoder,
                device=device,
                model_name=experiment_name,
                split_name=test_name,
                dataset_source_by_file=dataset_source_by_file,
            ),
        }

    if save_model_path is not None:
        save_cnn_checkpoint(
            model=model,
            label_encoder=label_encoder,
            args=args,
            target_frames=target_frames,
            model_path=save_model_path,
            experiment_name=experiment_name,
        )

    return {
        "experiment_name": experiment_name,
        "train_files": len(train_files),
        "train_segments": len(train_segments),
        "epochs": args.epochs,
        "training_history": training_history,
        "evaluations": evaluations,
    }


def load_existing_cremad_baseline(evaluation_path: Path) -> dict[str, Any] | None:
    """Load the existing CREMA-D CNN v1 evaluation as the baseline."""
    if not evaluation_path.exists():
        return None
    payload = json.loads(evaluation_path.read_text(encoding="utf-8"))
    return {
        "source": str(evaluation_path),
        "train_files": payload.get("train_files"),
        "test_files": payload.get("test_files"),
        "train_segments": payload.get("train_segments"),
        "test_segments": payload.get("test_segments"),
        "segment_level_metrics": payload.get("segment_level_metrics"),
        "file_majority_vote_metrics": payload.get("file_majority_vote_metrics"),
        "file_average_probability_metrics": payload.get("file_average_probability_metrics"),
    }


def metric_f1(metrics_payload: dict[str, Any] | None, metric_key: str) -> float | None:
    """Read weighted F1 from a nested evaluation payload."""
    if not metrics_payload:
        return None
    metrics = metrics_payload.get(metric_key)
    if not metrics:
        return None
    value = metrics.get("f1_weighted")
    return None if value is None else float(value)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train CNN v1 audio experiments for CREMA-D, TESS, and combined data."
    )
    parser.add_argument("--cremad-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--tess-root", type=Path, default=DEFAULT_TESS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--combined-model-output", type=Path, default=DEFAULT_COMBINED_MODEL_PATH)
    parser.add_argument("--tess-model-output", type=Path, default=DEFAULT_TESS_MODEL_PATH)
    parser.add_argument("--best-model-output", type=Path, default=DEFAULT_BEST_MODEL_PATH)
    parser.add_argument("--split-metadata-output", type=Path, default=DEFAULT_SPLIT_METADATA_PATH)
    parser.add_argument("--prediction-records-output", type=Path, default=DEFAULT_PREDICTION_RECORDS_PATH)
    parser.add_argument("--cremad-baseline-evaluation", type=Path, default=DEFAULT_CNN_V1_EVALUATION_PATH)
    parser.add_argument("--cremad-baseline-model", type=Path, default=DEFAULT_CNN_V1_MODEL_PATH)
    parser.add_argument("--label-mode", choices=["6class", "7class"], default="6class")
    parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE)
    parser.add_argument("--n-mels", type=int, default=64)
    parser.add_argument("--segment-seconds", type=float, default=2.0)
    parser.add_argument("--stride-seconds", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-cremad-files", type=int, default=None)
    parser.add_argument("--max-tess-files", type=int, default=None)
    parser.add_argument("--no-preload-spectrograms", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run the combined dataset experiment and save a thesis-friendly JSON summary."""
    args = parse_args()
    require_torch()
    if torch is None:
        raise RuntimeError("PyTorch is unavailable.")
    torch.manual_seed(args.random_state)
    np.random.seed(args.random_state)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )
    if str(device) == "auto":
        device = torch.device("cpu")

    if not args.cremad_root.exists():
        raise FileNotFoundError(f"CREMA-D folder not found: {args.cremad_root}")
    if not args.tess_root.exists():
        raise FileNotFoundError(f"TESS folder not found: {args.tess_root}")

    cremad_files = prefix_cremad_file_ids(discover_audio_files(args.cremad_root))
    cremad_files = filter_files_for_label_mode(cremad_files, args.label_mode)
    tess_files, tess_metadata, tess_summary = discover_tess_files(
        tess_root=args.tess_root,
        label_mode=args.label_mode,
    )
    if args.max_cremad_files is not None:
        cremad_files = cremad_files[: args.max_cremad_files]
    if args.max_tess_files is not None:
        tess_files = tess_files[: args.max_tess_files]
        tess_metadata = tess_metadata[: args.max_tess_files]
    if not cremad_files:
        raise RuntimeError("No CREMA-D files were loaded.")
    if not tess_files:
        raise RuntimeError("No TESS files were loaded.")

    all_files = cremad_files + tess_files
    dataset_source_by_file = source_map_for_files(all_files)
    all_labels = sorted({file_info.label for file_info in cremad_files + tess_files})
    label_encoder = LabelEncoder()
    label_encoder.fit(all_labels)

    cremad_train_ids, cremad_test_ids, cremad_stratified = split_file_ids(
        files=cremad_files,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    tess_train_ids, tess_test_ids, tess_stratified = split_file_ids(
        files=tess_files,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    cremad_train_files = [file_info for file_info in cremad_files if file_info.file_id in cremad_train_ids]
    cremad_test_files = [file_info for file_info in cremad_files if file_info.file_id in cremad_test_ids]
    tess_train_files = [file_info for file_info in tess_files if file_info.file_id in tess_train_ids]
    tess_test_files = [file_info for file_info in tess_files if file_info.file_id in tess_test_ids]

    print(
        f"Loaded {len(cremad_files)} CREMA-D files and {len(tess_files)} TESS files "
        f"for {args.label_mode}."
    )

    tess_experiment = train_cnn_experiment(
        experiment_name="tess_only",
        train_files=tess_train_files,
        test_sets={"tess_test": tess_test_files},
        label_encoder=label_encoder,
        args=args,
        device=device,
        save_model_path=args.tess_model_output,
        dataset_source_by_file=dataset_source_by_file,
    )

    combined_train_files = cremad_train_files + tess_train_files
    combined_mixed_test_files = cremad_test_files + tess_test_files
    combined_experiment = train_cnn_experiment(
        experiment_name="cremad_tess_combined",
        train_files=combined_train_files,
        test_sets={
            "mixed_test": combined_mixed_test_files,
            "cremad_heldout_test": cremad_test_files,
            "tess_heldout_test": tess_test_files,
        },
        label_encoder=label_encoder,
        args=args,
        device=device,
        save_model_path=args.combined_model_output,
        dataset_source_by_file=dataset_source_by_file,
    )

    cremad_baseline = load_existing_cremad_baseline(args.cremad_baseline_evaluation)
    baseline_f1 = metric_f1(cremad_baseline, "file_majority_vote_metrics")
    if baseline_f1 is None:
        baseline_f1 = CREMAD_BASELINE_F1

    combined_cremad_eval = combined_experiment["evaluations"]["cremad_heldout_test"]
    combined_cremad_f1 = metric_f1(combined_cremad_eval, "file_average_probability_metrics")
    if combined_cremad_f1 is None:
        combined_cremad_f1 = metric_f1(combined_cremad_eval, "file_majority_vote_metrics")

    best_model_decision = {
        "baseline_cremad_cnn_v1_f1": baseline_f1,
        "combined_cremad_heldout_f1": combined_cremad_f1,
        "combined_improved_over_cremad_v1": bool(
            combined_cremad_f1 is not None and combined_cremad_f1 > baseline_f1
        ),
        "best_model_path_written": None,
        "final_model_selection": "cnn_v1_cremad_only",
    }
    if combined_cremad_f1 is not None and combined_cremad_f1 > baseline_f1:
        args.best_model_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.combined_model_output, args.best_model_output)
        best_model_decision["best_model_path_written"] = str(args.best_model_output)
        best_model_decision["final_model_selection"] = "combined_cremad_tess_cnn"

    evaluation = {
        "experiment": "combined_cremad_tess_audio_dataset",
        "label_mode": args.label_mode,
        "sample_rate": args.sample_rate,
        "n_mels": args.n_mels,
        "segment_seconds": args.segment_seconds,
        "stride_seconds": args.stride_seconds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "device": str(device),
        "dataset_summary": {
            "cremad": {
                "source_dataset": "CREMA-D",
                "root": str(args.cremad_root),
                "files_loaded": len(cremad_files),
                "class_distribution": dict(Counter(file_info.label for file_info in cremad_files)),
                "train_files": len(cremad_train_files),
                "test_files": len(cremad_test_files),
                "used_stratified_split": cremad_stratified,
            },
            "tess": tess_summary
            | {
                "train_files": len(tess_train_files),
                "test_files": len(tess_test_files),
                "used_stratified_split": tess_stratified,
                "metadata_fields": ["source_dataset", "actor_id", "word"],
                "metadata_preview": [row.__dict__ for row in tess_metadata[:5]],
                "metadata_rows": [row.__dict__ for row in tess_metadata],
            },
            "combined": {
                "train_files": len(combined_train_files),
                "mixed_test_files": len(combined_mixed_test_files),
                "cremad_heldout_test_files": len(cremad_test_files),
                "tess_heldout_test_files": len(tess_test_files),
            },
        },
        "cremad_only_baseline": cremad_baseline,
        "tess_only": tess_experiment,
        "combined": combined_experiment,
        "best_model_decision": best_model_decision,
        "neutral_output_note": (
            "Internal dataset labels are training targets. User-facing outputs "
            "must use display_label, neutral_vocal_indicator, confidence, and "
            "vocal_response_category."
        ),
        "dataset_interpretation_note": (
            "TESS is cleaner but much less diverse than CREMA-D. TESS-only or "
            "mixed-split gains should not automatically replace CREMA-D-held-out "
            "performance as the main selection criterion."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    split_metadata = {
        "model_name": "combined_cremad_tess_cnn",
        "split_level": "file",
        "train_file_ids": sorted(file_info.file_id for file_info in combined_train_files),
        "validation_file_ids": [],
        "test_file_ids": sorted(file_info.file_id for file_info in combined_mixed_test_files),
        "splits": {
            "cremad": {
                "train_file_ids": sorted(file_info.file_id for file_info in cremad_train_files),
                "test_file_ids": sorted(file_info.file_id for file_info in cremad_test_files),
            },
            "tess": {
                "train_file_ids": sorted(file_info.file_id for file_info in tess_train_files),
                "test_file_ids": sorted(file_info.file_id for file_info in tess_test_files),
            },
        },
        "dataset_source_by_file": dataset_source_by_file,
        "label_distribution": dict(Counter(file_info.label for file_info in all_files)),
        "note": "Segments inherit file_id. Leakage check must verify file_id overlap, not segment row overlap.",
    }
    args.split_metadata_output.parent.mkdir(parents=True, exist_ok=True)
    args.split_metadata_output.write_text(json.dumps(split_metadata, indent=2), encoding="utf-8")

    selected_records = combined_experiment["evaluations"]["mixed_test"].get(
        "prediction_records",
        [],
    )
    args.prediction_records_output.parent.mkdir(parents=True, exist_ok=True)
    args.prediction_records_output.write_text(
        json.dumps(selected_records, indent=2),
        encoding="utf-8",
    )

    print("\nSaved combined dataset evaluation:")
    print(args.output)
    print("\nFinal model decision:")
    print(json.dumps(best_model_decision, indent=2))


if __name__ == "__main__":
    main()
