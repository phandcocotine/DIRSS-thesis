"""Predict a facial model label from one row of extracted feature values.

This helper returns both:
- internal_label: the model's dataset/training label
- display_label: a neutral UI-safe phrase

The UI should use display_label, not internal_label.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "ml" / "facial" / "models" / "facial_optimized_rf_model.pkl"
FALLBACK_MODEL_PATH = PROJECT_ROOT / "ml" / "facial" / "models" / "facial_best_type_rf_model.pkl"
LEGACY_FALLBACK_MODEL_PATH = PROJECT_ROOT / "ml" / "facial" / "models" / "facial_rf_model.pkl"


def load_model_bundle(model_path: Path) -> dict[str, Any]:
    """Load the trained Random Forest bundle saved by train_facial_rf.py."""
    if model_path == DEFAULT_MODEL_PATH and not model_path.exists() and FALLBACK_MODEL_PATH.exists():
        model_path = FALLBACK_MODEL_PATH
    if model_path == DEFAULT_MODEL_PATH and not model_path.exists() and LEGACY_FALLBACK_MODEL_PATH.exists():
        model_path = LEGACY_FALLBACK_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return joblib.load(model_path)


def map_response_category(label_mode: str, internal_label: str) -> str:
    """Return a coarse review-support category without UI emotion claims."""
    normalized = str(internal_label).strip().lower()
    if label_mode == "emotion":
        if normalized == "happiness":
            return "positive"
        if normalized in {"disgust", "fear", "sadness"}:
            return "negative"
        return normalized
    return normalized or "facial_response_signal"


def predict_from_features(model_path: Path, feature_values: dict[str, float]) -> dict[str, Any]:
    """Return internal label, neutral display label, and confidence."""
    bundle = load_model_bundle(model_path)
    model = bundle["model"]
    label_encoder = bundle["label_encoder"]
    feature_columns = bundle["feature_columns"]
    neutral_display_label = bundle.get("neutral_display_label", "facial movement signal")
    label_mode = bundle.get("label_mode", "sequence")

    missing_features = [
        feature_name for feature_name in feature_columns if feature_name not in feature_values
    ]
    if missing_features:
        raise ValueError(f"Missing feature values: {missing_features}")

    row = pd.DataFrame(
        [[float(feature_values[feature_name]) for feature_name in feature_columns]],
        columns=feature_columns,
    )
    predicted_class = model.predict(row)[0]
    probabilities = model.predict_proba(row)[0]
    internal_label = label_encoder.inverse_transform([predicted_class])[0]
    confidence = float(max(probabilities))

    return {
        "internal_label": internal_label,
        "predicted_class_index": int(predicted_class),
        "display_label": neutral_display_label,
        "confidence": confidence,
        "facial_response_category": map_response_category(label_mode, internal_label),
        "label_mode": label_mode,
        "usage_note": (
            "Use display_label in the UI. internal_label and "
            "facial_response_category are review-support model outputs only."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict a facial event label from extracted feature values."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--features-json",
        help=(
            "JSON string or path to a JSON file containing feature_name:value pairs. "
            "Recommended for v2 models with many feature columns."
        ),
    )
    parser.add_argument("--average-landmark-displacement", type=float)
    parser.add_argument("--max-landmark-displacement", type=float)
    parser.add_argument("--displacement-std", type=float)
    parser.add_argument("--eyebrow-roi-movement", type=float)
    parser.add_argument("--eye-roi-movement", type=float)
    parser.add_argument("--mouth-roi-movement", type=float)
    parser.add_argument("--frame-count", type=float)
    return parser.parse_args()


def load_feature_values_from_json(value: str) -> dict[str, float]:
    """Load feature values from either a JSON string or a JSON file path."""
    possible_path = Path(value)
    try:
        is_file_path = possible_path.exists()
    except OSError:
        is_file_path = False

    if is_file_path:
        raw_text = possible_path.read_text(encoding="utf-8")
    else:
        raw_text = value
    parsed = json.loads(raw_text)
    return {feature_name: float(feature_value) for feature_name, feature_value in parsed.items()}


def main() -> None:
    args = parse_args()
    if args.features_json:
        feature_values = load_feature_values_from_json(args.features_json)
    else:
        feature_values = {
            "average_landmark_displacement": args.average_landmark_displacement,
            "max_landmark_displacement": args.max_landmark_displacement,
            "displacement_std": args.displacement_std,
            "eyebrow_roi_movement": args.eyebrow_roi_movement,
            "eye_roi_movement": args.eye_roi_movement,
            "mouth_roi_movement": args.mouth_roi_movement,
            "frame_count": args.frame_count,
        }
        feature_values = {
            feature_name: feature_value
            for feature_name, feature_value in feature_values.items()
            if feature_value is not None
        }

    prediction = predict_from_features(
        model_path=args.model,
        feature_values=feature_values,
    )
    print(json.dumps(prediction, indent=2))


if __name__ == "__main__":
    main()
