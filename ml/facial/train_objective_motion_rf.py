"""Train emotion/objective CASME2 motion-feature Random Forest models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEATURES = PROJECT_ROOT / "ml" / "facial" / "features" / "casme2_objective_motion_features.csv"
MODEL_DIR = PROJECT_ROOT / "ml" / "facial" / "models"
BEST_MODEL_PATH = MODEL_DIR / "facial_best_type_rf_model.pkl"
SEQUENCE_V2_EVALUATION_PATH = MODEL_DIR / "facial_rf_evaluation_v2.json"
NEUTRAL_DISPLAY_LABEL = "facial movement signal"

METADATA_COLUMNS = {
    "subject",
    "sequence_id",
    "emotion_label",
    "objective_label",
    "grouped_objective_label",
    "onset_frame",
    "apex_frame",
    "offset_frame",
    "action_units",
    "source_path",
}

OBJECTIVE_GROUP_MAP = {
    "objective_1": "objective_1",
    "objective_2": "objective_2",
    "objective_3": "objective_3",
    "objective_4": "objective_4",
    "objective_5": "objective_5",
    # Objective class 6 has only one CASME2 sample, so it is grouped with the
    # broad mixed/other objective class for train/test stability.
    "objective_6": "objective_7_mixed_or_rare",
    "objective_7": "objective_7_mixed_or_rare",
}


def grouped_objective_label(label: str) -> str:
    """Map rare objective labels into a defensible grouped objective label."""
    return OBJECTIVE_GROUP_MAP.get(str(label).strip().lower(), "objective_unknown")


def response_category(label_mode: str, internal_label: str) -> str:
    """Convert internal model labels into coarse review-support categories."""
    if label_mode == "emotion":
        if internal_label == "happiness":
            return "positive"
        if internal_label in {"disgust", "fear", "sadness"}:
            return "negative"
        return internal_label
    if label_mode == "objective":
        return internal_label
    if label_mode == "grouped_objective":
        return internal_label
    return "facial_response_signal"


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Use numeric feature columns and ignore metadata labels."""
    feature_columns: list[str] = []
    for column in df.columns:
        if column in METADATA_COLUMNS:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        if numeric.notna().any():
            feature_columns.append(column)
    return feature_columns


def load_data(features_path: Path, label_mode: str) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load features and select the requested label mode."""
    if not features_path.exists():
        raise FileNotFoundError(f"Feature CSV not found: {features_path}")

    df = pd.read_csv(features_path)
    if label_mode == "emotion":
        label_column = "emotion_label"
    elif label_mode == "objective":
        label_column = "objective_label"
    elif label_mode == "grouped_objective":
        df["grouped_objective_label"] = df["objective_label"].map(grouped_objective_label)
        label_column = "grouped_objective_label"
    else:
        raise ValueError(f"Unknown label mode: {label_mode}")

    if label_column not in df.columns:
        raise ValueError(f"Missing label column: {label_column}")

    labels = df[label_column].fillna("unknown").astype(str).str.strip().str.lower()
    df = df[(labels != "unknown") & (labels != "objective_unknown")].copy()
    labels = labels.loc[df.index]

    feature_columns = select_feature_columns(df)
    X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    valid_rows = X.notna().all(axis=1)
    X = X[valid_rows]
    y = labels.loc[valid_rows]

    if X.empty:
        raise ValueError(f"No usable rows for label mode: {label_mode}")
    return X, y, feature_columns


def can_stratify(y: pd.Series, test_size: float) -> bool:
    """Check whether stratification is possible for the current label counts."""
    counts = y.value_counts()
    estimated_test_rows = max(1, int(round(len(y) * test_size)))
    return counts.min() >= 2 and estimated_test_rows >= counts.size


def train_mode(
    features_path: Path,
    label_mode: str,
    test_size: float,
    random_state: int,
) -> tuple[dict, pd.DataFrame, dict]:
    """Train one label mode and return evaluation, confusion matrix, and bundle."""
    X, y, feature_columns = load_data(features_path, label_mode)

    print(f"\nClass distribution for {label_mode}:")
    print(y.value_counts().sort_index().to_string())

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    stratify = y_encoded if can_stratify(y, test_size) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    model = RandomForestClassifier(
        n_estimators=500,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    labels = list(range(len(encoder.classes_)))
    class_names = encoder.inverse_transform(labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )
    confusion = confusion_matrix(y_test, predictions, labels=labels)
    confusion_df = pd.DataFrame(
        confusion,
        index=[f"actual_{label}" for label in class_names],
        columns=[f"predicted_{label}" for label in class_names],
    )

    evaluation = {
        "label_mode": label_mode,
        "accuracy": accuracy_score(y_test, predictions),
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "class_weight": "balanced",
        "used_stratified_split": stratify is not None,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_columns": feature_columns,
        "classes": class_names.tolist(),
        "class_distribution": {
            label: int(count) for label, count in y.value_counts().sort_index().items()
        },
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=labels,
            target_names=class_names,
            zero_division=0,
            output_dict=True,
        ),
    }
    bundle = {
        "model": model,
        "label_encoder": encoder,
        "feature_columns": feature_columns,
        "label_mode": label_mode,
        "neutral_display_label": NEUTRAL_DISPLAY_LABEL,
        "response_category_strategy": "coarse review-support category",
    }
    return evaluation, confusion_df, bundle


def save_artifacts(label_mode: str, evaluation: dict, confusion_df: pd.DataFrame, bundle: dict) -> Path:
    """Save artifacts for one label mode."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{label_mode}_motion_rf_model.pkl"
    evaluation_path = MODEL_DIR / f"{label_mode}_motion_evaluation.json"
    confusion_path = MODEL_DIR / f"{label_mode}_motion_confusion_matrix.csv"

    joblib.dump(bundle, model_path)
    evaluation_path.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    confusion_df.to_csv(confusion_path)
    return model_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train emotion/objective CASME2 apex-motion RF models."
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def load_sequence_v2_f1() -> float | None:
    """Load the previous sequence-level v2 weighted F1 if it exists."""
    if not SEQUENCE_V2_EVALUATION_PATH.exists():
        return None
    payload = json.loads(SEQUENCE_V2_EVALUATION_PATH.read_text(encoding="utf-8"))
    return payload.get("f1_weighted")


def main() -> None:
    args = parse_args()
    modes = ["emotion", "objective", "grouped_objective"]
    results: dict[str, dict] = {}
    bundles: dict[str, dict] = {}

    for mode in modes:
        evaluation, confusion_df, bundle = train_mode(args.features, mode, args.test_size, args.random_state)
        save_artifacts(mode, evaluation, confusion_df, bundle)
        results[mode] = evaluation
        bundles[mode] = bundle
        print(
            f"{mode} -> accuracy={evaluation['accuracy']:.4f}, "
            f"weighted_f1={evaluation['f1_weighted']:.4f}"
        )

    best_mode = max(results, key=lambda mode: results[mode]["f1_weighted"])
    joblib.dump(bundles[best_mode], BEST_MODEL_PATH)
    sequence_v2_f1 = load_sequence_v2_f1()

    comparison = {
        "best_mode": best_mode,
        "best_model_path": str(BEST_MODEL_PATH),
        "sequence_level_v2_f1_weighted": sequence_v2_f1,
        "results": {
            mode: {
                "accuracy": result["accuracy"],
                "precision_weighted": result["precision_weighted"],
                "recall_weighted": result["recall_weighted"],
                "f1_weighted": result["f1_weighted"],
            }
            for mode, result in results.items()
        },
        "recommendation": (
            f"Use {best_mode} only as an internal model label mode. The UI must "
            "continue to show neutral facial movement wording."
        ),
    }
    comparison_path = MODEL_DIR / "objective_motion_model_comparison.json"
    comparison_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    print("\nComparison:")
    print(json.dumps(comparison["results"], indent=2))
    print(f"\nBest mode: {best_mode}")
    print(f"Saved best model to: {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
