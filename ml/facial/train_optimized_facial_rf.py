"""Final optimization pass for the explainable CASME2 facial Random Forest.

The script trains an objective-label model using all apex/flow/normalized
features, ranks feature importance, then retrains with the top N features.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.facial.train_objective_motion_rf import (
    METADATA_COLUMNS,
    NEUTRAL_DISPLAY_LABEL,
    grouped_objective_label,
)


DEFAULT_FEATURES = PROJECT_ROOT / "ml" / "facial" / "features" / "casme2_objective_motion_features.csv"
MODEL_DIR = PROJECT_ROOT / "ml" / "facial" / "models"
def select_numeric_features(df: pd.DataFrame) -> list[str]:
    """Use numeric model features while excluding metadata and labels."""
    feature_columns: list[str] = []
    for column in df.columns:
        if column in METADATA_COLUMNS:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        if numeric.notna().any():
            feature_columns.append(column)
    return feature_columns


def load_data(features_path: Path, label_mode: str) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Load the motion feature CSV and choose the label mode."""
    if not features_path.exists():
        raise FileNotFoundError(f"Feature CSV not found: {features_path}")

    df = pd.read_csv(features_path)
    if "sequence_id" not in df.columns:
        raise ValueError("Feature CSV is missing required column: sequence_id")
    if label_mode == "objective":
        label_column = "objective_label"
    elif label_mode == "grouped_objective":
        df["grouped_objective_label"] = df["objective_label"].map(grouped_objective_label)
        label_column = "grouped_objective_label"
    elif label_mode == "emotion":
        label_column = "emotion_label"
    else:
        raise ValueError(f"Unsupported label mode: {label_mode}")

    y = df[label_column].fillna("unknown").astype(str).str.strip().str.lower()
    df = df[(y != "unknown") & (y != "objective_unknown")].copy()
    y = y.loc[df.index]

    feature_columns = select_numeric_features(df)
    X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    valid_rows = X.notna().all(axis=1)
    X = X[valid_rows]
    y = y.loc[valid_rows]
    sequence_ids = df.loc[valid_rows, "sequence_id"].astype(str)
    if X.empty:
        raise ValueError("No usable feature rows found.")
    return X, y, sequence_ids, feature_columns


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    label_encoder: LabelEncoder,
    random_state: int,
) -> tuple[RandomForestClassifier, dict[str, Any], pd.DataFrame]:
    """Train one RF model and return metrics."""
    model = RandomForestClassifier(
        n_estimators=600,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    labels = list(range(len(label_encoder.classes_)))
    class_names = label_encoder.inverse_transform(labels)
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
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=labels,
            target_names=class_names,
            zero_division=0,
            output_dict=True,
        ),
    }
    return model, metrics, confusion_df


def can_stratify(y: pd.Series, test_size: float) -> bool:
    """Check whether stratified split is possible."""
    counts = y.value_counts()
    return counts.min() >= 2 and int(round(len(y) * test_size)) >= counts.size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train optimized RF with feature importance selection."
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR,
                        help="Directory for model and evaluation outputs")
    parser.add_argument("--label-mode", choices=["objective", "grouped_objective", "emotion"], default="objective")
    parser.add_argument("--top-n-features", type=int, default=15)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    optimized_model_path = output_dir / "facial_optimized_rf_model.pkl"
    feature_importance_path = output_dir / "facial_feature_importance.csv"
    selected_features_path = output_dir / "facial_selected_features.json"

    X, y, sequence_ids, feature_columns = load_data(args.features, args.label_mode)
    print("Class distribution:")
    print(y.value_counts().sort_index().to_string())
    print(f"\nCandidate numeric features: {len(feature_columns)}")

    label_encoder = LabelEncoder()
    y_encoded = pd.Series(label_encoder.fit_transform(y), index=y.index)
    stratify = y_encoded if can_stratify(y, args.test_size) else None
    X_train, X_test, y_train, y_test, sequence_train, sequence_test = train_test_split(
        X,
        y_encoded,
        sequence_ids,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=stratify,
    )

    full_model, full_metrics, _ = train_and_evaluate(
        X_train,
        X_test,
        y_train,
        y_test,
        label_encoder,
        args.random_state,
    )
    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": full_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(feature_importance_path, index=False)

    selected_features = importance_df.head(args.top_n_features)["feature"].tolist()
    selected_model, selected_metrics, selected_confusion = train_and_evaluate(
        X_train[selected_features],
        X_test[selected_features],
        y_train,
        y_test,
        label_encoder,
        args.random_state,
    )

    selected_is_better = selected_metrics["f1_weighted"] >= full_metrics["f1_weighted"]
    final_model = selected_model if selected_is_better else full_model
    final_features = selected_features if selected_is_better else feature_columns
    final_metrics = selected_metrics if selected_is_better else full_metrics
    final_confusion = selected_confusion

    bundle = {
        "model": final_model,
        "label_encoder": label_encoder,
        "feature_columns": final_features,
        "label_mode": args.label_mode,
        "neutral_display_label": NEUTRAL_DISPLAY_LABEL,
        "model_family": "optimized_feature_selection_random_forest",
    }
    joblib.dump(bundle, optimized_model_path)
    joblib.dump(bundle, output_dir / "facial_best_type_rf_model.pkl")
    final_confusion.to_csv(output_dir / "facial_optimized_confusion_matrix.csv")

    split_metadata = {
        "model_name": "facial_optimized_rf",
        "split_level": "sequence",
        "train_sequence_ids": sorted(set(map(str, sequence_train.tolist()))),
        "test_sequence_ids": sorted(set(map(str, sequence_test.tolist()))),
        "label_distribution": {
            label: int(count) for label, count in y.value_counts().sort_index().items()
        },
        "used_stratified_split": stratify is not None,
        "note": "Facial rows are split by sequence_id for leakage validation metadata.",
    }
    (output_dir / "facial_split_metadata.json").write_text(json.dumps(split_metadata, indent=2), encoding="utf-8")

    probabilities = final_model.predict_proba(X_test[final_features])
    predictions = final_model.predict(X_test[final_features])
    class_names = label_encoder.classes_.tolist()
    prediction_records = []
    for sequence_id, true_encoded, predicted_encoded, probability_row in zip(
        sequence_test,
        y_test,
        predictions,
        probabilities,
    ):
        predicted_index = int(predicted_encoded)
        true_label = str(label_encoder.inverse_transform([int(true_encoded)])[0])
        predicted_label = str(label_encoder.inverse_transform([predicted_index])[0])
        prediction_records.append(
            {
                "sequence_id": str(sequence_id),
                "true_label": true_label,
                "predicted_label": predicted_label,
                "predicted_probability": float(probability_row[predicted_index]),
                "probability_vector": {
                    str(label): float(probability)
                    for label, probability in zip(class_names, probability_row)
                },
                "model_name": "facial_optimized_rf",
            }
        )
    (output_dir / "facial_prediction_records.json").write_text(
        json.dumps(prediction_records, indent=2),
        encoding="utf-8",
    )

    selected_payload = {
        "top_n_requested": args.top_n_features,
        "selected_features": selected_features,
        "used_selected_features_for_final_model": selected_is_better,
    }
    selected_features_path.write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")

    evaluation = {
        "label_mode": args.label_mode,
        "class_weight": "balanced",
        "used_stratified_split": stratify is not None,
        "candidate_feature_count": len(feature_columns),
        "selected_feature_count": len(selected_features),
        "final_feature_count": len(final_features),
        "class_distribution": {
            label: int(count) for label, count in y.value_counts().sort_index().items()
        },
        "full_feature_model": {
            "accuracy": full_metrics["accuracy"],
            "precision_weighted": full_metrics["precision_weighted"],
            "recall_weighted": full_metrics["recall_weighted"],
            "f1_weighted": full_metrics["f1_weighted"],
        },
        "selected_feature_model": {
            "accuracy": selected_metrics["accuracy"],
            "precision_weighted": selected_metrics["precision_weighted"],
            "recall_weighted": selected_metrics["recall_weighted"],
            "f1_weighted": selected_metrics["f1_weighted"],
        },
        "final_model_used_selected_features": selected_is_better,
        "final_model": {
            "accuracy": final_metrics["accuracy"],
            "precision_weighted": final_metrics["precision_weighted"],
            "recall_weighted": final_metrics["recall_weighted"],
            "f1_weighted": final_metrics["f1_weighted"],
            "classification_report": final_metrics["classification_report"],
        },
    }
    (output_dir / "facial_optimized_evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    print("\nFull feature model:")
    print(json.dumps(evaluation["full_feature_model"], indent=2))
    print("\nSelected feature model:")
    print(json.dumps(evaluation["selected_feature_model"], indent=2))
    print(f"\nFinal model uses selected features: {selected_is_better}")
    print(f"Saved optimized model to: {optimized_model_path}")
    print(f"Saved feature importance to: {feature_importance_path}")
    print(f"Saved selected features to: {selected_features_path}")


if __name__ == "__main__":
    main()
