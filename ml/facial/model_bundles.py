"""Validate the features and labels in a V1 facial model bundle."""
from pathlib import Path

import joblib


def load_bundle(path: Path):
    bundle = joblib.load(path)
    columns = bundle.get("feature_columns")
    model = bundle.get("model")
    if not columns or len(set(columns)) != len(columns) or model.n_features_in_ != len(columns):
        raise ValueError("Model feature dimensions are incompatible")
    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != columns:
        raise ValueError("Model feature ordering is incompatible")
    encoder = bundle["label_encoder"]
    encoder.inverse_transform(model.classes_)
    if bundle.get("metadata"):
        raise ValueError("This application supports V1 facial model bundles only")
    return bundle
