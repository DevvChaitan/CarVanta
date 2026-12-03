"""Prediction helpers used by batch jobs and the Streamlit app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .data import ID_COLUMN, TARGET_COLUMN, feature_frame, normalize_frame


MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "carvanta_model.joblib"


def load_model(path: str | Path = MODEL_PATH) -> dict[str, Any]:
    """Load a fitted CarVanta model bundle from disk."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model found at {model_path}. Run the training command first."
        )
    bundle = joblib.load(model_path)
    if bundle.get("bundle_version") != 1:
        raise ValueError("Unsupported CarVanta model bundle version.")
    if not bundle.get("models"):
        raise ValueError("The saved model bundle contains no fitted model.")
    return bundle


def _predict_candidate(candidate: dict[str, Any], features: pd.DataFrame) -> np.ndarray:
    predictions = np.asarray(candidate["estimator"].predict(features), dtype=float)
    if candidate.get("target_transform") == "log1p":
        predictions = np.expm1(predictions)
    return np.clip(predictions, a_min=0.0, a_max=None)


def predict_prices(bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    """Predict prices for a feature frame using a single model or weighted blend."""
    features = feature_frame(frame)
    components = bundle["models"]
    weights = np.asarray([float(item["weight"]) for item in components], dtype=float)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0, atol=1e-5):
        raise ValueError("Saved ensemble weights must be non-negative and sum to one.")

    component_predictions = np.vstack(
        [_predict_candidate(item, features) for item in components]
    )
    return np.average(component_predictions, axis=0, weights=weights)


def predict_batch(bundle: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Create the required ID, Price output for a batch input."""
    normalized = normalize_frame(frame)
    if ID_COLUMN not in normalized:
        raise ValueError(f"Batch input must include an {ID_COLUMN} column.")
    if normalized[ID_COLUMN].isna().any() or normalized[ID_COLUMN].duplicated().any():
        raise ValueError("Batch IDs must be present and unique.")
    predictions = predict_prices(bundle, normalized)
    return pd.DataFrame({ID_COLUMN: normalized[ID_COLUMN].to_numpy(), TARGET_COLUMN: predictions})
