"""Dataset loading, schema checks, and feature preparation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "Datasets"
TRAIN_PATH = DATA_DIR / "Cap_Training_Data_2025.csv"
TEST_PATH = DATA_DIR / "Cap_Test_Data_2025.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "Cap_Sample_Submission_2025.csv"

ID_COLUMN = "ID"
TARGET_COLUMN = "Price"
DATA_YEAR = 2025
CATEGORICAL_COLUMNS = (
    "Maker",
    "model",
    "Location",
    "Owner Type",
    "body_type",
    "transmission",
    "fuel_type",
)
NUMERIC_COLUMNS = (
    "Distance",
    "manufacture_year",
    "Age of car",
    "engine_displacement",
    "engine_power",
    "Vroom Audit Rating",
    "door_count",
    "seat_count",
)
FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize column labels, blank cells, and known feature types."""
    result = frame.copy()
    result.columns = [str(column).strip() for column in result.columns]
    if result.columns.duplicated().any():
        duplicate_names = result.columns[result.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate columns after trimming whitespace: {duplicate_names}")

    result = result.replace(r"^\s*$", np.nan, regex=True)
    for column in NUMERIC_COLUMNS + (TARGET_COLUMN,):
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in CATEGORICAL_COLUMNS:
        if column in result.columns:
            result[column] = result[column].map(
                lambda value: str(value).strip() if pd.notna(value) else np.nan
            )
    return result


def load_training_data(path: str | Path = TRAIN_PATH) -> pd.DataFrame:
    """Load labeled training data and fail on broken target or identifiers."""
    frame = normalize_frame(pd.read_csv(path))
    required = {ID_COLUMN, TARGET_COLUMN, *FEATURE_COLUMNS}
    missing_columns = sorted(required.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"Training data is missing required columns: {missing_columns}")
    if frame[TARGET_COLUMN].isna().any():
        raise ValueError("Training data contains missing or non-numeric Price values.")
    if (frame[TARGET_COLUMN] < 0).any():
        raise ValueError("Training data contains negative Price values.")
    if frame[ID_COLUMN].isna().any() or frame[ID_COLUMN].duplicated().any():
        raise ValueError("Training IDs must be present and unique.")
    return frame


def load_test_data(path: str | Path = TEST_PATH) -> pd.DataFrame:
    """Load unlabeled rows and check their feature schema."""
    frame = normalize_frame(pd.read_csv(path))
    required = {ID_COLUMN, *FEATURE_COLUMNS}
    missing_columns = sorted(required.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"Test data is missing required columns: {missing_columns}")
    if frame[ID_COLUMN].isna().any() or frame[ID_COLUMN].duplicated().any():
        raise ValueError("Test IDs must be present and unique.")
    return frame


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return features with stable types and model-friendly missing categories."""
    result = normalize_frame(frame)
    missing_columns = sorted(set(FEATURE_COLUMNS).difference(result.columns))
    if missing_columns:
        raise ValueError(f"Input data is missing required feature columns: {missing_columns}")

    result = result.loc[:, list(FEATURE_COLUMNS)].copy()
    for column in CATEGORICAL_COLUMNS:
        result[column] = result[column].fillna("__MISSING__").astype(str)
    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def feature_metadata(frame: pd.DataFrame) -> dict[str, Any]:
    """Build input choices and defaults for the Streamlit interface."""
    data = normalize_frame(frame)
    categories: dict[str, list[str]] = {}
    for column in CATEGORICAL_COLUMNS:
        values = data[column].dropna().astype(str).unique().tolist()
        categories[column] = sorted(values, key=str.casefold)

    numeric: dict[str, dict[str, float]] = {}
    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        if values.empty:
            numeric[column] = {"min": 0.0, "max": 100.0, "default": 0.0}
            continue
        if column == "Age of car":
            low, high = float(values.min()), float(values.max())
        else:
            low = float(values.quantile(0.005))
            high = float(values.quantile(0.995))
        if low == high:
            low, high = float(values.min()), float(values.max())
        if low == high:
            high = low + 1.0
        numeric[column] = {
            "min": low,
            "max": high,
            "default": float(values.median()),
        }
    return {"categories": categories, "numeric": numeric}
