"""Inference utilities using persisted LSTM models and scalers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from data_loader import DATE_COL, FEATURE_COLS, TARGET_COL
from evaluate import classify_rainfall_intensity
from preprocessing import WINDOW_SIZE, load_scalers

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
SCALERS_DIR = ARTIFACTS_DIR / "scalers"


@dataclass(frozen=True)
class ForecastResult:
    """Next-day rainfall prediction and provenance metadata."""

    location_slug: str
    window_start_date: str
    latest_observation_date: str
    forecast_date: str
    predicted_rainfall_mm: float
    intensity_category: str
    latest_observed_rainfall_mm: float


def get_model_and_scaler_paths(
    location_slug: str,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Tuple[Path, Path]:
    """Return canonical model and scaler artifact paths for a location."""
    model_path = artifacts_dir / "models" / f"{location_slug}_lstm.keras"
    scaler_path = artifacts_dir / "scalers" / f"{location_slug}_scalers.joblib"
    return model_path, scaler_path


def list_trained_locations(artifacts_dir: Path = ARTIFACTS_DIR) -> list[str]:
    """List location slugs that have both a saved Keras model and scaler bundle."""
    models_dir = artifacts_dir / "models"
    scalers_dir = artifacts_dir / "scalers"
    if not models_dir.exists() or not scalers_dir.exists():
        return []
    trained: list[str] = []
    for model_file in sorted(models_dir.glob("*_lstm.keras")):
        slug = model_file.name.replace("_lstm.keras", "")
        if (scalers_dir / f"{slug}_scalers.joblib").exists():
            trained.append(slug)
    return trained


def load_inference_bundle(
    location_slug: str,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Tuple[tf.keras.Model, Dict[str, object]]:
    """Load saved Keras model and scalers from disk without retraining."""
    model_path, scaler_path = get_model_and_scaler_paths(location_slug, artifacts_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Saved scalers not found: {scaler_path}")

    model = tf.keras.models.load_model(model_path, compile=False)
    scaler_bundle = load_scalers(scaler_path)
    return model, scaler_bundle


def predict_next_day_rainfall(
    clean_df: pd.DataFrame,
    location_slug: str,
    model: tf.keras.Model,
    scaler_bundle: Dict[str, object],
    end_index: int | None = None,
) -> ForecastResult:
    """Predict next-day rainfall (mm) using only the preceding 30 days of observations.

    Args:
        clean_df: Chronologically sorted, cleaned weather DataFrame.
        location_slug: Identifier for the model/location being used.
        model: Loaded Keras LSTM model.
        scaler_bundle: Dictionary containing ``feature_scaler``, ``target_scaler``,
            and ``window_size``.
        end_index: Optional exclusive row index up to which observations are visible.
            Defaults to the end of ``clean_df``. Must be >= window_size.
    """
    window_size = int(scaler_bundle.get("window_size", WINDOW_SIZE))
    feature_cols = list(scaler_bundle.get("feature_cols", FEATURE_COLS))

    df_view = clean_df if end_index is None else clean_df.iloc[:end_index]
    if len(df_view) < window_size:
        raise ValueError(
            f"At least {window_size} consecutive days of observations are required "
            f"(received {len(df_view)})."
        )

    window_df = df_view.iloc[-window_size:].copy()
    if window_df[feature_cols].isna().any().any():
        raise ValueError("Input 30-day window contains missing values.")

    feature_scaler = scaler_bundle["feature_scaler"]
    target_scaler = scaler_bundle["target_scaler"]

    scaled_window = feature_scaler.transform(window_df[feature_cols].values)
    X_input = np.expand_dims(scaled_window.astype(np.float32), axis=0)

    pred_scaled = model.predict(X_input, verbose=0)
    pred_mm_raw = float(target_scaler.inverse_transform(pred_scaled.reshape(-1, 1))[0, 0])
    # Rainfall cannot be physically negative.
    pred_mm = round(max(0.0, pred_mm_raw), 2)

    latest_dt = pd.to_datetime(window_df[DATE_COL].iloc[-1])
    start_dt = pd.to_datetime(window_df[DATE_COL].iloc[0])
    forecast_dt = latest_dt + timedelta(days=1)

    return ForecastResult(
        location_slug=location_slug,
        window_start_date=start_dt.strftime("%Y-%m-%d"),
        latest_observation_date=latest_dt.strftime("%Y-%m-%d"),
        forecast_date=forecast_dt.strftime("%Y-%m-%d"),
        predicted_rainfall_mm=pred_mm,
        intensity_category=classify_rainfall_intensity(pred_mm),
        latest_observed_rainfall_mm=round(float(window_df[TARGET_COL].iloc[-1]), 2),
    )
