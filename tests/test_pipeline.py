"""Automated unit and integration tests for rainfall prediction modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_loader import FEATURE_COLS, normalize_schema
from evaluate import classify_rainfall_intensity, compute_regression_metrics, evaluate_predictions
from preprocessing import (
    WINDOW_SIZE,
    clean_weather_dataframe,
    prepare_chronological_splits,
)


def _make_synthetic_weather_df(n_days: int = 240) -> pd.DataFrame:
    """Create deterministic tabular input solely for unit-testing pipeline logic."""
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    idx = np.arange(n_days, dtype=float)
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "rainfall_mm": np.maximum(0.0, 5.0 * np.sin(idx / 7.0) + 1.0),
            "temperature_c": 26.0 + 4.0 * np.sin(idx / 30.0),
            "humidity_pct": np.clip(65.0 + 15.0 * np.cos(idx / 10.0), 0.0, 100.0),
            "pressure_hpa": 1008.0 + 4.0 * np.sin(idx / 14.0),
        }
    )


def test_schema_normalization_aliases() -> None:
    raw = pd.DataFrame(
        {
            "time": ["2023-01-01", "2023-01-02"],
            "precipitation_sum": [0.0, 12.4],
            "temperature_2m_mean": [24.5, 25.1],
            "relative_humidity_2m_mean": [70.0, 82.0],
            "surface_pressure_mean": [1010.2, 1008.8],
        }
    )
    norm = normalize_schema(raw)
    assert list(norm.columns) == ["date"] + FEATURE_COLS
    assert norm["rainfall_mm"].iloc[1] == pytest.approx(12.4)


def test_clean_weather_sorts_deduplicates_and_imputes() -> None:
    df = _make_synthetic_weather_df(100)
    # Reverse rows, duplicate a date, inject missing value & negative rain outlier
    messy = pd.concat([df.iloc[::-1], df.iloc[[5]]], ignore_index=True)
    messy.loc[10, "temperature_c"] = np.nan
    messy.loc[0, "rainfall_mm"] = -3.0

    cleaned, report = clean_weather_dataframe(messy)
    assert report.duplicates_removed == 1
    assert report.missing_values_filled == 1
    assert cleaned["date"].is_monotonic_increasing
    assert (cleaned["rainfall_mm"] >= 0.0).all()
    assert not cleaned[FEATURE_COLS].isna().any().any()


def test_chronological_split_has_no_leakage_and_correct_shapes() -> None:
    df = _make_synthetic_weather_df(300)
    cleaned, _ = clean_weather_dataframe(df)
    splits = prepare_chronological_splits(cleaned, window_size=WINDOW_SIZE)

    # Check chronological ordering across splits
    assert splits.train_df["date"].max() < splits.val_df["date"].min()
    assert splits.val_df["date"].max() < splits.test_df["date"].min()

    # Check 30-day sequence dimensions
    assert splits.X_train.shape[1:] == (WINDOW_SIZE, len(FEATURE_COLS))
    assert splits.X_val.shape[1:] == (WINDOW_SIZE, len(FEATURE_COLS))
    assert splits.X_test.shape[1:] == (WINDOW_SIZE, len(FEATURE_COLS))

    # Feature scaler min/max must reflect training split only
    train_max_rain = float(splits.train_df["rainfall_mm"].max())
    assert splits.feature_scaler.data_max_[0] == pytest.approx(train_max_rain)


def test_evaluate_predictions_metrics_and_intensity() -> None:
    assert classify_rainfall_intensity(0.0) == "No Rain"
    assert classify_rainfall_intensity(5.0) == "Light"
    assert classify_rainfall_intensity(25.0) == "Moderate"
    assert classify_rainfall_intensity(80.0) == "Heavy"

    dates = np.array(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
    y_true = np.array([0.0, 10.0, 20.0, 0.0])
    y_pred = np.array([0.0, 8.0, 22.0, 1.0])
    y_pers = np.array([1.0, 0.0, 10.0, 20.0])

    metrics = compute_regression_metrics(y_true, y_pred)
    assert metrics["mae"] == pytest.approx(1.25)
    assert metrics["rmse"] > 0

    result = evaluate_predictions(dates, y_true, y_pred, y_pers)
    assert result["n_test_samples"] == 4
    assert result["lstm"]["rmse"] < result["persistence"]["rmse"]
    assert len(result["intensity_breakdown"]) == 4
