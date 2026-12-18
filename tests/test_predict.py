"""Tests for LSTM inference, non-negativity, and zero future-observation leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_loader import FEATURE_COLS
from predict import load_inference_bundle, predict_next_day_rainfall
from preprocessing import WINDOW_SIZE, clean_weather_dataframe, prepare_chronological_splits, save_scalers
from train import build_lstm_model


def _make_df(n_days: int = 240) -> pd.DataFrame:
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    idx = np.arange(n_days, dtype=float)
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "rainfall_mm": np.maximum(0.0, 4.0 * np.sin(idx / 6.0)),
            "temperature_c": 27.0 + 3.0 * np.cos(idx / 20.0),
            "humidity_pct": np.clip(70.0 + 10.0 * np.sin(idx / 8.0), 0.0, 100.0),
            "pressure_hpa": 1009.0 + 2.5 * np.cos(idx / 12.0),
        }
    )


def test_prediction_non_negative_and_no_future_leakage(tmp_path: Path) -> None:
    df = _make_df(240)
    clean_df, _ = clean_weather_dataframe(df)
    splits = prepare_chronological_splits(clean_df, window_size=WINDOW_SIZE)

    model = build_lstm_model(window_size=WINDOW_SIZE, n_features=len(FEATURE_COLS))
    model.fit(splits.X_train[:32], splits.y_train[:32], epochs=1, batch_size=16, verbose=0)

    models_dir = tmp_path / "models"
    scalers_dir = tmp_path / "scalers"
    models_dir.mkdir(parents=True)
    scalers_dir.mkdir(parents=True)

    model.save(models_dir / "unit_lstm.keras")
    save_scalers(splits.feature_scaler, splits.target_scaler, scalers_dir / "unit_scalers.joblib")

    loaded_model, scaler_bundle = load_inference_bundle("unit", artifacts_dir=tmp_path)

    cutoff = 100
    pred_original = predict_next_day_rainfall(
        clean_df=clean_df,
        location_slug="unit",
        model=loaded_model,
        scaler_bundle=scaler_bundle,
        end_index=cutoff,
    )

    assert pred_original.predicted_rainfall_mm >= 0.0
    assert pred_original.latest_observation_date == "2022-04-10"
    assert pred_original.forecast_date == "2022-04-11"

    # Mutate observations AFTER cutoff; prediction at cutoff must remain identical.
    mutated_df = clean_df.copy()
    mutated_df.loc[cutoff:, "rainfall_mm"] = 250.0
    pred_mutated = predict_next_day_rainfall(
        clean_df=mutated_df,
        location_slug="unit",
        model=loaded_model,
        scaler_bundle=scaler_bundle,
        end_index=cutoff,
    )
    assert pred_mutated.predicted_rainfall_mm == pred_original.predicted_rainfall_mm


def test_prediction_rejects_insufficient_history(tmp_path: Path) -> None:
    df = _make_df(240)
    clean_df, _ = clean_weather_dataframe(df)
    splits = prepare_chronological_splits(clean_df, window_size=WINDOW_SIZE)
    model = build_lstm_model(window_size=WINDOW_SIZE, n_features=len(FEATURE_COLS))
    scaler_bundle = {
        "feature_scaler": splits.feature_scaler,
        "target_scaler": splits.target_scaler,
        "window_size": WINDOW_SIZE,
        "feature_cols": FEATURE_COLS,
    }
    with pytest.raises(ValueError, match="At least 30"):
        predict_next_day_rainfall(
            clean_df=clean_df.iloc[:15],
            location_slug="unit",
            model=model,
            scaler_bundle=scaler_bundle,
        )
