"""CPU-optimized LSTM training pipeline for next-day rainfall prediction."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

# Minimize TensorFlow startup overhead and suppress non-critical C++ logs on CPU laptops.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import tensorflow as tf

from data_loader import (
    DATA_DIR,
    FEATURE_COLS,
    SUPPORTED_LOCATIONS,
    download_supported_datasets,
    inspect_dataset,
    list_available_locations,
    load_csv_dataset,
    load_location_dataset,
)
from evaluate import evaluate_predictions, save_evaluation_plots
from preprocessing import (
    WINDOW_SIZE,
    clean_weather_dataframe,
    compute_eda_summary,
    prepare_chronological_splits,
    save_scalers,
)

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SEED = 42
BATCH_SIZE = 16
MAX_EPOCHS = 40


def set_reproducible_seeds(seed: int = SEED) -> None:
    """Set deterministic seeds for NumPy and TensorFlow CPU execution."""
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_lstm_model(
    window_size: int = WINDOW_SIZE,
    n_features: int = len(FEATURE_COLS),
) -> tf.keras.Model:
    """Construct a lightweight CPU-friendly stacked LSTM regression model."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(window_size, n_features)),
            tf.keras.layers.LSTM(32, return_sequences=True),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.LSTM(16, return_sequences=False),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(1, activation="linear"),
        ],
        name="rainfall_lstm_regressor",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse"), "mae"],
    )
    return model


def train_for_location(
    location_slug: str,
    raw_df: Any | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    batch_size: int = BATCH_SIZE,
    max_epochs: int = MAX_EPOCHS,
) -> Dict[str, Any]:
    """Run inspection, cleaning, training, evaluation, and artifact persistence."""
    set_reproducible_seeds(SEED)

    if raw_df is None:
        raw_df = load_location_dataset(location_slug, data_dir=DATA_DIR)

    inspection = inspect_dataset(raw_df)
    clean_df, cleaning_report = clean_weather_dataframe(raw_df)
    eda_summary = compute_eda_summary(clean_df)
    splits = prepare_chronological_splits(clean_df, window_size=WINDOW_SIZE)

    models_dir = artifacts_dir / "models"
    scalers_dir = artifacts_dir / "scalers"
    eval_dir = artifacts_dir / "eval"
    plots_dir = eval_dir / "plots"
    for directory in (models_dir, scalers_dir, eval_dir, plots_dir):
        directory.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / f"{location_slug}_lstm.keras"
    scaler_path = scalers_dir / f"{location_slug}_scalers.joblib"

    model = build_lstm_model(window_size=WINDOW_SIZE, n_features=len(FEATURE_COLS))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
    ]

    history = model.fit(
        splits.X_train,
        splits.y_train,
        validation_data=(splits.X_val, splits.y_val),
        epochs=max_epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        shuffle=False,
        verbose=2,
    )

    # Load best checkpointed weights so evaluation reflects the exact saved artifact.
    best_model = tf.keras.models.load_model(model_path)
    save_scalers(splits.feature_scaler, splits.target_scaler, scaler_path)

    test_pred_scaled = best_model.predict(splits.X_test, batch_size=batch_size, verbose=0)
    test_pred_mm = splits.target_scaler.inverse_transform(test_pred_scaled.reshape(-1, 1)).ravel()
    test_pred_mm = np.clip(test_pred_mm, 0.0, None)

    eval_result = evaluate_predictions(
        dates_test=splits.dates_test,
        y_true_mm=splits.y_test_mm,
        y_pred_lstm_mm=test_pred_mm,
        y_pred_persistence_mm=splits.persistence_test_mm,
    )

    history_dict: Dict[str, List[float]] = {
        key: [round(float(v), 6) for v in vals] for key, vals in history.history.items()
    }

    save_evaluation_plots(
        location_slug=location_slug,
        full_df=clean_df,
        history_dict=history_dict,
        eval_result=eval_result,
        output_dir=plots_dir,
    )

    pred_csv_path = eval_dir / f"{location_slug}_predictions.csv"
    eval_result["predictions_df"].to_csv(pred_csv_path, index=False)

    location_meta = SUPPORTED_LOCATIONS.get(
        location_slug,
        {
            "display_name": location_slug.replace("_", " ").title(),
            "source": "User CSV Dataset",
        },
    )

    eval_payload = {
        "location_slug": location_slug,
        "location_meta": location_meta,
        "inspection": asdict(inspection),
        "cleaning_report": asdict(cleaning_report),
        "split_sizes": {
            "train_rows": int(len(splits.train_df)),
            "val_rows": int(len(splits.val_df)),
            "test_rows": int(len(splits.test_df)),
            "train_sequences": int(len(splits.X_train)),
            "val_sequences": int(len(splits.X_val)),
            "test_sequences": int(len(splits.X_test)),
        },
        "training_config": {
            "window_size": WINDOW_SIZE,
            "features": FEATURE_COLS,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "epochs_ran": len(history_dict.get("loss", [])),
            "best_val_loss": min(history_dict.get("val_loss", [0.0])),
            "optimizer": "Adam(lr=0.001)",
            "loss": "mse",
        },
        "n_test_samples": eval_result["n_test_samples"],
        "lstm": eval_result["lstm"],
        "persistence": eval_result["persistence"],
        "rmse_improvement_vs_persistence_pct": eval_result["rmse_improvement_vs_persistence_pct"],
        "error_summary": eval_result["error_summary"],
        "intensity_breakdown": eval_result["intensity_breakdown"],
    }

    with open(eval_dir / f"{location_slug}_eval.json", "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    with open(eval_dir / f"{location_slug}_history.json", "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)

    with open(eval_dir / f"{location_slug}_eda.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    return eval_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CPU LSTM models for rainfall prediction.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download historical datasets from Open-Meteo ERA5 before training.",
    )
    parser.add_argument(
        "--location",
        type=str,
        default="bengaluru",
        help="Location slug to train (default: bengaluru).",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional path to a custom weather CSV file to train on.",
    )
    parser.add_argument(
        "--custom-name",
        type=str,
        default="custom_station",
        help="Slug name when training from --csv.",
    )
    args = parser.parse_args()

    if args.csv:
        df = load_csv_dataset(args.csv)
        summary = train_for_location(args.custom_name, raw_df=df)
        print(f"[{args.custom_name}] LSTM RMSE={summary['lstm']['rmse']} MAE={summary['lstm']['mae']} R2={summary['lstm']['r2']}")
        return

    if args.download:
        print("Downloading historical weather datasets from Open-Meteo ERA5 Archive...")
        paths = download_supported_datasets()
        for slug, path in paths.items():
            print(f"  Saved {slug} -> {path}")

    available = list_available_locations()
    if not available:
        raise RuntimeError(
            f"No datasets found in {DATA_DIR}. Run with --download first or pass --csv."
        )

    targets = available if args.location == "all" else [args.location]
    for slug in targets:
        print(f"\n=== Training LSTM for {slug} ===")
        summary = train_for_location(slug)
        print(
            f"Completed {slug}: "
            f"LSTM(RMSE={summary['lstm']['rmse']}, MAE={summary['lstm']['mae']}, R2={summary['lstm']['r2']}) | "
            f"Persistence(RMSE={summary['persistence']['rmse']}, MAE={summary['persistence']['mae']}, R2={summary['persistence']['r2']})"
        )


if __name__ == "__main__":
    main()
