"""Model evaluation, persistence baseline comparison, intensity analysis, and plots."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "rainfall_mpl_cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Dashboard/theme palette for static scientific plots
PALETTE = {
    "bg": "#0B1220",
    "surface": "#111C2E",
    "card": "#172438",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "rain": "#38BDF8",
    "temp": "#F59E0B",
    "humidity": "#2DD4BF",
    "warn": "#F97316",
    "grid": "#1E293B",
}


def classify_rainfall_intensity(rainfall_mm: float) -> str:
    """Classify daily rainfall (mm) using IMD-aligned intensity thresholds."""
    val = max(0.0, float(rainfall_mm))
    if val < 0.1:
        return "No Rain"
    if val <= 15.5:
        return "Light"
    if val <= 64.4:
        return "Moderate"
    return "Heavy"


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute RMSE, MAE, and R^2 score on millimeter-scale arrays."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
    }


def evaluate_predictions(
    dates_test: np.ndarray,
    y_true_mm: np.ndarray,
    y_pred_lstm_mm: np.ndarray,
    y_pred_persistence_mm: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate LSTM predictions against ground truth and persistence baseline."""
    y_true = np.clip(np.asarray(y_true_mm, dtype=np.float64), 0.0, None)
    y_lstm = np.clip(np.asarray(y_pred_lstm_mm, dtype=np.float64), 0.0, None)
    y_pers = np.clip(np.asarray(y_pred_persistence_mm, dtype=np.float64), 0.0, None)

    lstm_metrics = compute_regression_metrics(y_true, y_lstm)
    persistence_metrics = compute_regression_metrics(y_true, y_pers)

    errors = y_lstm - y_true
    abs_errors = np.abs(errors)

    pred_df = pd.DataFrame(
        {
            "date": dates_test,
            "actual_mm": np.round(y_true, 3),
            "predicted_lstm_mm": np.round(y_lstm, 3),
            "predicted_persistence_mm": np.round(y_pers, 3),
            "error_mm": np.round(errors, 3),
            "abs_error_mm": np.round(abs_errors, 3),
            "actual_intensity": [classify_rainfall_intensity(v) for v in y_true],
            "predicted_intensity": [classify_rainfall_intensity(v) for v in y_lstm],
        }
    )

    intensity_order = ["No Rain", "Light", "Moderate", "Heavy"]
    intensity_breakdown: List[Dict[str, Any]] = []
    for category in intensity_order:
        subset = pred_df[pred_df["actual_intensity"] == category]
        count = int(len(subset))
        cat_mae = round(float(subset["abs_error_mm"].mean()), 4) if count > 0 else None
        cat_rmse = (
            round(float(np.sqrt(np.mean(subset["error_mm"] ** 2))), 4) if count > 0 else None
        )
        intensity_breakdown.append(
            {
                "category": category,
                "actual_days": count,
                "predicted_days": int((pred_df["predicted_intensity"] == category).sum()),
                "mae_mm": cat_mae,
                "rmse_mm": cat_rmse,
            }
        )

    rmse_improvement_pct = (
        round(
            ((persistence_metrics["rmse"] - lstm_metrics["rmse"]) / persistence_metrics["rmse"])
            * 100.0,
            2,
        )
        if persistence_metrics["rmse"] > 0
        else 0.0
    )

    return {
        "n_test_samples": int(len(y_true)),
        "lstm": lstm_metrics,
        "persistence": persistence_metrics,
        "rmse_improvement_vs_persistence_pct": rmse_improvement_pct,
        "error_summary": {
            "mean_error_mm": round(float(np.mean(errors)), 4),
            "std_error_mm": round(float(np.std(errors)), 4),
            "median_abs_error_mm": round(float(np.median(abs_errors)), 4),
            "p95_abs_error_mm": round(float(np.percentile(abs_errors, 95)), 4),
            "max_abs_error_mm": round(float(np.max(abs_errors)), 4),
        },
        "intensity_breakdown": intensity_breakdown,
        "predictions_df": pred_df,
    }


def _style_axis(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(PALETTE["surface"])
    ax.set_title(title, color=PALETTE["text"], fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=PALETTE["muted"], fontsize=9)
    ax.set_ylabel(ylabel, color=PALETTE["muted"], fontsize=9)
    ax.tick_params(colors=PALETTE["muted"], labelsize=8)
    ax.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.6, alpha=0.8)
    for spine in ax.spines.values():
        spine.set_color(PALETTE["grid"])


def save_evaluation_plots(
    location_slug: str,
    full_df: pd.DataFrame,
    history_dict: Dict[str, List[float]],
    eval_result: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Path]:
    """Generate and save all five required scientific diagnostic plots."""
    plot_dir = output_dir / location_slug
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}
    pred_df: pd.DataFrame = eval_result["predictions_df"]

    # 1. Actual vs Predicted Rainfall
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=PALETTE["bg"])
    dates = pd.to_datetime(pred_df["date"])
    ax.plot(
        dates,
        pred_df["actual_mm"],
        color=PALETTE["text"],
        linewidth=1.2,
        alpha=0.85,
        label="Actual Rainfall (mm)",
    )
    ax.plot(
        dates,
        pred_df["predicted_lstm_mm"],
        color=PALETTE["rain"],
        linewidth=1.3,
        alpha=0.95,
        label="LSTM Predicted (mm)",
    )
    _style_axis(ax, "Actual vs Predicted Next-Day Rainfall (Test Split)", "Date", "Rainfall (mm)")
    ax.legend(facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], labelcolor=PALETTE["text"])
    fig.tight_layout()
    p1 = plot_dir / "actual_vs_predicted.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved["actual_vs_predicted"] = p1

    # 2. Training vs Validation Loss
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=PALETTE["bg"])
    epochs = range(1, len(history_dict["loss"]) + 1)
    ax.plot(epochs, history_dict["loss"], color=PALETTE["rain"], linewidth=1.8, label="Train Loss (MSE)")
    ax.plot(
        epochs,
        history_dict["val_loss"],
        color=PALETTE["warn"],
        linewidth=1.8,
        linestyle="--",
        label="Validation Loss (MSE)",
    )
    _style_axis(ax, "Training vs Validation Loss", "Epoch", "Mean Squared Error")
    ax.legend(facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], labelcolor=PALETTE["text"])
    fig.tight_layout()
    p2 = plot_dir / "loss_curve.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved["loss_curve"] = p2

    # 3. Historical Rainfall Trend
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=PALETTE["bg"])
    ax.bar(
        pd.to_datetime(full_df["date"]),
        full_df["rainfall_mm"],
        color=PALETTE["rain"],
        alpha=0.7,
        width=1.5,
    )
    _style_axis(ax, "Historical Daily Rainfall Trend", "Date", "Rainfall (mm)")
    fig.tight_layout()
    p3 = plot_dir / "historical_rainfall.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved["historical_rainfall"] = p3

    # 4. Prediction Error Analysis
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=PALETTE["bg"])
    axes[0].hist(pred_df["error_mm"], bins=30, color=PALETTE["rain"], edgecolor=PALETTE["bg"], alpha=0.85)
    axes[0].axvline(0.0, color=PALETTE["warn"], linestyle="--", linewidth=1.2)
    _style_axis(axes[0], "Residual Distribution (Pred - Actual)", "Error (mm)", "Days")

    axes[1].scatter(
        pred_df["actual_mm"],
        pred_df["error_mm"],
        color=PALETTE["humidity"],
        alpha=0.65,
        s=18,
    )
    axes[1].axhline(0.0, color=PALETTE["warn"], linestyle="--", linewidth=1.2)
    _style_axis(axes[1], "Error vs Actual Rainfall", "Actual Rainfall (mm)", "Error (mm)")
    fig.tight_layout()
    p4 = plot_dir / "error_analysis.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved["error_analysis"] = p4

    # 5. Rainfall Intensity Analysis
    breakdown = pd.DataFrame(eval_result["intensity_breakdown"])
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=PALETTE["bg"])
    x = np.arange(len(breakdown))
    width = 0.35
    ax.bar(x - width / 2, breakdown["actual_days"], width, label="Actual Days", color=PALETTE["humidity"])
    ax.bar(x + width / 2, breakdown["predicted_days"], width, label="Predicted Days", color=PALETTE["rain"])
    ax.set_xticks(x)
    ax.set_xticklabels(breakdown["category"])
    _style_axis(ax, "Rainfall Intensity Category Comparison (Test Split)", "Intensity Category", "Day Count")
    ax.legend(facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], labelcolor=PALETTE["text"])
    fig.tight_layout()
    p5 = plot_dir / "intensity_analysis.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved["intensity_analysis"] = p5

    return saved
