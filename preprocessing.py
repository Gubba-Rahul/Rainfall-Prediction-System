"""Data cleaning, leakage-free chronological splitting, scaling, windowing, and EDA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from data_loader import DATE_COL, FEATURE_COLS, TARGET_COL

WINDOW_SIZE = 30
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


@dataclass
class CleaningReport:
    """Audit trail of data cleaning operations."""

    raw_rows: int
    duplicates_removed: int
    invalid_dates_dropped: int
    missing_values_filled: int
    final_rows: int
    date_start: str
    date_end: str


@dataclass
class PreparedSplits:
    """Leakage-free chronological train, validation, and test sequences."""

    X_train: np.ndarray
    y_train: np.ndarray
    dates_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    dates_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    dates_test: np.ndarray
    persistence_test_mm: np.ndarray
    y_test_mm: np.ndarray
    feature_scaler: MinMaxScaler
    target_scaler: MinMaxScaler
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame


def clean_weather_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
    """Validate, deduplicate, sort chronologically, and impute missing values.

    Args:
        df: Normalized DataFrame containing ``date`` and ``FEATURE_COLS``.

    Returns:
        Tuple of (cleaned DataFrame, CleaningReport).
    """
    raw_rows = int(len(df))
    work = df.copy()

    work[DATE_COL] = pd.to_datetime(work[DATE_COL], errors="coerce")
    invalid_dates_dropped = int(work[DATE_COL].isna().sum())
    work = work.dropna(subset=[DATE_COL])

    # Sort chronologically before duplicate handling so the first valid record is retained.
    work = work.sort_values(DATE_COL, kind="mergesort")
    before_dedup = len(work)
    work = work.drop_duplicates(subset=[DATE_COL], keep="first").reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(work))

    # Enforce physical domain bounds prior to interpolation.
    work["rainfall_mm"] = work["rainfall_mm"].clip(lower=0.0)
    work["humidity_pct"] = work["humidity_pct"].clip(lower=0.0, upper=100.0)

    missing_before = int(work[FEATURE_COLS].isna().sum().sum())
    if missing_before > 0:
        # Linear interpolation handles short temporal gaps without future-split leakage
        # when applied on raw station gaps; remaining boundary NaNs use ffill/bfill.
        work[FEATURE_COLS] = (
            work[FEATURE_COLS]
            .interpolate(method="linear", limit_direction="both")
            .ffill()
            .bfill()
        )
    missing_values_filled = missing_before

    if work.empty:
        raise ValueError("Cleaned dataset is empty after removing invalid dates.")

    report = CleaningReport(
        raw_rows=raw_rows,
        duplicates_removed=duplicates_removed,
        invalid_dates_dropped=invalid_dates_dropped,
        missing_values_filled=missing_values_filled,
        final_rows=int(len(work)),
        date_start=work[DATE_COL].min().strftime("%Y-%m-%d"),
        date_end=work[DATE_COL].max().strftime("%Y-%m-%d"),
    )
    return work, report


def create_sequences(
    scaled_features: np.ndarray,
    scaled_target: np.ndarray,
    raw_target_mm: np.ndarray,
    dates: np.ndarray,
    window_size: int = WINDOW_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create sliding lookback windows predicting t+1 from [t-window_size+1 .. t].

    Returns:
        X: shape (n_samples, window_size, n_features)
        y: shape (n_samples,) scaled target at t+1
        target_dates: shape (n_samples,) date of t+1
        persistence_mm: shape (n_samples,) rainfall at day t in mm
    """
    if len(scaled_features) <= window_size:
        raise ValueError(
            f"Split length ({len(scaled_features)}) must exceed window_size ({window_size})."
        )

    X_list: List[np.ndarray] = []
    y_list: List[float] = []
    date_list: List[Any] = []
    persistence_list: List[float] = []

    for end_idx in range(window_size, len(scaled_features)):
        start_idx = end_idx - window_size
        X_list.append(scaled_features[start_idx:end_idx])
        y_list.append(float(scaled_target[end_idx, 0]))
        date_list.append(dates[end_idx])
        # Persistence baseline predicts tomorrow's rainfall equals today's (end_idx - 1).
        persistence_list.append(float(raw_target_mm[end_idx - 1]))

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        np.asarray(date_list),
        np.asarray(persistence_list, dtype=np.float32),
    )


def prepare_chronological_splits(
    clean_df: pd.DataFrame,
    window_size: int = WINDOW_SIZE,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
) -> PreparedSplits:
    """Split chronologically (70/15/15), fit scalers only on train, and create sequences."""
    n = len(clean_df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = clean_df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = clean_df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = clean_df.iloc[val_end:].copy().reset_index(drop=True)

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        if len(split_df) <= window_size:
            raise ValueError(
                f"{split_name} split has {len(split_df)} rows, which is not enough "
                f"for window_size={window_size}."
            )

    # Fit scalers EXCLUSIVELY on training observations to prevent data leakage.
    feature_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    target_scaler = MinMaxScaler(feature_range=(0.0, 1.0))

    train_X_scaled = feature_scaler.fit_transform(train_df[FEATURE_COLS].values)
    train_y_scaled = target_scaler.fit_transform(train_df[[TARGET_COL]].values)

    val_X_scaled = feature_scaler.transform(val_df[FEATURE_COLS].values)
    val_y_scaled = target_scaler.transform(val_df[[TARGET_COL]].values)

    test_X_scaled = feature_scaler.transform(test_df[FEATURE_COLS].values)
    test_y_scaled = target_scaler.transform(test_df[[TARGET_COL]].values)

    X_train, y_train, dates_train, _ = create_sequences(
        train_X_scaled,
        train_y_scaled,
        train_df[TARGET_COL].values,
        train_df[DATE_COL].dt.strftime("%Y-%m-%d").values,
        window_size=window_size,
    )
    X_val, y_val, dates_val, _ = create_sequences(
        val_X_scaled,
        val_y_scaled,
        val_df[TARGET_COL].values,
        val_df[DATE_COL].dt.strftime("%Y-%m-%d").values,
        window_size=window_size,
    )
    X_test, y_test, dates_test, persistence_test_mm = create_sequences(
        test_X_scaled,
        test_y_scaled,
        test_df[TARGET_COL].values,
        test_df[DATE_COL].dt.strftime("%Y-%m-%d").values,
        window_size=window_size,
    )

    y_test_mm = test_df[TARGET_COL].values[window_size:].astype(np.float32)

    return PreparedSplits(
        X_train=X_train,
        y_train=y_train,
        dates_train=dates_train,
        X_val=X_val,
        y_val=y_val,
        dates_val=dates_val,
        X_test=X_test,
        y_test=y_test,
        dates_test=dates_test,
        persistence_test_mm=persistence_test_mm,
        y_test_mm=y_test_mm,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
    )


def save_scalers(
    feature_scaler: MinMaxScaler,
    target_scaler: MinMaxScaler,
    path: Any,
) -> None:
    """Persist fitted feature and target scalers using joblib."""
    joblib.dump(
        {
            "feature_scaler": feature_scaler,
            "target_scaler": target_scaler,
            "feature_cols": FEATURE_COLS,
            "target_col": TARGET_COL,
            "window_size": WINDOW_SIZE,
        },
        path,
    )


def load_scalers(path: Any) -> Dict[str, Any]:
    """Load persisted scalers and sequence metadata."""
    return joblib.load(path)


def compute_eda_summary(clean_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute exploratory data analysis summary statistics for a cleaned dataset."""
    desc = clean_df[FEATURE_COLS].describe().round(3).to_dict()
    corr = clean_df[FEATURE_COLS].corr().round(4).to_dict()
    rainy_days = int((clean_df[TARGET_COL] > 0.1).sum())
    total_days = int(len(clean_df))

    monthly = (
        clean_df.assign(month=clean_df[DATE_COL].dt.month)
        .groupby("month")[TARGET_COL]
        .agg(["mean", "sum", "max"])
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    return {
        "total_days": total_days,
        "rainy_days": rainy_days,
        "dry_days": total_days - rainy_days,
        "rainy_day_pct": round((rainy_days / total_days) * 100.0, 2) if total_days else 0.0,
        "mean_rainfall_mm": round(float(clean_df[TARGET_COL].mean()), 3),
        "max_rainfall_mm": round(float(clean_df[TARGET_COL].max()), 3),
        "descriptive_stats": desc,
        "correlation_matrix": corr,
        "monthly_rainfall": monthly,
    }
