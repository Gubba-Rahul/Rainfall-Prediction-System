"""Data loading, schema validation, and historical dataset acquisition.

Supports:
1. Pre-fetched historical daily meteorological datasets (Open-Meteo ERA5 Reanalysis
   or NOAA NCEI / IMD formatted CSVs) stored in ``data/``.
2. User-uploaded CSV files with flexible column aliasing and strict schema checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import requests

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

# Canonical column names used throughout preprocessing, training, and inference.
DATE_COL = "date"
TARGET_COL = "rainfall_mm"
FEATURE_COLS: List[str] = [
    "rainfall_mm",
    "temperature_c",
    "humidity_pct",
    "pressure_hpa",
]

# Supported location with verified coordinate metadata for Open-Meteo ERA5 archive.
# Only Bengaluru, India is supported in this project.
SUPPORTED_LOCATIONS: Dict[str, Dict[str, object]] = {
    "bengaluru": {
        "display_name": "Bengaluru, India",
        "latitude": 12.9716,
        "longitude": 77.5946,
        "filename": "bengaluru_weather.csv",
        "source": "Open-Meteo Historical Archive (ERA5 Reanalysis)",
    },
}

# Common column aliases from Open-Meteo, NOAA, IMD, and generic weather CSVs.
COLUMN_ALIASES: Dict[str, str] = {
    "date": "date",
    "time": "date",
    "timestamp": "date",
    "datetime": "date",
    "rain": "rainfall_mm",
    "rainfall": "rainfall_mm",
    "rainfall_mm": "rainfall_mm",
    "precipitation": "rainfall_mm",
    "precipitation_sum": "rainfall_mm",
    "prcp": "rainfall_mm",
    "precip": "rainfall_mm",
    "temp": "temperature_c",
    "temperature": "temperature_c",
    "temperature_c": "temperature_c",
    "temperature_2m_mean": "temperature_c",
    "tavg": "temperature_c",
    "humidity": "humidity_pct",
    "relative_humidity": "humidity_pct",
    "relative_humidity_pct": "humidity_pct",
    "humidity_pct": "humidity_pct",
    "relative_humidity_2m_mean": "humidity_pct",
    "rh": "humidity_pct",
    "pressure": "pressure_hpa",
    "pressure_hpa": "pressure_hpa",
    "surface_pressure_mean": "pressure_hpa",
    "pressure_msl_mean": "pressure_hpa",
    "slp": "pressure_hpa",
    "stp": "pressure_hpa",
}


@dataclass(frozen=True)
class DatasetInspection:
    """Summary of raw dataset inspection before cleaning and splitting."""

    row_count: int
    column_names: List[str]
    date_min: Optional[str]
    date_max: Optional[str]
    missing_counts: Dict[str, int]
    duplicate_dates: int
    is_chronological: bool


def fetch_open_meteo_daily(
    latitude: float,
    longitude: float,
    start_date: str = "2018-01-01",
    end_date: str = "2025-12-31",
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch daily historical weather observations from Open-Meteo ERA5 Archive.

    Args:
        latitude: Location latitude in decimal degrees.
        longitude: Location longitude in decimal degrees.
        start_date: Inclusive start date (YYYY-MM-DD).
        end_date: Inclusive end date (YYYY-MM-DD).
        timeout: HTTP request timeout in seconds.

    Returns:
        DataFrame with canonical columns:
        ``date``, ``rainfall_mm``, ``temperature_c``, ``humidity_pct``, ``pressure_hpa``.
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(
            [
                "precipitation_sum",
                "temperature_2m_mean",
                "relative_humidity_2m_mean",
                "surface_pressure_mean",
            ]
        ),
        "timezone": "Asia/Kolkata",
        "format": "csv",
    }
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()

    # Open-Meteo CSV responses begin with 2 metadata rows + blank row before header.
    lines = response.text.splitlines()
    header_idx = 0
    for idx, line in enumerate(lines[:10]):
        if line.startswith("time,") or line.startswith("date,"):
            header_idx = idx
            break

    raw_df = pd.read_csv(StringIO("\n".join(lines[header_idx:])))
    return normalize_schema(raw_df)


def download_supported_datasets(
    start_date: str = "2018-01-01",
    end_date: str = "2025-12-31",
    data_dir: Path = DATA_DIR,
) -> Dict[str, Path]:
    """Download historical datasets for all configured locations into ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: Dict[str, Path] = {}
    for slug, meta in SUPPORTED_LOCATIONS.items():
        df = fetch_open_meteo_daily(
            latitude=float(meta["latitude"]),
            longitude=float(meta["longitude"]),
            start_date=start_date,
            end_date=end_date,
        )
        out_path = data_dir / str(meta["filename"])
        df.to_csv(out_path, index=False)
        saved_paths[slug] = out_path
    return saved_paths


def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names and validate presence of required weather columns.

    Raises:
        ValueError: If any required column (date, rainfall, temperature, humidity, pressure)
            cannot be resolved.
    """
    renamed: Dict[str, str] = {}
    for col in df.columns:
        key = str(col).strip().lower().replace(" ", "_")
        # Strip unit suffixes such as "precipitation_sum_(mm)" if present.
        base_key = key.split("_(")[0]
        if key in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[key]
        elif base_key in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[base_key]

    standardized = df.rename(columns=renamed).copy()
    required = [DATE_COL] + FEATURE_COLS
    missing_cols = [col for col in required if col not in standardized.columns]
    if missing_cols:
        raise ValueError(
            "CSV is missing required columns after alias mapping: "
            f"{missing_cols}. Expected equivalents for {required}."
        )

    # Keep only canonical columns in deterministic order.
    standardized = standardized[required].copy()
    for col in FEATURE_COLS:
        standardized[col] = pd.to_numeric(standardized[col], errors="coerce")
    return standardized


def load_csv_dataset(source: Union[str, Path, BytesIO]) -> pd.DataFrame:
    """Load a weather CSV file or uploaded file-like object and normalize its schema."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        raw_df = pd.read_csv(path)
    else:
        raw_df = pd.read_csv(source)
    return normalize_schema(raw_df)


def load_location_dataset(location_slug: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load the dataset for a supported location slug."""
    if location_slug not in SUPPORTED_LOCATIONS:
        raise KeyError(
            f"Unsupported location '{location_slug}'. "
            f"Available: {list(SUPPORTED_LOCATIONS.keys())}"
        )
    filepath = data_dir / str(SUPPORTED_LOCATIONS[location_slug]["filename"])
    return load_csv_dataset(filepath)


def inspect_dataset(df: pd.DataFrame) -> DatasetInspection:
    """Inspect a normalized DataFrame prior to preprocessing and model training."""
    parsed_dates = pd.to_datetime(df[DATE_COL], errors="coerce")
    valid_dates = parsed_dates.dropna()
    date_min = valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else None
    date_max = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    duplicate_dates = int(parsed_dates.duplicated().sum())
    is_chronological = bool(parsed_dates.is_monotonic_increasing)

    return DatasetInspection(
        row_count=int(len(df)),
        column_names=list(df.columns),
        date_min=date_min,
        date_max=date_max,
        missing_counts=missing_counts,
        duplicate_dates=duplicate_dates,
        is_chronological=is_chronological,
    )


def list_available_locations(data_dir: Path = DATA_DIR) -> List[str]:
    """Return location slugs whose CSV files exist in ``data_dir``."""
    available: List[str] = []
    for slug, meta in SUPPORTED_LOCATIONS.items():
        if (data_dir / str(meta["filename"])).exists():
            available.append(slug)
    return available
