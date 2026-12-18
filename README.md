# Bengaluru Rainfall Prediction System (LSTM)

A lightweight, CPU-optimized next-day rainfall forecasting application for **Bengaluru, India**, built with TensorFlow/Keras (CPU) and an interactive Streamlit meteorological analytics dashboard.

---

## 1. Project Objective

Predict **next-day surface rainfall (mm)** for Bengaluru (`12.9716°N, 77.5946°E`) using the preceding **30 consecutive days** of daily meteorological observations:

- **Historical Rainfall** (`rainfall_mm`)
- **Daily Mean Temperature** (`temperature_c`)
- **Daily Mean Relative Humidity** (`humidity_pct`)
- **Daily Mean Surface Pressure** (`pressure_hpa`)

This is formulated as a time-series regression problem using strictly past observations (`[t-29, ..., t]` → `rainfall(t+1)`).

---

## 2. Dataset & Preprocessing

- **Source**: [Open-Meteo Historical Weather Archive](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 Reanalysis)
- **Location**: Bengaluru, India (`12.9716°N, 77.5946°E`, `Asia/Kolkata` timezone)
- **Coverage**: `2018-01-01` to `2025-12-31` (`2,922` daily records)
- **Cleaning & Leakage Prevention**:
  1. Chronological sorting (`date` ascending) and duplicate date removal.
  2. Physical domain clipping (`rainfall_mm >= 0`, `0 <= humidity_pct <= 100`) and linear temporal interpolation if gaps occur.
  3. Chronological split: **70% Training** (`2,045` days / `2,015` sequences) · **15% Validation** (`438` days / `408` sequences) · **15% Testing** (`439` days / `409` sequences).
  4. `MinMaxScaler` instances for features and target are fitted **exclusively on the training split** and saved to `artifacts/scalers/bengaluru_scalers.joblib`.

### Obtaining Custom / Alternative Weather Datasets

You can inspect custom daily weather CSV files in the dashboard's **Prediction Interface** tab or retrain locally via CLI (`python train.py --csv path/to/file.csv --custom-name my_station`). Supported sources include:

- **NOAA NCEI Daily Summaries**: Query `https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries&...&format=csv`
- **India Meteorological Department (IMD)**: Export station daily summaries formatted with `date`, `rainfall_mm`, `temperature_c`, `humidity_pct`, `pressure_hpa`.
- **Open-Meteo Archive API**: Fetch daily `precipitation_sum`, `temperature_2m_mean`, `relative_humidity_2m_mean`, `surface_pressure_mean` as CSV.

---

## 3. Model Architecture & Hardware Optimization

Designed specifically for **CPU-only execution on 4 GB RAM laptops** (e.g., Intel Core i3 12th Gen, no GPU):

- **Input**: `(30, 4)` sequence tensor
- **Layer 1**: `LSTM(32, return_sequences=True)`
- **Regularization**: `Dropout(0.2)`
- **Layer 2**: `LSTM(16, return_sequences=False)`
- **Head**: `Dense(8, activation="relu")` → `Dense(1, activation="linear")`
- **Training Config**: `Adam(lr=0.001)`, `MSE` loss, `batch_size=16`, `max_epochs=40`, `EarlyStopping(patience=7, restore_best_weights=True)`, and `ModelCheckpoint`.
- **Non-Negative Output**: Inverse-transformed predictions are clipped at `0.0 mm`.
- **Pre-Trained Serving**: `app.py` loads `artifacts/models/bengaluru_lstm.keras` and `artifacts/scalers/bengaluru_scalers.joblib` once via `@st.cache_resource`—never retraining on startup.

---

## 4. Verified Evaluation Results (Bengaluru Test Split)

Evaluated on `409` out-of-sample test sequences (`~last 15%` of `2018–2025`):

| Model | RMSE (mm) | MAE (mm) | R² Score |
| --- | ---: | ---: | ---: |
| **Stacked LSTM (32 → 16)** | **4.3649** | **2.3734** | **0.2666** |
| Persistence Baseline (`ŷ(t+1) = y(t)`) | 5.3028 | 2.5790 | -0.0824 |

- **RMSE Improvement over Persistence**: `+17.69%`
- **Epochs Executed**: `37` (early stopping restored best checkpoint from epoch `30`, validation loss `0.003561`).

Diagnostic artifacts saved in `artifacts/eval/`:
- `bengaluru_eval.json`, `bengaluru_history.json`, `bengaluru_eda.json`, `bengaluru_predictions.csv`
- Plots under `artifacts/eval/plots/bengaluru/`: actual vs. predicted, loss curve, historical rainfall, error analysis, and intensity analysis.

---

## 5. Project Structure

```text
rainfall-prediction-lstm/
├── .streamlit/
│   └── config.toml                # Dark meteorological UI theme
├── artifacts/
│   ├── models/
│   │   └── bengaluru_lstm.keras   # Trained CPU LSTM model
│   ├── scalers/
│   │   └── bengaluru_scalers.joblib
│   └── eval/
│       ├── bengaluru_eval.json
│       ├── bengaluru_history.json
│       ├── bengaluru_eda.json
│       ├── bengaluru_predictions.csv
│       └── plots/bengaluru/*.png
├── data/
│   └── bengaluru_weather.csv      # 2018–2025 ERA5 historical weather (2,922 rows)
├── tests/
│   ├── test_pipeline.py
│   └── test_predict.py
├── app.py                         # Streamlit dashboard (Bengaluru)
├── data_loader.py                 # Dataset loading, Open-Meteo client, schema checks
├── evaluate.py                    # Metrics, persistence baseline, IMD intensity & plots
├── predict.py                     # Saved model inference & zero-leakage windowing
├── preprocessing.py               # Cleaning, 70/15/15 split, train-only scaling, EDA
├── train.py                       # CPU training CLI
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 6. Local Setup & Running

```bash
# 1. Install minimal CPU dependencies
pip install -r requirements.txt

# 2. (Optional) Re-run automated tests
pytest -v

# 3. (Optional) Retrain Bengaluru model from existing CSV
python train.py --location bengaluru

# 4. Launch Streamlit dashboard
streamlit run app.py
```

---

## 7. Deployment (GitHub + Streamlit Community Cloud)

1. **Push to GitHub**:
   Ensure `data/bengaluru_weather.csv`, `artifacts/models/bengaluru_lstm.keras`, `artifacts/scalers/bengaluru_scalers.joblib`, and `artifacts/eval/` are committed alongside the Python source files, `.streamlit/config.toml`, and `requirements.txt`.
   *(Total repository artifact size is under a few megabytes, well within GitHub and Streamlit Community Cloud limits.)*
2. **Deploy on Streamlit Community Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
   - Click **New app** → select your repository and branch.
   - Set **Main file path** to `app.py`.
   - Click **Deploy**. Streamlit Community Cloud installs `requirements.txt` (`tensorflow-cpu`, `streamlit`, `pandas`, `scikit-learn`, `altair`, etc.) and launches the dashboard using the pre-trained Bengaluru model with zero training overhead.

---

## 8. Scientific & Dataset Limitations

- **Reanalysis vs. Rain Gauge**: Open-Meteo ERA5 provides gridded reanalysis estimates (~9–28 km grid), which smooth localized convective cloudbursts compared to individual rain-gauge point sensors.
- **Input Feature Horizon**: Predictions rely exclusively on 30 days of local surface variables (rain, temperature, humidity, pressure) without upper-air winds, synoptic charts, Doppler radar, or satellite cloud imagery.
- **MSE Regression Attenuation**: Because daily rainfall is zero-inflated and right-skewed, MSE optimization favors conservative predictions and underestimates rare heavy-rain extremes.
- **Not Operational**: Built strictly for academic demonstration and time-series forecasting education; do not use for severe-weather warnings or operational hydrology.
