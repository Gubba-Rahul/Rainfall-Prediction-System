"""Streamlit meteorological research & LSTM rainfall forecasting dashboard."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from data_loader import (
    DATA_DIR,
    DATE_COL,
    SUPPORTED_LOCATIONS,
    TARGET_COL,
    inspect_dataset,
    load_csv_dataset,
    load_location_dataset,
)
from predict import (
    ARTIFACTS_DIR,
    list_trained_locations,
    load_inference_bundle,
    predict_next_day_rainfall,
)
from preprocessing import (
    WINDOW_SIZE,
    clean_weather_dataframe,
    compute_eda_summary,
)

# Scientific meteorological research palette
BG_COLOR = "#F4F2EC"
SURFACE_COLOR = "#FFFFFF"
SIDEBAR_BG = "#263B35"
SIDEBAR_TEXT = "#F4F2EC"
SIDEBAR_MUTED = "#C5D0CB"
SIDEBAR_BORDER = "#354F47"
TEXT_PRIMARY = "#252A27"
TEXT_SECONDARY = "#737A75"
BORDER_COLOR = "#E2E2DB"
GRID_COLOR = "#ECECE6"

# Meteorological & chart accents
SAGE_PRIMARY = "#6F9F8C"
FOREST_SECONDARY = "#397B69"
FOREST_DEEP = "#263B35"
TERRACOTTA = "#B87943"
AMBER_MUTED = "#BA8442"
SLATE_CHARCOAL = "#4A524E"
NEUTRAL_GREY = "#9CA39D"
GREEN_TINT_BG = "#EEF4F1"
TERRACOTTA_TINT_BG = "#F9F3EC"

# Scientifically meaningful 5-tier rainfall intensity scale
INTENSITY_PALETTE: Dict[str, str] = {
    "No Rain": "#D6D8D2",
    "Light": "#B5CCC1",
    "Moderate": "#6F9F8C",
    "Heavy": "#397B69",
    "Extreme": "#1E4D45",
}

st.set_page_config(
    page_title="Bengaluru Rainfall Prediction System | Meteorological Research",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply restrained editorial research styling with thin borders and warm-white surfaces."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {TEXT_PRIMARY};
        }}

        .stApp {{
            background-color: {BG_COLOR};
        }}

        section[data-testid="stSidebar"] {{
            background-color: {SIDEBAR_BG};
            border-right: 1px solid {SIDEBAR_BORDER};
        }}

        section[data-testid="stSidebar"] * {{
            color: {SIDEBAR_TEXT};
        }}

        section[data-testid="stSidebar"] .stCaption,
        section[data-testid="stSidebar"] small,
        section[data-testid="stSidebar"] p {{
            color: {SIDEBAR_MUTED};
            line-height: 1.55;
        }}

        section[data-testid="stSidebar"] hr {{
            border-color: {SIDEBAR_BORDER};
            margin: 1rem 0;
        }}

        .sidebar-kicker {{
            color: #9BC0B1 !important;
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }}

        .sidebar-station {{
            color: {SIDEBAR_TEXT} !important;
            font-size: 1.08rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }}

        .sidebar-meta {{
            color: {SIDEBAR_MUTED} !important;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.78rem;
            line-height: 1.6;
        }}

        .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 2.8rem;
            max-width: 1340px;
        }}

        .header-bar {{
            background-color: {SURFACE_COLOR};
            border: 1px solid {BORDER_COLOR};
            border-top: 3px solid {FOREST_DEEP};
            border-radius: 3px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.1rem;
        }}

        .header-kicker {{
            color: {FOREST_SECONDARY};
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 0.3rem;
        }}

        .header-title {{
            color: {TEXT_PRIMARY};
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            line-height: 1.25;
            margin: 0;
        }}

        .header-subtitle {{
            color: {TEXT_SECONDARY};
            font-size: 0.88rem;
            margin-top: 0.4rem;
            margin-bottom: 0;
        }}

        .kpi-card {{
            background-color: {SURFACE_COLOR};
            border: 1px solid {BORDER_COLOR};
            border-radius: 3px;
            padding: 0.95rem 1.05rem;
            height: 100%;
        }}

        .kpi-card-highlight {{
            background-color: {SURFACE_COLOR};
            border: 1px solid #C8DAD2;
            border-top: 2px solid {FOREST_SECONDARY};
            border-radius: 3px;
            padding: 0.95rem 1.05rem;
            height: 100%;
        }}

        .kpi-label {{
            color: {TEXT_SECONDARY};
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.38rem;
        }}

        .kpi-value {{
            color: {TEXT_PRIMARY};
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.42rem;
            font-weight: 600;
            line-height: 1.2;
        }}

        .kpi-sub {{
            color: {TEXT_SECONDARY};
            font-size: 0.78rem;
            margin-top: 0.35rem;
            line-height: 1.4;
        }}

        .section-panel {{
            background-color: {SURFACE_COLOR};
            border: 1px solid {BORDER_COLOR};
            border-radius: 3px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
        }}

        .badge {{
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 2px;
            font-size: 0.71rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            border: 1px solid {BORDER_COLOR};
        }}

        .badge-historical {{
            color: {FOREST_DEEP};
            background-color: {GREEN_TINT_BG};
            border-color: #C8DAD2;
        }}

        .badge-forecast {{
            color: {FOREST_SECONDARY};
            background-color: {GREEN_TINT_BG};
            border-color: #C8DAD2;
        }}

        .badge-warn {{
            color: {TERRACOTTA};
            background-color: {TERRACOTTA_TINT_BG};
            border-color: #E5CDB8;
        }}

        .intensity-legend {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            margin-top: 0.5rem;
            font-size: 0.76rem;
            color: {TEXT_SECONDARY};
        }}

        .intensity-item {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
        }}

        .intensity-swatch {{
            width: 10px;
            height: 10px;
            border-radius: 2px;
            display: inline-block;
            border: 1px solid rgba(37, 42, 39, 0.15);
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.25rem;
            border-bottom: 1px solid {BORDER_COLOR};
            padding-bottom: 0;
        }}

        .stTabs [data-baseweb="tab"] {{
            background-color: transparent;
            color: {TEXT_SECONDARY};
            border-radius: 2px 2px 0 0;
            padding: 0.6rem 1.05rem;
            font-weight: 500;
            font-size: 0.9rem;
        }}

        .stTabs [aria-selected="true"] {{
            background-color: {SURFACE_COLOR} !important;
            color: {FOREST_DEEP} !important;
            font-weight: 600 !important;
            border-top: 2px solid {FOREST_SECONDARY} !important;
            border-left: 1px solid {BORDER_COLOR} !important;
            border-right: 1px solid {BORDER_COLOR} !important;
        }}

        h2, h3, h4, h5 {{
            color: {TEXT_PRIMARY};
            letter-spacing: -0.01em;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def configure_altair_theme(chart: alt.Chart) -> alt.Chart:
    """Apply clean scientific publication styling on crisp white chart surfaces."""
    return (
        chart.configure(background=SURFACE_COLOR)
        .configure_view(stroke=BORDER_COLOR, strokeWidth=1)
        .configure_axis(
            labelColor=TEXT_SECONDARY,
            titleColor=TEXT_PRIMARY,
            gridColor=GRID_COLOR,
            domainColor=BORDER_COLOR,
            tickColor=BORDER_COLOR,
            labelFont="IBM Plex Mono",
            titleFont="IBM Plex Sans",
            labelFontSize=10.5,
            titleFontSize=11,
            titlePadding=8,
        )
        .configure_legend(
            labelColor=TEXT_PRIMARY,
            titleColor=TEXT_SECONDARY,
            labelFont="IBM Plex Sans",
            titleFont="IBM Plex Sans",
            orient="top",
        )
        .configure_title(
            color=TEXT_PRIMARY,
            font="IBM Plex Sans",
            fontSize=13,
            fontWeight=600,
            anchor="start",
            offset=10,
        )
    )


@st.cache_resource(show_spinner=False)
def cached_load_bundle(location_slug: str):
    return load_inference_bundle(location_slug, artifacts_dir=ARTIFACTS_DIR)


@st.cache_data(show_spinner=False)
def cached_load_location_data(location_slug: str) -> pd.DataFrame:
    raw = load_location_dataset(location_slug, data_dir=DATA_DIR)
    clean_df, _ = clean_weather_dataframe(raw)
    return clean_df


@st.cache_data(show_spinner=False)
def cached_load_eval_artifacts(location_slug: str) -> Dict[str, Any]:
    eval_dir = ARTIFACTS_DIR / "eval"
    with open(eval_dir / f"{location_slug}_eval.json", "r", encoding="utf-8") as f:
        eval_json = json.load(f)
    with open(eval_dir / f"{location_slug}_history.json", "r", encoding="utf-8") as f:
        history_json = json.load(f)
    with open(eval_dir / f"{location_slug}_eda.json", "r", encoding="utf-8") as f:
        eda_json = json.load(f)
    pred_df = pd.read_csv(eval_dir / f"{location_slug}_predictions.csv")
    return {
        "eval": eval_json,
        "history": history_json,
        "eda": eda_json,
        "predictions": pred_df,
    }


def render_kpi_card(
    label: str,
    value: str,
    subtext: str,
    accent: str = TEXT_PRIMARY,
    highlight: bool = False,
) -> str:
    cls = "kpi-card-highlight" if highlight else "kpi-card"
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value" style="color:{accent};">{value}</div>'
        f'<div class="kpi-sub">{subtext}</div>'
        f"</div>"
    )


def build_trend_chart(
    df: pd.DataFrame,
    y_col: str,
    title: str,
    y_label: str,
    color: str,
    chart_type: str = "line",
) -> alt.Chart:
    plot_df = df[[DATE_COL, y_col]].copy()
    plot_df[DATE_COL] = pd.to_datetime(plot_df[DATE_COL])
    base = alt.Chart(plot_df).properties(title=title, height=275)
    tooltip = [
        alt.Tooltip(f"{DATE_COL}:T", title="Date", format="%Y-%m-%d"),
        alt.Tooltip(f"{y_col}:Q", title=y_label, format=".2f"),
    ]
    if chart_type == "bar":
        mark = base.mark_bar(color=color, opacity=0.9)
    else:
        mark = base.mark_line(color=color, strokeWidth=1.7)
    chart = mark.encode(
        x=alt.X(f"{DATE_COL}:T", title="Date"),
        y=alt.Y(f"{y_col}:Q", title=y_label),
        tooltip=tooltip,
    ).interactive()
    return configure_altair_theme(chart)


def build_actual_vs_pred_chart(pred_df: pd.DataFrame) -> alt.Chart:
    """Plot actual rainfall (dark forest-green solid) vs predicted (terracotta dashed)."""
    plot_df = pred_df.copy()
    plot_df["date"] = pd.to_datetime(plot_df["date"])
    melted = plot_df.melt(
        id_vars=["date"],
        value_vars=["actual_mm", "predicted_lstm_mm"],
        var_name="Series",
        value_name="Rainfall (mm)",
    )
    melted["Series"] = melted["Series"].replace(
        {
            "actual_mm": "Observed Rainfall (Actual)",
            "predicted_lstm_mm": "LSTM Predicted Rainfall",
        }
    )
    chart = (
        alt.Chart(melted)
        .mark_line(strokeWidth=1.85)
        .encode(
            x=alt.X("date:T", title="Test Split Date"),
            y=alt.Y("Rainfall (mm):Q", title="Rainfall (mm)"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=["Observed Rainfall (Actual)", "LSTM Predicted Rainfall"],
                    range=[FOREST_DEEP, TERRACOTTA],
                ),
            ),
            strokeDash=alt.StrokeDash(
                "Series:N",
                scale=alt.Scale(
                    domain=["Observed Rainfall (Actual)", "LSTM Predicted Rainfall"],
                    range=[[1, 0], [5, 4]],
                ),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                alt.Tooltip("Series:N", title="Series"),
                alt.Tooltip("Rainfall (mm):Q", format=".2f"),
            ],
        )
        .properties(
            title="Actual vs. Predicted Next-Day Rainfall (Out-of-Sample Test Split)",
            height=320,
        )
        .interactive()
    )
    return configure_altair_theme(chart)


def build_correlation_heatmap(corr_dict: Dict[str, Dict[str, float]]) -> alt.Chart:
    labels = {
        "rainfall_mm": "Rainfall (mm)",
        "temperature_c": "Temperature (°C)",
        "humidity_pct": "Humidity (%)",
        "pressure_hpa": "Pressure (hPa)",
    }
    rows: List[Dict[str, Any]] = []
    for f1, sub in corr_dict.items():
        for f2, val in sub.items():
            rows.append(
                {
                    "Feature X": labels.get(f1, f1),
                    "Feature Y": labels.get(f2, f2),
                    "Correlation": round(float(val), 3),
                }
            )
    corr_df = pd.DataFrame(rows)
    base = alt.Chart(corr_df).encode(
        x=alt.X("Feature X:N", title=None),
        y=alt.Y("Feature Y:N", title=None),
    )
    rects = base.mark_rect(stroke=SURFACE_COLOR, strokeWidth=1.5).encode(
        color=alt.Color(
            "Correlation:Q",
            scale=alt.Scale(domain=[-1, 0, 1], range=[TERRACOTTA, "#F7F6F2", FOREST_SECONDARY]),
        ),
        tooltip=["Feature X", "Feature Y", alt.Tooltip("Correlation:Q", format=".3f")],
    )
    text = base.mark_text(fontSize=12, fontWeight="bold", font="IBM Plex Mono").encode(
        text=alt.Text("Correlation:Q", format=".2f"),
        color=alt.condition(
            "abs(datum.Correlation) > 0.55",
            alt.value("#FFFFFF"),
            alt.value(TEXT_PRIMARY),
        ),
    )
    chart = (rects + text).properties(
        title="Meteorological Feature Correlation Matrix (Pearson r)",
        height=300,
    )
    return configure_altair_theme(chart)


def render_intensity_legend() -> str:
    """Render the 5-tier meteorological rainfall intensity color key."""
    tiers = [
        ("No Rain (<0.1 mm)", INTENSITY_PALETTE["No Rain"]),
        ("Light (0.1–15.5 mm)", INTENSITY_PALETTE["Light"]),
        ("Moderate (15.6–64.4 mm)", INTENSITY_PALETTE["Moderate"]),
        ("Heavy (64.5–115.5 mm)", INTENSITY_PALETTE["Heavy"]),
        ("Extreme (>115.5 mm)", INTENSITY_PALETTE["Extreme"]),
    ]
    items = "".join(
        f'<span class="intensity-item">'
        f'<span class="intensity-swatch" style="background-color:{hex_c};"></span>{label}'
        f"</span>"
        for label, hex_c in tiers
    )
    return f'<div class="intensity-legend">{items}</div>'


def main() -> None:
    inject_custom_css()

    trained_locations = list_trained_locations(ARTIFACTS_DIR)
    if not trained_locations:
        st.error(
            "No trained LSTM models were found in `artifacts/models/`. "
            "Run `python train.py --download` first to prepare datasets and trained models."
        )
        st.stop()

    selected_slug = "bengaluru"
    if selected_slug not in trained_locations:
        st.error(
            "Trained LSTM model for Bengaluru was not found in `artifacts/models/`. "
            "Run `python train.py` first to train and save the Bengaluru model."
        )
        st.stop()

    loc_meta = SUPPORTED_LOCATIONS[selected_slug]

    # Deep forest-green sidebar (fixed station: Bengaluru, India)
    with st.sidebar:
        st.markdown('<div class="sidebar-kicker">Observation Station</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="sidebar-station">{loc_meta["display_name"]}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sidebar-meta">'
            f'LAT {loc_meta["latitude"]}°N &nbsp;|&nbsp; LON {loc_meta["longitude"]}°E<br>'
            f'ARCHIVE: 2018–2025 Daily ERA5'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown('<div class="sidebar-kicker">Model Architecture</div>', unsafe_allow_html=True)
        st.caption(
            "Stacked LSTM (32 → Dropout 0.2 → 16 → Dense)\n\n"
            "Lookback Horizon: 30 consecutive days\n\n"
            "Predictors: Rainfall, Temperature, Relative Humidity, Surface Pressure\n\n"
            "Chronological Split: 70% Train / 15% Val / 15% Test\n\n"
            "Inference: Saved CPU weights (zero startup retraining)"
        )

        st.markdown("---")
        st.markdown('<div class="sidebar-kicker">Scientific Scope</div>', unsafe_allow_html=True)
        st.caption(
            "Academic time-series forecast derived solely from 30-day surface station history "
            "for Bengaluru. Not intended for operational severe-weather warnings."
        )

    # Load pre-trained bundle and artifacts (zero retraining in app)
    model, scaler_bundle = cached_load_bundle(selected_slug)
    clean_df = cached_load_location_data(selected_slug)
    artifacts = cached_load_eval_artifacts(selected_slug)
    eval_data = artifacts["eval"]
    history_data = artifacts["history"]
    pred_df = artifacts["predictions"]
    eda_data = artifacts["eda"]

    # Default forecast from latest 30-day historical window
    latest_forecast = predict_next_day_rainfall(
        clean_df=clean_df,
        location_slug=selected_slug,
        model=model,
        scaler_bundle=scaler_bundle,
    )

    # ------------------------------------------------------------------
    # Section 1: Overview Header & KPI Cards
    # ------------------------------------------------------------------
    loc_meta = eval_data.get("location_meta", loc_meta)
    st.markdown(
        f"""
        <div class="header-bar">
            <div class="header-kicker">Meteorological Time-Series Analysis · CPU LSTM Regression</div>
            <h1 class="header-title">Bengaluru Rainfall Prediction System</h1>
            <p class="header-subtitle">
                Station: <strong>{loc_meta.get('display_name', 'Bengaluru, India')}</strong>
                &nbsp;·&nbsp; Source: {loc_meta.get('source', 'Historical Station CSV')}
                &nbsp;·&nbsp; Record Count: {len(clean_df):,} daily observations
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(
            render_kpi_card(
                "Latest Observation",
                latest_forecast.latest_observation_date,
                f"Observed rain: {latest_forecast.latest_observed_rainfall_mm:.2f} mm",
                accent=TEXT_PRIMARY,
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_card(
                "Predicted Next-Day Rain",
                f"{latest_forecast.predicted_rainfall_mm:.2f} mm",
                f"Forecast ({latest_forecast.forecast_date}): {latest_forecast.intensity_category}",
                accent=FOREST_SECONDARY,
                highlight=True,
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_card(
                "Historical Daily Mean",
                f"{eda_data['mean_rainfall_mm']:.2f} mm",
                f"Rainy days: {eda_data['rainy_day_pct']:.1f}% ({eda_data['rainy_days']}/{eda_data['total_days']})",
                accent=TEXT_PRIMARY,
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_card(
                "Test RMSE",
                f"{eval_data['lstm']['rmse']:.2f} mm",
                f"Persistence: {eval_data['persistence']['rmse']:.2f} mm",
                accent=FOREST_SECONDARY,
                highlight=True,
            ),
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            render_kpi_card(
                "Test MAE",
                f"{eval_data['lstm']['mae']:.2f} mm",
                f"Persistence: {eval_data['persistence']['mae']:.2f} mm",
                accent=TEXT_PRIMARY,
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    tab_forecast, tab_weather, tab_performance, tab_interface = st.tabs(
        [
            "Rainfall Forecast",
            "Weather Analysis",
            "Model Performance",
            "Prediction Interface",
        ]
    )

    # ------------------------------------------------------------------
    # Section 2: Rainfall Forecast
    # ------------------------------------------------------------------
    with tab_forecast:
        f_col1, f_col2 = st.columns([1.08, 2.22])
        with f_col1:
            intensity_hex = INTENSITY_PALETTE.get(latest_forecast.intensity_category, FOREST_SECONDARY)
            intensity_text_color = (
                TERRACOTTA
                if latest_forecast.intensity_category in ("Moderate", "Heavy")
                else FOREST_SECONDARY
            )
            st.markdown(
                f"""
                <div class="section-panel" style="border-top: 2px solid {FOREST_SECONDARY};">
                    <span class="badge badge-forecast">Next-Day Forecast</span>
                    <h3 style="margin: 0.65rem 0 0.15rem 0; color:{TEXT_PRIMARY}; font-weight:600;">
                        {latest_forecast.forecast_date}
                    </h3>
                    <div style="font-size:2.15rem; font-weight:600; font-family:'IBM Plex Mono', monospace; color:{FOREST_DEEP};">
                        {latest_forecast.predicted_rainfall_mm:.2f} mm
                    </div>
                    <p style="margin:0.45rem 0 0.85rem 0; color:{TEXT_SECONDARY}; font-size:0.86rem;">
                        Intensity Classification:
                        <span style="display:inline-flex; align-items:center; gap:0.35rem; font-weight:600; color:{intensity_text_color};">
                            <span class="intensity-swatch" style="background-color:{intensity_hex};"></span>
                            {latest_forecast.intensity_category}
                        </span>
                    </p>
                    <hr style="border-color:{BORDER_COLOR}; margin:0.75rem 0;">
                    <div style="font-size:0.82rem; color:{TEXT_SECONDARY}; line-height:1.6;">
                        <strong style="color:{TEXT_PRIMARY};">Historical Input Window ({WINDOW_SIZE} days):</strong><br>
                        <span style="font-family:'IBM Plex Mono', monospace;">
                            {latest_forecast.window_start_date} → {latest_forecast.latest_observation_date}
                        </span><br>
                        <strong style="color:{TEXT_PRIMARY};">Last Observed Day Rainfall:</strong>
                        <span style="font-family:'IBM Plex Mono', monospace;">
                            {latest_forecast.latest_observed_rainfall_mm:.2f} mm
                        </span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="section-panel" style="padding: 0.85rem 1rem;">
                    <div style="font-size:0.76rem; font-weight:600; text-transform:uppercase; letter-spacing:0.05em; color:{TEXT_SECONDARY};">
                        Rainfall Intensity Color Scale
                    </div>
                    {render_intensity_legend()}
                </div>
                """,
                unsafe_allow_html=True,
            )

        with f_col2:
            st.altair_chart(build_actual_vs_pred_chart(pred_df), width="stretch")

        st.markdown("#### Historical Daily Rainfall Trend")
        days_filter = st.radio(
            "Historical Display Window",
            options=["Last 180 Days", "Last 365 Days", "Full Archive"],
            horizontal=True,
            index=1,
            key="hist_rain_window",
        )
        if days_filter == "Last 180 Days":
            hist_slice = clean_df.tail(180)
        elif days_filter == "Last 365 Days":
            hist_slice = clean_df.tail(365)
        else:
            hist_slice = clean_df
        st.altair_chart(
            build_trend_chart(
                hist_slice,
                "rainfall_mm",
                f"Historical Observed Rainfall ({days_filter})",
                "Rainfall (mm)",
                SAGE_PRIMARY,
                chart_type="bar",
            ),
            width="stretch",
        )

    # ------------------------------------------------------------------
    # Section 3: Weather Analysis
    # ------------------------------------------------------------------
    with tab_weather:
        st.markdown(
            '<span class="badge badge-historical">Historical Station Observations</span>',
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

        w_days = st.slider(
            "Days Displayed for Meteorological Trends",
            min_value=90,
            max_value=int(len(clean_df)),
            value=min(365, int(len(clean_df))),
            step=30,
        )
        w_slice = clean_df.tail(w_days)

        wc1, wc2 = st.columns(2)
        with wc1:
            st.altair_chart(
                build_trend_chart(
                    w_slice,
                    "temperature_c",
                    "Daily Mean Temperature Trend",
                    "Temperature (°C)",
                    AMBER_MUTED,
                ),
                width="stretch",
            )
            st.altair_chart(
                build_trend_chart(
                    w_slice,
                    "pressure_hpa",
                    "Surface Atmospheric Pressure Trend",
                    "Pressure (hPa)",
                    SLATE_CHARCOAL,
                ),
                width="stretch",
            )
        with wc2:
            st.altair_chart(
                build_trend_chart(
                    w_slice,
                    "humidity_pct",
                    "Daily Mean Relative Humidity Trend",
                    "Relative Humidity (%)",
                    SAGE_PRIMARY,
                ),
                width="stretch",
            )
            rain_only = clean_df[clean_df["rainfall_mm"] > 0.1].copy()
            hist_chart = (
                alt.Chart(rain_only)
                .mark_bar(color=SAGE_PRIMARY, stroke=SURFACE_COLOR, strokeWidth=0.6)
                .encode(
                    x=alt.X(
                        "rainfall_mm:Q",
                        bin=alt.Bin(maxbins=30),
                        title="Daily Rainfall on Rainy Days (mm)",
                    ),
                    y=alt.Y("count():Q", title="Day Count"),
                    tooltip=[alt.Tooltip("count():Q", title="Days")],
                )
                .properties(
                    title=f"Rainfall Distribution (Rainy Days > 0.1 mm: {len(rain_only):,} of {len(clean_df):,})",
                    height=275,
                )
            )
            st.altair_chart(configure_altair_theme(hist_chart), width="stretch")

        cc1, cc2 = st.columns([1.2, 1.0])
        with cc1:
            st.altair_chart(
                build_correlation_heatmap(eda_data["correlation_matrix"]),
                width="stretch",
            )
        with cc2:
            monthly_df = pd.DataFrame(eda_data["monthly_rainfall"])
            month_chart = (
                alt.Chart(monthly_df)
                .mark_bar(color=FOREST_SECONDARY, opacity=0.92)
                .encode(
                    x=alt.X("month:O", title="Calendar Month (1–12)"),
                    y=alt.Y("mean:Q", title="Mean Daily Rainfall (mm)"),
                    tooltip=[
                        alt.Tooltip("month:O", title="Month"),
                        alt.Tooltip("mean:Q", title="Mean (mm)", format=".2f"),
                        alt.Tooltip("max:Q", title="Max Day (mm)", format=".2f"),
                    ],
                )
                .properties(title="Climatological Monthly Mean Daily Rainfall", height=300)
            )
            st.altair_chart(configure_altair_theme(month_chart), width="stretch")

    # ------------------------------------------------------------------
    # Section 4: Model Performance
    # ------------------------------------------------------------------
    with tab_performance:
        lstm_m = eval_data["lstm"]
        pers_m = eval_data["persistence"]

        pm1, pm2, pm3, pm4 = st.columns(4)
        with pm1:
            st.markdown(
                render_kpi_card(
                    "LSTM RMSE",
                    f"{lstm_m['rmse']:.4f} mm",
                    f"Persistence: {pers_m['rmse']:.4f} mm",
                    FOREST_SECONDARY,
                    highlight=True,
                ),
                unsafe_allow_html=True,
            )
        with pm2:
            st.markdown(
                render_kpi_card(
                    "LSTM MAE",
                    f"{lstm_m['mae']:.4f} mm",
                    f"Persistence: {pers_m['mae']:.4f} mm",
                    FOREST_SECONDARY,
                    highlight=True,
                ),
                unsafe_allow_html=True,
            )
        with pm3:
            st.markdown(
                render_kpi_card(
                    "LSTM R² Score",
                    f"{lstm_m['r2']:.4f}",
                    f"Persistence R²: {pers_m['r2']:.4f}",
                    TEXT_PRIMARY,
                ),
                unsafe_allow_html=True,
            )
        with pm4:
            imp = eval_data["rmse_improvement_vs_persistence_pct"]
            imp_color = FOREST_SECONDARY if imp >= 0 else TERRACOTTA
            st.markdown(
                render_kpi_card(
                    "RMSE vs. Persistence",
                    f"{imp:+.2f}%",
                    f"Test sequences: {eval_data['n_test_samples']}",
                    imp_color,
                    highlight=imp >= 0,
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

        pc1, pc2 = st.columns(2)
        with pc1:
            loss_df = pd.DataFrame(
                {
                    "Epoch": list(range(1, len(history_data["loss"]) + 1)),
                    "Training Loss (MSE)": history_data["loss"],
                    "Validation Loss (MSE)": history_data["val_loss"],
                }
            ).melt(id_vars=["Epoch"], var_name="Split", value_name="MSE Loss")
            loss_chart = (
                alt.Chart(loss_df)
                .mark_line(strokeWidth=1.9)
                .encode(
                    x=alt.X("Epoch:Q", title="Training Epoch"),
                    y=alt.Y("MSE Loss:Q", title="Mean Squared Error (Scaled)"),
                    color=alt.Color(
                        "Split:N",
                        scale=alt.Scale(
                            domain=["Training Loss (MSE)", "Validation Loss (MSE)"],
                            range=[FOREST_SECONDARY, TERRACOTTA],
                        ),
                    ),
                    strokeDash=alt.StrokeDash(
                        "Split:N",
                        scale=alt.Scale(
                            domain=["Training Loss (MSE)", "Validation Loss (MSE)"],
                            range=[[1, 0], [5, 4]],
                        ),
                    ),
                    tooltip=["Epoch", "Split", alt.Tooltip("MSE Loss:Q", format=".5f")],
                )
                .properties(title="Training vs. Validation Loss Curve", height=290)
            )
            st.altair_chart(configure_altair_theme(loss_chart), width="stretch")

        with pc2:
            comp_df = pd.DataFrame(
                [
                    {"Model": "LSTM", "Metric": "RMSE (mm)", "Value": lstm_m["rmse"]},
                    {"Model": "Persistence Baseline", "Metric": "RMSE (mm)", "Value": pers_m["rmse"]},
                    {"Model": "LSTM", "Metric": "MAE (mm)", "Value": lstm_m["mae"]},
                    {"Model": "Persistence Baseline", "Metric": "MAE (mm)", "Value": pers_m["mae"]},
                ]
            )
            comp_chart = (
                alt.Chart(comp_df)
                .mark_bar()
                .encode(
                    x=alt.X("Metric:N", title=None),
                    y=alt.Y("Value:Q", title="Error (mm) — Lower is Better"),
                    xOffset="Model:N",
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(
                            domain=["LSTM", "Persistence Baseline"],
                            range=[FOREST_SECONDARY, NEUTRAL_GREY],
                        ),
                    ),
                    tooltip=["Model", "Metric", alt.Tooltip("Value:Q", format=".4f")],
                )
                .properties(title="LSTM vs. Persistence Baseline (Test Split)", height=290)
            )
            st.altair_chart(configure_altair_theme(comp_chart), width="stretch")

        ec1, ec2 = st.columns(2)
        with ec1:
            err_hist = (
                alt.Chart(pred_df)
                .mark_bar(color=SAGE_PRIMARY, stroke=SURFACE_COLOR, strokeWidth=0.6)
                .encode(
                    x=alt.X(
                        "error_mm:Q",
                        bin=alt.Bin(maxbins=30),
                        title="Prediction Residual (Predicted − Actual, mm)",
                    ),
                    y=alt.Y("count():Q", title="Test Days"),
                    tooltip=[alt.Tooltip("count():Q", title="Days")],
                )
                .properties(title="Prediction Error Distribution", height=265)
            )
            st.altair_chart(configure_altair_theme(err_hist), width="stretch")

        with ec2:
            breakdown_df = pd.DataFrame(eval_data["intensity_breakdown"])
            st.markdown("##### Rainfall Intensity Breakdown (Test Split)")
            st.dataframe(breakdown_df, width="stretch", hide_index=True)

        st.markdown(
            f"""
            <div class="section-panel">
                <strong style="color:{TEXT_PRIMARY};">Dataset &amp; Model Limitations (Scientific Disclosure)</strong>
                <ul style="color:{TEXT_SECONDARY}; font-size:0.86rem; margin-top:0.45rem; margin-bottom:0; line-height:1.55;">
                    <li><strong>Source Data:</strong> Historical daily ERA5 reanalysis observations (2018–2025) from Open-Meteo Archive; reanalysis grids smooth localized convective cloudbursts compared to rain-gauge point measurements.</li>
                    <li><strong>Predictor Scope:</strong> Uses only 30 days of local surface rainfall, 2m temperature, relative humidity, and surface pressure; lacks upper-air wind shear, sea-surface temperature anomalies, and radar/satellite imagery.</li>
                    <li><strong>Extreme Event Attenuation:</strong> MSE regression on zero-inflated daily rainfall tends to underpredict rare extreme heavy-rain spikes.</li>
                    <li><strong>Chronological Split:</strong> 70% train / 15% validation / 15% test with scalers fitted strictly on training data ({eval_data['split_sizes']['train_rows']} train, {eval_data['split_sizes']['val_rows']} val, {eval_data['split_sizes']['test_rows']} test days).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # Section 5: Prediction Interface & CSV Inspection
    # ------------------------------------------------------------------
    with tab_interface:
        st.markdown("#### Historical Replay & Next-Day Inference")
        st.caption(
            "Select any cutoff observation date (with at least 30 prior days) to verify that "
            "predictions use strictly historical data without peeking at future observations."
        )

        date_options = clean_df[DATE_COL].dt.strftime("%Y-%m-%d").tolist()
        min_idx = WINDOW_SIZE - 1
        selected_cutoff = st.select_slider(
            "Observation Cutoff Date (30-day window ends on this date)",
            options=date_options[min_idx:],
            value=date_options[-1],
        )
        cutoff_idx = date_options.index(selected_cutoff) + 1

        replay_forecast = predict_next_day_rainfall(
            clean_df=clean_df,
            location_slug=selected_slug,
            model=model,
            scaler_bundle=scaler_bundle,
            end_index=cutoff_idx,
        )

        # Look up actual observed rainfall for forecast_date ONLY if it exists in history
        actual_next_row = clean_df[
            clean_df[DATE_COL].dt.strftime("%Y-%m-%d") == replay_forecast.forecast_date
        ]
        actual_next_str = (
            f"{float(actual_next_row[TARGET_COL].iloc[0]):.2f} mm (Historical Verification)"
            if not actual_next_row.empty
            else "Not yet observed (Out-of-sample future date)"
        )

        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            st.markdown(
                render_kpi_card(
                    "Forecast Target Date",
                    replay_forecast.forecast_date,
                    f"Window: {replay_forecast.window_start_date} → {replay_forecast.latest_observation_date}",
                    TEXT_PRIMARY,
                ),
                unsafe_allow_html=True,
            )
        with rc2:
            st.markdown(
                render_kpi_card(
                    "LSTM Predicted Rainfall",
                    f"{replay_forecast.predicted_rainfall_mm:.2f} mm",
                    f"Intensity: {replay_forecast.intensity_category}",
                    FOREST_SECONDARY,
                    highlight=True,
                ),
                unsafe_allow_html=True,
            )
        with rc3:
            st.markdown(
                render_kpi_card(
                    "Ground Truth Check",
                    actual_next_str.split(" (")[0],
                    actual_next_str,
                    FOREST_DEEP if not actual_next_row.empty else TEXT_SECONDARY,
                ),
                unsafe_allow_html=True,
            )

        st.markdown("##### 30-Day Historical Input Sequence Used for Prediction")
        window_preview = clean_df.iloc[cutoff_idx - WINDOW_SIZE : cutoff_idx].copy()
        window_preview[DATE_COL] = window_preview[DATE_COL].dt.strftime("%Y-%m-%d")
        st.dataframe(window_preview, width="stretch", hide_index=True)

        st.markdown("---")
        st.markdown("#### Custom CSV Dataset Inspection & Exploratory Analysis")
        st.caption(
            "Upload a historical weather CSV (e.g., from NOAA NCEI, IMD, or Open-Meteo) with columns "
            "`date`, `rainfall_mm`, `temperature_c`, `humidity_pct`, `pressure_hpa` (or standard aliases)."
        )
        uploaded_file = st.file_uploader("Upload Weather CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                raw_uploaded = load_csv_dataset(uploaded_file)
                inspect_dataset(raw_uploaded)
                cleaned_up, clean_rep = clean_weather_dataframe(raw_uploaded)
                eda_up = compute_eda_summary(cleaned_up)

                st.success(
                    f"Validated CSV: {clean_rep.final_rows} clean rows "
                    f"({clean_rep.date_start} to {clean_rep.date_end}), "
                    f"{clean_rep.duplicates_removed} duplicates removed, "
                    f"{clean_rep.missing_values_filled} missing values imputed."
                )

                up1, up2, up3 = st.columns(3)
                up1.metric("Total Days", eda_up["total_days"])
                up2.metric("Mean Daily Rain (mm)", eda_up["mean_rainfall_mm"])
                up3.metric("Max Daily Rain (mm)", eda_up["max_rainfall_mm"])

                st.dataframe(cleaned_up.tail(15), width="stretch", hide_index=True)
                st.warning(
                    "Note: To train a dedicated model for this uploaded CSV instead of applying "
                    "Bengaluru weights, run `python train.py --csv your_file.csv --custom-name custom_station`."
                )

                if len(cleaned_up) >= WINDOW_SIZE and st.button(
                    "Run Exploratory Next-Day Prediction Using Bengaluru Model"
                ):
                    custom_pred = predict_next_day_rainfall(
                        clean_df=cleaned_up,
                        location_slug="bengaluru_on_uploaded_csv",
                        model=model,
                        scaler_bundle=scaler_bundle,
                    )
                    st.info(
                        f"Exploratory forecast for **{custom_pred.forecast_date}**: "
                        f"**{custom_pred.predicted_rainfall_mm:.2f} mm** ({custom_pred.intensity_category}). "
                        "Caution: Scalers and LSTM weights reflect Bengaluru, India climatology."
                    )
            except Exception as exc:
                st.error(f"Could not process uploaded CSV: {exc}")


if __name__ == "__main__":
    main()
