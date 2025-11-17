import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import requests
from datetime import datetime, timedelta

# ============== CONFIG ==============
DATA_AQ = os.path.join("data", "air_quality.csv")
DATA_SYM = os.path.join("data", "symptoms.csv")
MODEL_PATH = os.path.join("model", "aq_health_model.pkl")

OPENWEATHER_API_KEY = "731609c3afaf103cbc67d8a37c251599"

CITY_COORDS = {
    "Delhi":        (28.7041, 77.1025),
    "Ghaziabad":    (28.6692, 77.4538),
    "Noida":        (28.5355, 77.3910),
    "Faridabad":    (28.4089, 77.3178),
    "Gurugram":     (28.4595, 77.0266),
    "Kanpur":       (26.4499, 80.3319),
    "Lucknow":      (26.8467, 80.9462),
    "Varanasi":     (25.3176, 82.9739),
    "Patna":        (25.5941, 85.1376),
    "Muzaffarpur":  (26.1209, 85.3647),
}

# ============== PAGE CONFIG ==============
st.set_page_config(
    page_title="Air Quality & Health Correlation Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============== DATA & MODEL HELPERS ==============

@st.cache_data
def load_data():
    """
    Load AQI + symptoms CSV and merge on date (+ city if available).
    Handles:
      - tab or comma separated files
      - symptoms.csv with / without 'city'
      - dd-mm-yyyy dates
    """

    # auto-detect delimiter
    aq = pd.read_csv(DATA_AQ, sep=None, engine="python")
    sym = pd.read_csv(DATA_SYM, sep=None, engine="python")

    # Drop possible index columns
    if aq.columns[0].lower().startswith("unnamed"):
        aq = aq.drop(columns=[aq.columns[0]])
    if sym.columns[0].lower().startswith("unnamed"):
        sym = sym.drop(columns=[sym.columns[0]])

    # Ensure 'date' column name
    if "date" not in aq.columns:
        aq = aq.rename(columns={aq.columns[0]: "date"})
    if "date" not in sym.columns:
        sym = sym.rename(columns={sym.columns[0]: "date"})

    # Parse dates (supports dd-mm-yyyy)
    aq["date"] = pd.to_datetime(aq["date"], dayfirst=True, errors="coerce")
    sym["date"] = pd.to_datetime(sym["date"], dayfirst=True, errors="coerce")

    # Remove invalid dates
    aq = aq.dropna(subset=["date"])
    sym = sym.dropna(subset=["date"])

    # Normalize names
    aq.rename(columns={"City": "city", "State": "state"}, inplace=True)
    sym.rename(columns={"City": "city"}, inplace=True)

    # Decide merge keys
    merge_on = ["date"]
    if "city" in sym.columns:
        merge_on = ["date", "city"]

    # Merge
    df = pd.merge(
        aq,
        sym,
        on=merge_on,
        how="left"
    ).sort_values("date")

    df = df.dropna(subset=["date"])

    # Symptom score
    symptom_cols = ["cough", "chest_pain", "breathing_issue", "headache"]
    for c in symptom_cols:
        if c not in df.columns:
            df[c] = np.nan
    df["symptom_score"] = df[symptom_cols].mean(axis=1, skipna=True)

    return df


@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


def aqi_label_color(aqi):
    if pd.isna(aqi):
        return "No data", "gray"
    aqi = float(aqi)
    if aqi <= 50:
        return "Good", "green"
    elif aqi <= 100:
        return "Satisfactory", "yellow"
    elif aqi <= 200:
        return "Moderate", "orange"
    elif aqi <= 300:
        return "Poor", "red"
    elif aqi <= 400:
        return "Very Poor", "purple"
    else:
        return "Severe", "maroon"


def get_live_aqi(city):
    if city not in CITY_COORDS:
        return None, None

    lat, lon = CITY_COORDS[city]
    url = (
        f"http://api.openweathermap.org/data/2.5/air_pollution"
        f"?lat={lat}&lon={lon}&appid={OPENWEATHER_API_KEY}"
    )

    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()["list"][0]

        aqi_cat = data["main"]["aqi"]  # 1–5
        live_aqi = aqi_cat * 50

        comps = data["components"]
        details = {
            "AQI": live_aqi,
            "PM2.5": comps.get("pm2_5"),
            "PM10": comps.get("pm10"),
            "NO2": comps.get("no2"),
            "SO2": comps.get("so2"),
            "CO": comps.get("co"),
            "O3": comps.get("o3"),
            "datetime": datetime.utcfromtimestamp(data["dt"]),
        }
        return live_aqi, details
    except Exception as e:
        print("LIVE AQI error:", e)
        return None, None


def forecast_next_7_days(df_city):
    if len(df_city) < 7:
        return None

    df_city = df_city.sort_values("date")
    recent = df_city.tail(60).copy()

    x = (recent["date"] - recent["date"].min()).dt.days.values.astype(float)
    y = recent["AQI"].values.astype(float)

    try:
        slope, intercept = np.polyfit(x, y, 1)
    except Exception:
        return None

    last_date = df_city["date"].max()
    forecast_dates = [last_date + timedelta(days=i) for i in range(1, 8)]
    x_future = x[-1] + np.arange(1, 8)
    y_future = intercept + slope * x_future

    forecast_df = pd.DataFrame({
        "date": forecast_dates,
        "AQI_forecast": y_future
    })
    return forecast_df


# ============== LOAD GLOBAL DATA ==============
df = load_data()
model = load_model()

# ============== SIDEBAR FILTERS ==============
st.sidebar.title("🔧 Filters")

valid_dates = df["date"].dropna()
if valid_dates.empty:
    st.error("No valid dates found in data. Please check air_quality.csv.")
    st.stop()

min_date = valid_dates.min().date()
max_date = valid_dates.max().date()

date_range = st.sidebar.date_input(
    "Historical date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

all_cities = ["All Cities"] + sorted(df["city"].unique().tolist())
selected_city = st.sidebar.selectbox("Select city (historical view)", all_cities)

risk_threshold = st.sidebar.slider(
    "High-risk symptom score threshold",
    min_value=0.0,
    max_value=5.0,
    value=3.0,
    step=0.1,
)

live_city = st.sidebar.selectbox(
    "City for LIVE AQI prediction",
    options=sorted(CITY_COORDS.keys()),
)

if isinstance(date_range, tuple):
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

mask_date = (df["date"].dt.date >= start_date) & (df["date"].dt.date <= end_date)

if selected_city == "All Cities":
    df_filtered = df.loc[mask_date].copy()
    title_city = "All Cities"
else:
    df_filtered = df.loc[mask_date & (df["city"] == selected_city)].copy()
    title_city = selected_city

# ============== TITLE ==============
st.markdown(
    """
    <h1 style="text-align:center; margin-bottom:0;">
        🌫️ Air Quality & Health Correlation Dashboard
    </h1>
    <p style="text-align:center; color:#aaaaaa;">
        Historical AQI & health symptoms • 10 most polluted Indian cities • LIVE AQI & risk prediction • 7-day AQI forecast
    </p>
    <hr/>
    """,
    unsafe_allow_html=True,
)

# ============== OVERVIEW METRICS ==============
st.subheader("📌 Overview Metrics")

if len(df_filtered) > 0:
    avg_aqi = df_filtered["AQI"].mean()
    avg_sym = df_filtered["symptom_score"].mean()
    worst_row = df_filtered.loc[df_filtered["AQI"].idxmax()]
    worst_day = worst_row["date"].date()
    worst_aqi = worst_row["AQI"]
    aqi_label, aqi_color = aqi_label_color(avg_aqi)
else:
    avg_aqi = avg_sym = worst_aqi = 0
    worst_day = "-"
    aqi_label, aqi_color = "No data", "gray"

c1, c2, c3 = st.columns(3)
c1.metric("Average AQI", f"{avg_aqi:.1f}")
c2.metric("Average Symptom Score (0–5)", f"{avg_sym:.2f}")
c3.metric("Worst AQI Day", f"{worst_day}", f"{worst_aqi:.0f}")

st.markdown(
    f"<p style='text-align:center;'>Current selection AQI category: "
    f"<b style='color:{aqi_color};'>{aqi_label}</b></p>",
    unsafe_allow_html=True,
)

# ============== TIME SERIES (HISTORICAL) ==============
st.subheader("📈 Time Series Trends (Historical)")

tc1, tc2 = st.columns(2)

with tc1:
    st.markdown("**Daily AQI Trend**")
    fig1, ax1 = plt.subplots()
    ax1.plot(df_filtered["date"], df_filtered["AQI"], marker="o")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("AQI")
    ax1.set_title(f"AQI Over Time — {title_city}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig1)

with tc2:
    st.markdown("**Daily Symptom Severity Trend**")
    fig2, ax2 = plt.subplots()
    ax2.plot(df_filtered["date"], df_filtered["symptom_score"], marker="o")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Symptom Severity (0–5)")
    ax2.set_title(f"Symptom Severity Over Time — {title_city}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig2)

# ============== HEATMAP (CITY vs MONTH) ==============
st.subheader("🗺️ AQI Heatmap – 10 Cities vs Months")

df_heat = df.copy()
df_heat["month"] = df_heat["date"].dt.strftime("%b")
heat_table = (
    df_heat.groupby(["city", "month"])["AQI"]
    .mean()
    .unstack("month")
    .reindex(index=sorted(df_heat["city"].unique()))
)

fig_h, ax_h = plt.subplots()
ax_h.imshow(heat_table.values)
ax_h.set_xticks(np.arange(len(heat_table.columns)))
ax_h.set_yticks(np.arange(len(heat_table.index)))
ax_h.set_xticklabels(heat_table.columns)
ax_h.set_yticklabels(heat_table.index)
plt.setp(ax_h.get_xticklabels(), rotation=45, ha="right")
ax_h.set_title("Average AQI by City & Month")
plt.tight_layout()
st.pyplot(fig_h)

# ============== CORRELATION SECTION ==============
st.subheader("📉 Correlation: AQI vs Symptom Severity")

corr_val = df_filtered["AQI"].corr(df_filtered["symptom_score"])
st.write(f"**Correlation (current selection):** `{corr_val:.3f}`")

fig3, ax3 = plt.subplots()
ax3.scatter(df_filtered["AQI"], df_filtered["symptom_score"])
ax3.set_xlabel("AQI")
ax3.set_ylabel("Symptom Severity (0–5)")
ax3.set_title("AQI vs Symptom Severity")
plt.tight_layout()
st.pyplot(fig3)

# ============== MODEL PREDICTION & HIGH-RISK DAYS ==============
st.subheader("🤖 Model Prediction & High-Risk Days (Historical)")

if model is None:
    st.warning("Model file not found. Please run `python model/train_model.py` first.")
else:
    feature_cols = ["AQI", "PM2.5", "PM10", "NO2"]
    df["predicted_symptom_score"] = model.predict(df[feature_cols])

    df_pred_filtered = df.loc[mask_date].copy()
    if selected_city != "All Cities":
        df_pred_filtered = df_pred_filtered[df_pred_filtered["city"] == selected_city]

    df_show = df_pred_filtered[
        ["date", "city", "AQI", "symptom_score", "predicted_symptom_score"]
    ].sort_values("date")
    st.markdown("**Historical data with model predictions:**")
    st.dataframe(df_show.reset_index(drop=True))

    df_high_risk = df_pred_filtered[
        df_pred_filtered["predicted_symptom_score"] >= risk_threshold
    ]

    st.markdown(f"**High-Risk Days (Predicted ≥ {risk_threshold}):**")
    if df_high_risk.empty:
        st.info("No high-risk days detected for selected filters.")
    else:
        st.dataframe(
            df_high_risk[
                ["date", "city", "AQI", "predicted_symptom_score"]
            ].sort_values("date").reset_index(drop=True)
        )

    st.markdown("**Actual vs Predicted Symptom Severity (Historical)**")
    fig4, ax4 = plt.subplots()
    ax4.plot(
        df_pred_filtered["date"],
        df_pred_filtered["symptom_score"],
        label="Actual",
        marker="o",
    )
    ax4.plot(
        df_pred_filtered["date"],
        df_pred_filtered["predicted_symptom_score"],
        label="Predicted",
        marker="x",
    )
    ax4.set_xlabel("Date")
    ax4.set_ylabel("Symptom Severity (0–5)")
    ax4.set_title(f"Actual vs Predicted — {title_city}")
    plt.xticks(rotation=45)
    ax4.legend()
    plt.tight_layout()
    st.pyplot(fig4)

# ============== 7-DAY AQI FORECAST ==============
st.subheader("📅 7-Day AQI Forecast")

if selected_city == "All Cities":
    st.info("Please select a single city in sidebar to see forecast.")
else:
    df_city = df[df["city"] == selected_city].copy()
    forecast_df = forecast_next_7_days(df_city)

    if forecast_df is None:
        st.warning("Not enough data to forecast for this city.")
    else:
        fig_f, ax_f = plt.subplots()
        last_hist = df_city.sort_values("date").tail(30)
        ax_f.plot(last_hist["date"], last_hist["AQI"], label="Last 30 days", marker="o")
        ax_f.plot(
            forecast_df["date"],
            forecast_df["AQI_forecast"],
            label="Forecast (next 7 days)",
            marker="x",
        )
        ax_f.set_xlabel("Date")
        ax_f.set_ylabel("AQI")
        ax_f.set_title(f"AQI Forecast — {selected_city}")
        plt.xticks(rotation=45)
        ax_f.legend()
        plt.tight_layout()
        st.pyplot(fig_f)

        st.dataframe(
            forecast_df.assign(AQI_forecast=lambda x: x["AQI_forecast"].round(1))
            .reset_index(drop=True)
        )

# ============== LIVE AQI & CURRENT RISK ==============
st.subheader("📡 LIVE AQI & Current Health Risk")

if model is None:
    st.info("Model not loaded, live prediction is disabled.")
else:
    live_aqi, live_details = get_live_aqi(live_city)

    if live_aqi is None:
        st.error(
            "Live AQI fetch karte time error aaya. API key / internet connection check karo."
        )
    else:
        if live_details is not None:
            live_features = [[
                live_details["AQI"],
                live_details["PM2.5"] or live_details["AQI"] * 0.35,
                live_details["PM10"] or live_details["AQI"] * 0.6,
                live_details["NO2"] or 20,
            ]]
        else:
            live_features = [[live_aqi, live_aqi * 0.35, live_aqi * 0.6, 20]]

        live_pred = float(model.predict(live_features)[0])

        if live_pred < 1.5:
            risk_label = "Low"
        elif live_pred < 3.0:
            risk_label = "Moderate"
        else:
            risk_label = "High"

        aqi_cat_label, aqi_cat_color = aqi_label_color(live_aqi)

        lc1, lc2, lc3 = st.columns(3)
        lc1.metric("Live AQI (approx)", f"{live_aqi:.0f}", live_city)
        lc2.metric("Predicted Symptom Score (0–5)", f"{live_pred:.2f}")
        lc3.metric("Current Risk Level", risk_label)

        st.markdown(
            f"<p>Live AQI category for <b>{live_city}</b>: "
            f"<b style='color:{aqi_cat_color};'>{aqi_cat_label}</b></p>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"_Live data source: OpenWeather Air Pollution API | City: {live_city}_"
        )

# ============== RECOMMENDATIONS ==============
st.subheader("✅ Recommendations")

st.markdown(
    """
- **Low risk:** Normal activities safe, lekin sensitive log fir bhi masks use kar sakte hain.  
- **Moderate risk:** Outdoor heavy exercise avoid karein, especially children & elderly.  
- **High risk:**  
  - Bahar ka time minimize karo, N95 mask use karo.  
  - Asthma / heart patients apni medicines handy rakhen.  
  - Ghar ke andar ventilation aur air purifier (agar possible ho) use karein.
"""
)
