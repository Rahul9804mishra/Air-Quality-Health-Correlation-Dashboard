import os
import csv
from datetime import date
import requests
import pandas as pd

# ---------------- CONFIG ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_AQ = os.path.join(BASE_DIR, "data", "air_quality.csv")

# 👉 YAHAN APNI REAL API KEY DALO
OPENWEATHER_API_KEY = "731609c3afaf103cbc67d8a37c251599"

CITY_COORDS = {
    "Delhi": (28.7041, 77.1025),
    "Mumbai": (19.0760, 72.8777),
    "Lucknow": (26.8467, 80.9462),
}

# ------------- Helper: Convert OpenWeather AQI category to approx Indian AQI -------------
def map_ow_aqi_to_indian(aqi_cat: int) -> int:
    # 1→50, 2→100, 3→150, 4→200, 5→250
    return aqi_cat * 50


# ------------- Fetch AQI for a single city -------------
def fetch_city_aqi(city: str):
    lat, lon = CITY_COORDS[city]

    url = (
        f"http://api.openweathermap.org/data/2.5/air_pollution"
        f"?lat={lat}&lon={lon}&appid={OPENWEATHER_API_KEY}"
    )

    resp = requests.get(url)
    resp.raise_for_status()

    data = resp.json()["list"][0]
    comps = data["components"]

    aqi_cat = data["main"]["aqi"]
    aqi_val = map_ow_aqi_to_indian(aqi_cat)

    today = date.today().isoformat()

    row = {
        "date": today,
        "state": city,     # simple mapping: state = city
        "city": city,
        "AQI": aqi_val,
        "PM2.5": comps.get("pm2_5", ""),
        "PM10": comps.get("pm10", ""),
        "NO2": comps.get("no2", ""),
        "SO2": comps.get("so2", ""),
        "CO": comps.get("co", ""),
        "O3": comps.get("o3", ""),
    }
    return row


# ------------- Main: append today's data for each city -------------
def main():
    # Existing data load karo
    if os.path.exists(DATA_AQ):
        df = pd.read_csv(DATA_AQ)
    else:
        df = pd.DataFrame()

    today_str = date.today().isoformat()
    new_rows = []

    for city in CITY_COORDS.keys():
        # Duplicate check (date + city)
        if not df.empty and "city" in df.columns:
            mask = (df["date"] == today_str) & (df["city"] == city)
            if mask.any():
                print(f"{today_str}: {city} already present, skipping.")
                continue

        try:
            row = fetch_city_aqi(city)
            new_rows.append(row)
            print("Fetched:", row)
        except Exception as e:
            print(f"Error fetching {city}:", e)

    if not new_rows:
        print("No new rows to append.")
        return

    # Append to CSV
    file_exists = os.path.exists(DATA_AQ)
    with open(DATA_AQ, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "date", "state", "city", "AQI",
                "PM2.5", "PM10", "NO2", "SO2", "CO", "O3"
            ],
        )
        if not file_exists:
            writer.writeheader()
        for r in new_rows:
            writer.writerow(r)

    print(f"Appended {len(new_rows)} rows to {DATA_AQ}")


if __name__ == "__main__":
    main()
