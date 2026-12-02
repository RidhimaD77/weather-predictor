"""
Pulls historical daily weather data from Open-Meteo's free archive API (no key required).
Usage: python fetch_historical.py
Edit LAT/LON/LOCATION_NAME below, or pass as CLI args.
"""
import sys
from pathlib import Path
import requests
import pandas as pd
from datetime import date, timedelta

BASE_DIR = Path(__file__).resolve().parent.parent

LAT = 20.0059
LON = 73.7910
LOCATION_NAME = "Nashik"
YEARS_OF_HISTORY = 5

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_historical(lat: float, lon: float, years: int = 5) -> pd.DataFrame:
    end = date.today() - timedelta(days=2)  # archive data lags a day or two
    start = end - timedelta(days=365 * years)

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": ",".join([
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "windspeed_10m_max",
            "surface_pressure_mean",
            "relative_humidity_2m_mean",
            "cloudcover_mean",
            "shortwave_radiation_sum",
        ]),
        "timezone": "auto",
    }
    resp = requests.get(ARCHIVE_URL, params=params, timeout=30)
    resp.raise_for_status()
    daily = resp.json()["daily"]

    df = pd.DataFrame({
        "date": daily["time"],
        "temp_max": daily["temperature_2m_max"],
        "temp_min": daily["temperature_2m_min"],
        "precip": daily["precipitation_sum"],
        "wind": daily["windspeed_10m_max"],
        "pressure": daily["surface_pressure_mean"],
        "humidity": daily["relative_humidity_2m_mean"],
        "cloudcover": daily["cloudcover_mean"],
        "radiation": daily["shortwave_radiation_sum"],
    })
    df = df.dropna().reset_index(drop=True)
    return df


if __name__ == "__main__":
    lat = float(sys.argv[1]) if len(sys.argv) > 1 else LAT
    lon = float(sys.argv[2]) if len(sys.argv) > 2 else LON

    print(f"Fetching {YEARS_OF_HISTORY} years of history for ({lat}, {lon})...")
    df = fetch_historical(lat, lon, YEARS_OF_HISTORY)
    out_path = BASE_DIR / "data" / "historical.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(df.tail())
