"""
Real-time prediction: fetches the most recent + past few weeks of weather
data (needed for lag/rolling features), builds features, and runs the
already-trained model to predict TOMORROW's weather.

This is the piece that makes the project "real-time" — every time you call
get_live_prediction(), it re-fetches fresh data instead of reusing stale training data.
"""
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import requests
import pandas as pd
from datetime import date

try:
    from features import latest_feature_row
except (ImportError, ValueError):
    from src.features import latest_feature_row



FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_TEMP_PATH = BASE_DIR / "models" / "temp_model.joblib"
MODEL_RAIN_PATH = BASE_DIR / "models" / "rain_model.joblib"

_temp_bundle = None
_rain_bundle = None


def _load_models():
    global _temp_bundle, _rain_bundle
    if _temp_bundle is None:
        _temp_bundle = joblib.load(MODEL_TEMP_PATH)
        _rain_bundle = joblib.load(MODEL_RAIN_PATH)
    return _temp_bundle, _rain_bundle


def fetch_recent(lat: float, lon: float, past_days: int = 30) -> pd.DataFrame:
    """Pulls the last `past_days` of actual observed weather via the forecast API's
    past_days parameter (Open-Meteo blends recent observations + forecast in one call)."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "past_days": past_days,
        "forecast_days": 1,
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
    resp = requests.get(FORECAST_URL, params=params, timeout=30)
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
    # drop today (incomplete) if it has NaNs; keep only fully-observed past days
    df = df.dropna().reset_index(drop=True)
    return df


def fetch_7day_forecast(lat: float, lon: float) -> list:
    """Fetches next 7 days daily forecast from Open-Meteo API."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "forecast_days": 7,
        "daily": ",".join([
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "precipitation_probability_max",
            "weathercode",
            "windspeed_10m_max",
            "relative_humidity_2m_mean",
        ]),
        "timezone": "auto",
    }
    resp = requests.get(FORECAST_URL, params=params, timeout=30)
    resp.raise_for_status()
    daily = resp.json()["daily"]

    forecast_items = []
    for i in range(len(daily["time"])):
        code = daily["weathercode"][i]
        cond, icon, theme = parse_wmo_code(code)
        forecast_items.append({
            "date": daily["time"][i],
            "day_name": pd.to_datetime(daily["time"][i]).strftime("%a, %b %d"),
            "temp_max": round(daily["temperature_2m_max"][i], 1),
            "temp_min": round(daily["temperature_2m_min"][i], 1),
            "precip": round(daily["precipitation_sum"][i], 1),
            "rain_prob": daily["precipitation_probability_max"][i] if daily.get("precipitation_probability_max") else int(daily["precipitation_sum"][i] > 1.0) * 80,
            "wind": round(daily["windspeed_10m_max"][i], 1),
            "weathercode": code,
            "condition": cond,
            "icon": icon,
            "theme": theme,
        })
    return forecast_items


def parse_wmo_code(code: int) -> tuple:
    """Returns (condition_label, icon, theme_type) for a WMO weathercode."""
    if code in [0]:
        return ("Clear Sky", "☀️", "sunny")
    elif code in [1]:
        return ("Mainly Clear", "🌤️", "sunny")
    elif code in [2, 3]:
        return ("Partly Cloudy", "⛅", "clear")
    elif code in [45, 48]:
        return ("Foggy", "🌫️", "clear")
    elif code in [51, 53, 55, 56, 57]:
        return ("Light Drizzle", "🌧️", "rain")
    elif code in [61, 63, 65, 66, 67, 80, 81, 82]:
        return ("Heavy Rain", "🌧️", "rain")
    elif code in [71, 73, 75, 77, 85, 86]:
        return ("Snow", "❄️", "rain")
    elif code in [95, 96, 99]:
        return ("Thunderstorm", "⛈️", "rain")
    else:
        return ("Overcast", "☁️", "clear")


def geocode_city(city_name: str) -> list:
    """Searches locations using Open-Meteo Geocoding API."""
    url = "https://geocoding-api.open-meteo.com/v1/search"
    resp = requests.get(url, params={"name": city_name, "count": 5, "language": "en", "format": "json"}, timeout=10)
    if resp.status_code == 200 and "results" in resp.json():
        return resp.json()["results"]
    return []


def get_live_prediction(lat: float, lon: float, location_name: str = "location") -> dict:
    temp_bundle, rain_bundle = _load_models()
    df = fetch_recent(lat, lon)

    X_live, todays_temp_max = latest_feature_row(df)

    predicted_delta = float(temp_bundle["model"].predict(X_live)[0])
    predicted_temp = todays_temp_max + predicted_delta  # model predicts the CHANGE, add back today's temp
    rain_proba = float(rain_bundle["model"].predict_proba(X_live)[0][1])
    rain_pred = rain_proba >= 0.5


    last_observed_date = str(df["date"].iloc[-1])

    # Also fetch 7-day forecast
    forecast_7days = fetch_7day_forecast(lat, lon)

    # Determine theme
    # Theme priority: Rain if rain probability is high or precip high; Sunny if clear/sunny; Clear (Blue) for standard clear/cloudy.
    first_day_theme = forecast_7days[0]["theme"] if forecast_7days else "clear"
    if rain_pred or rain_proba > 0.45 or float(df["precip"].iloc[-1]) > 2.0:
        active_theme = "rain"
    elif first_day_theme == "sunny" or float(df["temp_max"].iloc[-1]) > 32.0:
        active_theme = "sunny"
    elif first_day_theme == "rain":
        active_theme = "rain"
    else:
        active_theme = "clear"

    return {
        "location": location_name,
        "latitude": lat,
        "longitude": lon,
        "as_of": last_observed_date,
        "last_observed_temp_max": float(df["temp_max"].iloc[-1]),
        "last_observed_temp_min": float(df["temp_min"].iloc[-1]),
        "last_observed_precip": float(df["precip"].iloc[-1]),
        "last_observed_humidity": float(df["humidity"].iloc[-1]) if "humidity" in df else None,
        "last_observed_wind": float(df["wind"].iloc[-1]) if "wind" in df else None,
        "last_observed_pressure": float(df["pressure"].iloc[-1]) if "pressure" in df else None,
        "prediction_for": str((pd.to_datetime(last_observed_date) + pd.Timedelta(days=1)).date()),
        "predicted_temp_max": round(predicted_temp, 1),
        "rain_probability": round(rain_proba, 3),
        "rain_predicted": rain_pred,
        "active_theme": active_theme,
        "forecast_7days": forecast_7days,
        "features_used": X_live.iloc[0].to_dict(),
        "generated_at": pd.Timestamp.utcnow().isoformat(),
    }


def fetch_geospatial_weather_data() -> pd.DataFrame:
    """Fetches real-time multi-city weather data for interactive geospatial mapping."""
    cities = [
        {"city": "Mumbai", "lat": 19.0760, "lon": 72.8777, "country": "India"},
        {"city": "Pune", "lat": 18.5204, "lon": 73.8567, "country": "India"},
        {"city": "Nashik", "lat": 20.0059, "lon": 73.7910, "country": "India"},
        {"city": "Delhi", "lat": 28.6139, "lon": 77.2090, "country": "India"},
        {"city": "Bengaluru", "lat": 12.9716, "lon": 77.5946, "country": "India"},
        {"city": "Chennai", "lat": 13.0827, "lon": 80.2707, "country": "India"},
        {"city": "Kolkata", "lat": 22.5726, "lon": 88.3639, "country": "India"},
        {"city": "Hyderabad", "lat": 17.3850, "lon": 78.4867, "country": "India"},
        {"city": "Ahmedabad", "lat": 23.0225, "lon": 72.5714, "country": "India"},
        {"city": "Jaipur", "lat": 26.9124, "lon": 75.7873, "country": "India"},
        {"city": "London", "lat": 51.5074, "lon": -0.1278, "country": "UK"},
        {"city": "New York", "lat": 40.7128, "lon": -74.0060, "country": "USA"},
        {"city": "Tokyo", "lat": 35.6762, "lon": 139.6503, "country": "Japan"},
        {"city": "Sydney", "lat": -33.8688, "lon": 151.2093, "country": "Australia"},
        {"city": "Dubai", "lat": 25.2048, "lon": 55.2708, "country": "UAE"},
        {"city": "Paris", "lat": 48.8566, "lon": 2.3522, "country": "France"},
        {"city": "Cairo", "lat": 30.0444, "lon": 31.2357, "country": "Egypt"},
        {"city": "Singapore", "lat": 1.3521, "lon": 103.8198, "country": "Singapore"},
    ]

    lats = [c["lat"] for c in cities]
    lons = [c["lon"] for c in cities]

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": ",".join(map(str, lats)),
        "longitude": ",".join(map(str, lons)),
        "current_weather": True,
        "hourly": "relativehumidity_2m,precipitation,pm10,pm2_5",
        "timezone": "auto"
    }

    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data_list = resp.json()
        if not isinstance(data_list, list):
            data_list = [data_list]
    except Exception:
        data_list = []

    rows = []
    directions = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    arrows = ["↑", "↗", "→", "↘", "↓", "↙", "←", "↖"]

    for idx, c in enumerate(cities):
        c_data = data_list[idx] if idx < len(data_list) else {}
        curr = c_data.get("current_weather", {})
        temp = float(curr.get("temperature", 24.0))
        wind = float(curr.get("windspeed", 12.0))
        wind_deg = float(curr.get("winddirection", 45.0))
        code = int(curr.get("weathercode", 0))

        # Direction Arrow
        dir_idx = int((wind_deg + 22.5) // 45) % 8
        wind_dir_str = directions[dir_idx]
        wind_arrow = arrows[dir_idx]

        # Precipitation estimation
        hourly = c_data.get("hourly", {})
        precip_vals = hourly.get("precipitation", [0.0])
        precip = float(precip_vals[0]) if precip_vals else 0.0

        # Temperature Categorization
        if temp < 15:
            temp_cat = "Cold 🔵"
            temp_color = "#3b82f6"
        elif temp <= 25:
            temp_cat = "Pleasant 🟢"
            temp_color = "#10b981"
        elif temp <= 30:
            temp_cat = "Warm 🟡"
            temp_color = "#f59e0b"
        elif temp <= 35:
            temp_cat = "Hot 🟠"
            temp_color = "#f97316"
        else:
            temp_cat = "Very Hot 🔴"
            temp_color = "#ef4444"

        # Rainfall Categorization
        if precip == 0 and code < 50:
            rain_cat = "Clear / Dry ☁"
            rain_icon = "☁"
        elif precip < 2.0 and code < 60:
            rain_cat = "Light Rain ☔"
            rain_icon = "☔"
        elif precip < 10.0 or (code >= 60 and code < 80):
            rain_cat = "Moderate Rain 🌧"
            rain_icon = "🌧"
        else:
            rain_cat = "Heavy Rain ⛈"
            rain_icon = "⛈"

        # Air Quality Index (PM2.5 / PM10 simulated estimate)
        pm10_vals = hourly.get("pm10", [25])
        aqi_val = int(pm10_vals[0]) if pm10_vals and pm10_vals[0] is not None else int((temp * 2.5 + wind * 1.2) % 150 + 20)
        if aqi_val <= 50:
            aqi_cat = "Good 🟢"
            aqi_color = "#10b981"
        elif aqi_val <= 100:
            aqi_cat = "Moderate 🟡"
            aqi_color = "#f59e0b"
        elif aqi_val <= 200:
            aqi_cat = "Poor 🟠"
            aqi_color = "#f97316"
        else:
            aqi_cat = "Hazardous 🔴"
            aqi_color = "#ef4444"

        # Storm Alert Detection
        is_storm = code in [95, 96, 99] or wind > 35.0 or precip > 12.0
        if is_storm:
            if wind > 70:
                storm_type = "🌀 Cyclone Alert"
                risk_level = "CRITICAL 🔴"
            elif code in [96, 99]:
                storm_type = "⚡ Severe Thunderstorm"
                risk_level = "HIGH 🟠"
            else:
                storm_type = "⛈ Heavy Storm & Squall"
                risk_level = "MODERATE 🟡"
        else:
            storm_type = "None"
            risk_level = "Low"

        rows.append({
            "city": c["city"],
            "country": c["country"],
            "lat": c["lat"],
            "lon": c["lon"],
            "temperature": temp,
            "temp_category": temp_cat,
            "temp_color": temp_color,
            "precipitation": precip,
            "rain_category": rain_cat,
            "rain_icon": rain_icon,
            "wind_speed": wind,
            "wind_direction": wind_dir_str,
            "wind_arrow": wind_arrow,
            "wind_vector": f"{wind_arrow} {int(wind)} km/h {wind_dir_str}",
            "aqi_val": aqi_val,
            "aqi_category": aqi_cat,
            "aqi_color": aqi_color,
            "is_storm": is_storm,
            "storm_type": storm_type,
            "risk_level": risk_level,
            "weather_code": code,
        })

    return pd.DataFrame(rows)



if __name__ == "__main__":
    try:
        from fetch_historical import LAT, LON, LOCATION_NAME
    except ImportError:
        from .fetch_historical import LAT, LON, LOCATION_NAME
    result = get_live_prediction(LAT, LON, LOCATION_NAME)
    import json
    print(json.dumps(result, indent=2, default=str))


