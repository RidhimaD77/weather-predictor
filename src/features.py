"""
Shared feature engineering.
CRITICAL: training and live prediction must both call build_features()
so the model always sees the same feature shape it was trained on.
"""
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "temp_max_lag1", "temp_max_lag2", "temp_max_lag3",
    "temp_min_lag1", "temp_min_lag2",
    "precip_lag1", "precip_lag2",
    "wind_lag1",
    "pressure_lag1", "pressure_trend",
    "humidity_lag1", "cloudcover_lag1", "radiation_lag1",
    "temp_max_roll7", "temp_min_roll7", "precip_roll7",
    "doy_sin", "doy_cos",
]

# Optional columns: if a column is missing from the input df (e.g. an older
# dataset without pressure/humidity/cloudcover/radiation), it's filled with
# the column's own mean rather than crashing, so this still works with
# minimal data — just less accurately.
OPTIONAL_RAW_COLUMNS = ["pressure", "humidity", "cloudcover", "radiation"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    df must have columns: date, temp_max, temp_min, precip, wind (daily, sorted ascending by date).
    pressure, humidity, cloudcover, radiation are used if present.
    Returns a new dataframe with engineered features. The LAST row is always
    the most recent day, usable to predict the *next* day.
    """
    df = df.copy().sort_values("date").reset_index(drop=True)

    for col in OPTIONAL_RAW_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan  # will be mean-filled below

    df["temp_max_lag1"] = df["temp_max"].shift(1)
    df["temp_max_lag2"] = df["temp_max"].shift(2)
    df["temp_max_lag3"] = df["temp_max"].shift(3)
    df["temp_min_lag1"] = df["temp_min"].shift(1)
    df["temp_min_lag2"] = df["temp_min"].shift(2)
    df["precip_lag1"] = df["precip"].shift(1)
    df["precip_lag2"] = df["precip"].shift(2)
    df["wind_lag1"] = df["wind"].shift(1)

    df["pressure_lag1"] = df["pressure"].shift(1)
    df["pressure_lag2"] = df["pressure"].shift(2)
    df["pressure_trend"] = df["pressure_lag1"] - df["pressure_lag2"]  # rising/falling pressure
    df["humidity_lag1"] = df["humidity"].shift(1)
    df["cloudcover_lag1"] = df["cloudcover"].shift(1)
    df["radiation_lag1"] = df["radiation"].shift(1)

    df["temp_max_roll7"] = df["temp_max"].shift(1).rolling(7, min_periods=3).mean()
    df["temp_min_roll7"] = df["temp_min"].shift(1).rolling(7, min_periods=3).mean()
    df["precip_roll7"] = df["precip"].shift(1).rolling(7, min_periods=3).mean()

    doy = pd.to_datetime(df["date"]).dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # mean-fill any optional-feature columns that came in empty (old datasets)
    for col in ["pressure_lag1", "pressure_trend", "humidity_lag1", "cloudcover_lag1", "radiation_lag1"]:
        if df[col].isna().all():
            df[col] = 0.0
        else:
            df[col] = df[col].fillna(df[col].mean())

    return df


def make_training_table(df: pd.DataFrame):
    """
    Builds features + next-day targets: temp_delta_target (tomorrow - today's
    max temp, NOT the raw value) and rain_target. Modeling the delta focuses
    the model on what actually changes, since "tomorrow ~= today" is already
    captured by the persistence baseline.
    Drops rows with NaNs (from lagging) and the final row (no next-day label yet).
    """
    feat = build_features(df)
    feat["temp_delta_target"] = feat["temp_max"].shift(-1) - feat["temp_max"]
    feat["rain_target"] = (feat["precip"].shift(-1) > 1.0).astype(int)

    feat = feat.dropna(subset=FEATURE_COLUMNS + ["temp_delta_target", "rain_target"])
    X = feat[FEATURE_COLUMNS]
    y_temp_delta = feat["temp_delta_target"]
    y_rain = feat["rain_target"]
    return X, y_temp_delta, y_rain


def latest_feature_row(df: pd.DataFrame):
    """
    Returns (X_row, todays_temp_max) for the most recent day, used for a live
    next-day prediction. todays_temp_max is needed to convert the model's
    delta prediction back into an absolute temperature.
    """
    feat = build_features(df)
    last = feat.iloc[[-1]][FEATURE_COLUMNS]
    todays_temp_max = float(feat["temp_max"].iloc[-1])
    return last, todays_temp_max
