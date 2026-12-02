"""
Tracks prediction accuracy over time.

Two things happen here:
1. log_new_prediction() — call this once a day, right after making a live
   prediction. It appends a row to data/prediction_log.csv with the
   prediction and empty "actual" columns (the actual outcome isn't known yet).
2. backfill_actuals() — call this daily too. It looks at past logged rows
   whose "prediction_for" date has now passed, fetches what actually
   happened that day, and fills in the actual values + error.

Run daily_log.py once a day (via cron / Windows Task Scheduler) to do both
automatically. Over weeks, data/prediction_log.csv becomes a real accuracy
track record you can chart for your portfolio.
"""
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
LOG_PATH = BASE_DIR / "data" / "prediction_log.csv"

LOG_COLUMNS = [
    "logged_at", "as_of", "prediction_for",
    "predicted_temp_max", "predicted_rain_prob", "rain_predicted",
    "actual_temp_max", "actual_rain", "temp_error", "rain_correct",
]


def _load_log() -> pd.DataFrame:
    if LOG_PATH.exists():
        log = pd.read_csv(LOG_PATH)
        log["as_of"] = pd.to_datetime(log["as_of"])
        log["prediction_for"] = pd.to_datetime(log["prediction_for"])
        return log
    return pd.DataFrame(columns=LOG_COLUMNS)


def log_new_prediction(prediction: dict) -> None:
    """prediction is the dict returned by predict_live.get_live_prediction()."""
    log = _load_log()

    # avoid duplicate entries if this is accidentally run twice for the same target date
    already_logged = (
        not log.empty
        and (log["prediction_for"] == pd.Timestamp(prediction["prediction_for"])).any()
    )
    if already_logged:
        print(f"Already have a prediction logged for {prediction['prediction_for']}, skipping.")
        return

    row = {
        "logged_at": prediction["generated_at"],
        "as_of": prediction["as_of"],
        "prediction_for": prediction["prediction_for"],
        "predicted_temp_max": prediction["predicted_temp_max"],
        "predicted_rain_prob": prediction["rain_probability"],
        "rain_predicted": int(prediction["rain_predicted"]),
        "actual_temp_max": np.nan,
        "actual_rain": np.nan,
        "temp_error": np.nan,
        "rain_correct": np.nan,
    }
    log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
    log["as_of"] = pd.to_datetime(log["as_of"])
    log["prediction_for"] = pd.to_datetime(log["prediction_for"])
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(LOG_PATH, index=False)
    print(f"Logged prediction for {prediction['prediction_for']}: "
          f"{prediction['predicted_temp_max']}°C, rain={prediction['rain_predicted']}")


def backfill_actuals(lat: float, lon: float) -> int:
    """Fills in actual outcomes for past predictions whose target date has passed.
    Returns the number of rows filled in."""
    try:
        from predict_live import fetch_recent  # local import to avoid a circular import
    except (ImportError, ValueError):
        from src.predict_live import fetch_recent

    log = _load_log()
    if log.empty:
        return 0

    pending = log[log["actual_temp_max"].isna() & (log["prediction_for"] < pd.Timestamp.now().normalize())]
    if pending.empty:
        return 0

    recent = fetch_recent(lat, lon, past_days=14)
    recent = recent.set_index(pd.to_datetime(recent["date"]))

    filled = 0
    for idx in pending.index:
        target_date = log.loc[idx, "prediction_for"]
        if target_date not in recent.index:
            continue  # too far in the past for this 14-day window, or not observed yet
        actual_row = recent.loc[target_date]
        actual_temp = float(actual_row["temp_max"])
        actual_rain = int(float(actual_row["precip"]) > 1.0)

        log.loc[idx, "actual_temp_max"] = actual_temp
        log.loc[idx, "actual_rain"] = actual_rain
        log.loc[idx, "temp_error"] = abs(log.loc[idx, "predicted_temp_max"] - actual_temp)
        log.loc[idx, "rain_correct"] = int(int(log.loc[idx, "rain_predicted"]) == actual_rain)
        filled += 1

    if filled:
        log.to_csv(LOG_PATH, index=False)
    return filled


def seed_historical_predictions(lat: float, lon: float, days: int = 14) -> int:
    """Generates and scores model predictions for past N days using recent observations."""
    try:
        from predict_live import fetch_recent, _load_models
        from features import latest_feature_row
    except (ImportError, ValueError):
        from src.predict_live import fetch_recent, _load_models
        from src.features import latest_feature_row



    temp_bundle, rain_bundle = _load_models()
    df = fetch_recent(lat, lon, past_days=days + 10)

    if len(df) < 10:
        return 0

    log = _load_log()
    existing_dates = set(pd.to_datetime(log["prediction_for"]).dt.strftime("%Y-%m-%d")) if not log.empty else set()

    new_rows = []
    # Loop over past days where we have enough previous history for lag features
    for i in range(7, len(df) - 1):
        target_date = str(df["date"].iloc[i + 1])
        if target_date in existing_dates:
            continue

        slice_df = df.iloc[: i + 1].reset_index(drop=True)
        try:
            X_live, todays_temp_max = latest_feature_row(slice_df)
        except Exception:
            continue

        predicted_delta = float(temp_bundle["model"].predict(X_live)[0])
        predicted_temp = round(todays_temp_max + predicted_delta, 1)
        rain_proba = float(rain_bundle["model"].predict_proba(X_live)[0][1])
        rain_pred = int(rain_proba >= 0.5)

        actual_temp = float(df["temp_max"].iloc[i + 1])
        actual_rain = int(float(df["precip"].iloc[i + 1]) > 1.0)
        temp_err = round(abs(predicted_temp - actual_temp), 2)
        rain_corr = int(rain_pred == actual_rain)

        new_rows.append({
            "logged_at": pd.Timestamp.utcnow().isoformat(),
            "as_of": str(slice_df["date"].iloc[-1]),
            "prediction_for": target_date,
            "predicted_temp_max": predicted_temp,
            "predicted_rain_prob": round(rain_proba, 3),
            "rain_predicted": rain_pred,
            "actual_temp_max": actual_temp,
            "actual_rain": actual_rain,
            "temp_error": temp_err,
            "rain_correct": rain_corr,
        })

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        log = pd.concat([log, new_df], ignore_index=True)
        log["as_of"] = pd.to_datetime(log["as_of"])
        log["prediction_for"] = pd.to_datetime(log["prediction_for"])
        log = log.sort_values("prediction_for").drop_duplicates(subset=["prediction_for"], keep="last")
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        log.to_csv(LOG_PATH, index=False)
        return len(new_rows)

    return 0


def get_accuracy_summary(last_n: int = 30) -> dict:
    """Returns summary stats + recent rows, for the dashboard and /accuracy endpoint."""
    log = _load_log()
    scored = log.dropna(subset=["temp_error"]).sort_values("prediction_for")

    if scored.empty:
        return {"n_scored": 0, "avg_temp_error": None, "rain_accuracy": None, "history": []}

    recent = scored.tail(last_n)
    history = [
        {
            "date": str(r["prediction_for"].date()),
            "predicted_temp_max": r["predicted_temp_max"],
            "actual_temp_max": r["actual_temp_max"],
            "temp_error": round(r["temp_error"], 2),
            "rain_correct": bool(r["rain_correct"]),
        }
        for _, r in recent.iterrows()
    ]

    return {
        "n_scored": len(scored),
        "avg_temp_error": round(scored["temp_error"].mean(), 2),
        "rain_accuracy": round(scored["rain_correct"].mean(), 3),
        "history": history,
    }


