"""
Trains two models on historical data:
  1. RandomForestRegressor  -> predicts tomorrow's max temperature
  2. RandomForestClassifier -> predicts whether tomorrow will rain (>1mm)

Always compares against a naive "persistence" baseline (tomorrow = today)
so you can prove the model actually adds value.
"""
from pathlib import Path
import numpy as np
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, accuracy_score, f1_score

from features import make_training_table, build_features, FEATURE_COLUMNS

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "historical.csv"
MODEL_TEMP_PATH = BASE_DIR / "models" / "temp_model.joblib"
MODEL_RAIN_PATH = BASE_DIR / "models" / "rain_model.joblib"

N_SPLITS = 5  # cross-validation folds; a single split can show a misleadingly good/bad result


def cv_evaluate_temp(model_fn, X, y_delta, todays_temp, tomorrow_actual):
    """Runs TimeSeriesSplit CV, returns average model MAE and average baseline MAE across folds."""
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    model_maes, baseline_maes = [], []
    for train_idx, test_idx in tscv.split(X):
        model = model_fn()
        model.fit(X.iloc[train_idx], y_delta.iloc[train_idx])
        delta_preds = model.predict(X.iloc[test_idx])
        recon = todays_temp.iloc[test_idx].values + delta_preds
        model_maes.append(mean_absolute_error(tomorrow_actual.iloc[test_idx], recon))
        baseline_maes.append(mean_absolute_error(tomorrow_actual.iloc[test_idx], todays_temp.iloc[test_idx]))
    return np.mean(model_maes), np.mean(baseline_maes)


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    X, y_temp_delta, y_rain = make_training_table(df)

    feat_full = build_features(df)
    todays_temp = feat_full.loc[X.index, "temp_max"]
    tomorrow_actual_temp = todays_temp + y_temp_delta

    print(f"Evaluating with {N_SPLITS}-fold time-series cross-validation ({len(X)} usable days)...\n")

    # --- Compare two model types on the temperature task ---
    rf_mae, baseline_mae = cv_evaluate_temp(
        lambda: RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42),
        X, y_temp_delta, todays_temp, tomorrow_actual_temp,
    )
    hgb_mae, _ = cv_evaluate_temp(
        lambda: HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, random_state=42),
        X, y_temp_delta, todays_temp, tomorrow_actual_temp,
    )

    print("=== Temperature model (next-day max temp), avg over folds ===")
    print(f"  Baseline MAE (persistence):        {baseline_mae:.2f} °C")
    print(f"  RandomForest MAE:                  {rf_mae:.2f} °C  ({(1 - rf_mae/baseline_mae)*100:+.1f}%)")
    print(f"  HistGradientBoosting MAE:          {hgb_mae:.2f} °C  ({(1 - hgb_mae/baseline_mae)*100:+.1f}%)\n")

    # pick whichever model actually wins, refit on all data
    if hgb_mae <= rf_mae:
        best_name = "HistGradientBoosting"
        temp_model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, random_state=42)
    else:
        best_name = "RandomForest"
        temp_model = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42)
    temp_model.fit(X, y_temp_delta)
    print(f"  -> Using {best_name} for the saved model (lower CV MAE)\n")

    # --- Rain classification: also cross-validated ---
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    accs, f1s, rain_rates = [], [], []
    for train_idx, test_idx in tscv.split(X):
        rain_model = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, class_weight="balanced")
        rain_model.fit(X.iloc[train_idx], y_rain.iloc[train_idx])
        preds = rain_model.predict(X.iloc[test_idx])
        accs.append(accuracy_score(y_rain.iloc[test_idx], preds))
        f1s.append(f1_score(y_rain.iloc[test_idx], preds, zero_division=0))
        rain_rates.append(y_rain.iloc[test_idx].mean())

    print("=== Rain model (next-day rain > 1mm), avg over folds ===")
    print(f"  Accuracy: {np.mean(accs):.3f}")
    print(f"  F1 score: {np.mean(f1s):.3f}")
    print(f"  Avg rain rate in test folds: {np.mean(rain_rates):.3f}")

    rain_model = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, class_weight="balanced")
    rain_model.fit(X, y_rain)

    joblib.dump({"model": temp_model, "features": FEATURE_COLUMNS}, MODEL_TEMP_PATH)
    joblib.dump({"model": rain_model, "features": FEATURE_COLUMNS}, MODEL_RAIN_PATH)
    print(f"\nSaved models to {MODEL_TEMP_PATH} and {MODEL_RAIN_PATH}")

    if rf_mae > baseline_mae * 0.98 and hgb_mae > baseline_mae * 0.98:
        print(
            "\nNote: the model is close to or behind the persistence baseline. This is a known,\n"
            "honest result in weather ML — day-ahead temperature is highly autocorrelated, so\n"
            "persistence is a hard baseline to beat with only ~5 years of daily data. To push\n"
            "further: fetch more years of history, add features from neighboring weather stations,\n"
            "or report this result transparently in your writeup as an expected finding rather\n"
            "than a failure — it demonstrates you evaluated rigorously instead of only optimizing\n"
            "for a headline number."
        )


if __name__ == "__main__":
    main()
