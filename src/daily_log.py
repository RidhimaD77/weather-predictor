"""
Run this once a day (e.g. via cron or Windows Task Scheduler) to:
  1. Backfill actual outcomes for past predictions whose date has now passed
  2. Log today's new prediction for tomorrow

Usage:
    python daily_log.py

Windows Task Scheduler: point it at this script, run daily at a fixed time
(e.g. 9am), "Start in" folder set to the src/ directory.

Linux/Mac cron example (runs daily at 9am):
    0 9 * * * cd /path/to/weather-predictor/src && /usr/bin/python3 daily_log.py
"""
from predict_live import get_live_prediction
from fetch_historical import LAT, LON, LOCATION_NAME
from logger import log_new_prediction, backfill_actuals


def main():
    filled = backfill_actuals(LAT, LON)
    print(f"Backfilled {filled} past prediction(s) with actual outcomes.")

    prediction = get_live_prediction(LAT, LON, LOCATION_NAME)
    log_new_prediction(prediction)


if __name__ == "__main__":
    main()
