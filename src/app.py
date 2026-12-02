"""
Real-time prediction API. Every hit to /predict re-fetches fresh weather
data and re-runs inference — that's what makes it "real-time" rather than
a static report.

Run with:
    uvicorn app:app --reload --port 8000
Then visit http://localhost:8000/  for the dashboard
or       http://localhost:8000/predict  for raw JSON
"""
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from predict_live import get_live_prediction
from fetch_historical import LAT, LON, LOCATION_NAME
from logger import get_accuracy_summary

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(title="Real-time weather predictor")


@app.get("/predict")
def predict(lat: float = LAT, lon: float = LON, name: str = LOCATION_NAME):
    try:
        return get_live_prediction(lat, lon, name)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Prediction failed: {e}")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/accuracy")
def accuracy(last_n: int = 30):
    return get_accuracy_summary(last_n)


@app.get("/")
def dashboard():
    return FileResponse(BASE_DIR / "static" / "index.html")
