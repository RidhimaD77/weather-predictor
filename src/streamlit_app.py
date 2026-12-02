import os
import sys
from pathlib import Path

# Add src to python path before local imports
SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

import importlib

try:
    predict_live = importlib.import_module("predict_live")
    importlib.reload(predict_live)
except Exception:
    predict_live = importlib.import_module("src.predict_live")
    importlib.reload(predict_live)

try:
    logger = importlib.import_module("logger")
    importlib.reload(logger)
except Exception:
    logger = importlib.import_module("src.logger")
    importlib.reload(logger)

try:
    fetch_historical = importlib.import_module("fetch_historical")
    importlib.reload(fetch_historical)
except Exception:
    fetch_historical = importlib.import_module("src.fetch_historical")
    importlib.reload(fetch_historical)

get_live_prediction = getattr(predict_live, "get_live_prediction")
geocode_city = getattr(predict_live, "geocode_city")
fetch_geospatial_weather_data = getattr(predict_live, "fetch_geospatial_weather_data")

get_accuracy_summary = getattr(logger, "get_accuracy_summary")
log_new_prediction = getattr(logger, "log_new_prediction")
backfill_actuals = getattr(logger, "backfill_actuals")
seed_historical_predictions = getattr(logger, "seed_historical_predictions")

LAT = getattr(fetch_historical, "LAT", 20.0059)
LON = getattr(fetch_historical, "LON", 73.7910)
LOCATION_NAME = getattr(fetch_historical, "LOCATION_NAME", "Nashik")






# Page configuration
st.set_page_config(
    page_title="Weather Pattern Prediction System",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Preset locations
PRESET_CITIES = {
    "Nashik": {"lat": 20.0059, "lon": 73.7910, "country": "India"},
    "Mumbai": {"lat": 19.0760, "lon": 72.8777, "country": "India"},
    "Delhi": {"lat": 28.6139, "lon": 77.2090, "country": "India"},
    "London": {"lat": 51.5074, "lon": -0.1278, "country": "United Kingdom"},
    "New York": {"lat": 40.7128, "lon": -74.0060, "country": "United States"},
    "Tokyo": {"lat": 35.6762, "lon": 139.6503, "country": "Japan"},
    "Sydney": {"lat": -33.8688, "lon": 151.2093, "country": "Australia"},
    "Dubai": {"lat": 25.2048, "lon": 55.2708, "country": "UAE"},
}

import textwrap

def inject_custom_css(theme: str):
    """Injects dynamic background styles, keyframe animations, and full-dashboard theme matching."""
    
    if theme == "rain":
        # Dark Black / Gray theme with storm clouds, lightning flash, and realistic falling raindrops animation
        theme_css = textwrap.dedent("""
<style>
.stApp {
    background: linear-gradient(180deg, #050811 0%, #0c1220 40%, #151e33 100%) !important;
    color: #f3f4f6;
    animation: fadeIn 0.6s ease-out;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #030509 0%, #080d17 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
}

/* Lightning Flash Animation */
.lightning-flash {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 100vh;
    background: rgba(224, 242, 254, 0.12);
    pointer-events: none;
    z-index: 0;
    opacity: 0;
    animation: lightning 8s ease-in-out infinite;
}

@keyframes lightning {
    0%, 91%, 95%, 100% { opacity: 0; }
    92% { opacity: 0.65; }
    93% { opacity: 0.15; }
    94% { opacity: 0.85; }
}

/* Storm Cloud Animations */
.cloud-container {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 35vh;
    pointer-events: none;
    z-index: 0;
    overflow: hidden;
}

.storm-cloud {
    position: absolute;
    background: rgba(30, 41, 59, 0.85);
    border-radius: 100px;
    filter: blur(8px);
    box-shadow: inset 0 0 20px rgba(0, 0, 0, 0.5);
}

.storm-cloud::before, .storm-cloud::after {
    content: '';
    position: absolute;
    background: rgba(30, 41, 59, 0.85);
    border-radius: 50%;
}

.storm-cloud-1 {
    width: 320px;
    height: 100px;
    top: 15px;
    left: -100px;
    animation: drift-storm 35s linear infinite;
}
.storm-cloud-1::before { width: 140px; height: 140px; top: -60px; left: 40px; }
.storm-cloud-1::after { width: 110px; height: 110px; top: -45px; left: 150px; }

.storm-cloud-2 {
    width: 400px;
    height: 120px;
    top: 5px;
    right: -150px;
    animation: drift-storm-rev 45s linear infinite;
}
.storm-cloud-2::before { width: 170px; height: 170px; top: -75px; left: 60px; }
.storm-cloud-2::after { width: 130px; height: 130px; top: -55px; left: 190px; }

@keyframes drift-storm {
    0% { transform: translateX(0); }
    50% { transform: translateX(110vw); }
    100% { transform: translateX(0); }
}
@keyframes drift-storm-rev {
    0% { transform: translateX(0); }
    50% { transform: translateX(-110vw); }
    100% { transform: translateX(0); }
}

/* Rain Animation Overlay */
.rain-container {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 100vh;
    pointer-events: none;
    z-index: 0;
    overflow: hidden;
}

.drop {
    position: absolute;
    background: linear-gradient(transparent, rgba(147, 197, 253, 0.85));
    width: 2px;
    height: 55px;
    opacity: 0.8;
    animation: fall 0.7s linear infinite;
}

@keyframes fall {
    0% { transform: translateY(-100px) rotate(10deg); }
    100% { transform: translateY(105vh) rotate(10deg); }
}

.weather-card, .metric-box, .forecast-card {
    background: rgba(15, 23, 42, 0.82) !important;
    border: 1px solid rgba(96, 165, 250, 0.25) !important;
    backdrop-filter: blur(16px);
    border-radius: 16px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.5);
    transition: transform 0.3s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.3s ease, border-color 0.3s ease;
}
.forecast-card:hover, .weather-card:hover {
    transform: translateY(-8px) scale(1.02) !important;
    box-shadow: 0 20px 40px rgba(59, 130, 246, 0.35) !important;
    border-color: rgba(96, 165, 250, 0.6) !important;
}

.badge-rain {
    background: rgba(59, 130, 246, 0.3);
    color: #60a5fa;
    border: 1px solid rgba(96, 165, 250, 0.5);
}
</style>

<div class="lightning-flash"></div>

<div class="cloud-container">
    <div class="storm-cloud storm-cloud-1"></div>
    <div class="storm-cloud storm-cloud-2"></div>
</div>

<div class="rain-container">
    <div class="drop" style="left: 4%; animation-duration: 0.65s; animation-delay: 0.1s;"></div>
    <div class="drop" style="left: 11%; animation-duration: 0.85s; animation-delay: 0.35s;"></div>
    <div class="drop" style="left: 18%; animation-duration: 0.6s; animation-delay: 0.15s;"></div>
    <div class="drop" style="left: 25%; animation-duration: 0.75s; animation-delay: 0.5s;"></div>
    <div class="drop" style="left: 33%; animation-duration: 0.7s; animation-delay: 0.2s;"></div>
    <div class="drop" style="left: 41%; animation-duration: 0.8s; animation-delay: 0.4s;"></div>
    <div class="drop" style="left: 48%; animation-duration: 0.65s; animation-delay: 0.05s;"></div>
    <div class="drop" style="left: 55%; animation-duration: 0.9s; animation-delay: 0.3s;"></div>
    <div class="drop" style="left: 63%; animation-duration: 0.68s; animation-delay: 0.12s;"></div>
    <div class="drop" style="left: 70%; animation-duration: 0.82s; animation-delay: 0.45s;"></div>
    <div class="drop" style="left: 77%; animation-duration: 0.62s; animation-delay: 0.22s;"></div>
    <div class="drop" style="left: 84%; animation-duration: 0.88s; animation-delay: 0.38s;"></div>
    <div class="drop" style="left: 91%; animation-duration: 0.72s; animation-delay: 0.52s;"></div>
    <div class="drop" style="left: 96%; animation-duration: 0.78s; animation-delay: 0.18s;"></div>
</div>
""")
    elif theme == "sunny":
        # Warm Golden Sun theme with pulsing sun disc, rotating sun rays, and floating solar particles
        theme_css = textwrap.dedent("""
<style>
.stApp {
    background: linear-gradient(135deg, #3b1700 0%, #7c2d12 35%, #c2410c 70%, #ea580c 100%) !important;
    color: #fff7ed;
    animation: fadeIn 0.6s ease-out;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #240d00 0%, #451a03 100%) !important;
    border-right: 1px solid rgba(251, 191, 36, 0.2) !important;
}

/* Solar Animation Elements */
.sun-overlay {
    position: fixed;
    top: -80px;
    right: -80px;
    width: 480px;
    height: 480px;
    pointer-events: none;
    z-index: 0;
}

/* Rotating Sun Rays */
.sun-rays {
    position: absolute;
    width: 100%;
    height: 100%;
    border-radius: 50%;
    background: repeating-conic-gradient(
        rgba(251, 191, 36, 0.22) 0deg 15deg,
        transparent 15deg 30deg
    );
    animation: rotate-rays 22s linear infinite;
}

@keyframes rotate-rays {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

/* Pulsing Sun Disc */
.sun-disc {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 260px;
    height: 260px;
    border-radius: 50%;
    background: radial-gradient(circle, #fef08a 0%, #fde047 30%, #f59e0b 60%, rgba(245, 158, 11, 0.1) 100%);
    box-shadow: 0 0 100px 45px rgba(251, 191, 36, 0.5);
    animation: pulse-disc 4s ease-in-out infinite alternate;
}

@keyframes pulse-disc {
    0% { transform: translate(-50%, -50%) scale(0.92); opacity: 0.85; }
    100% { transform: translate(-50%, -50%) scale(1.08); opacity: 1; }
}

/* Floating Solar Dust Particles */
.solar-particle {
    position: fixed;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: rgba(254, 240, 138, 0.8);
    box-shadow: 0 0 10px #fef08a;
    pointer-events: none;
    z-index: 0;
    animation: float-particle 7s ease-in-out infinite alternate;
}

@keyframes float-particle {
    0% { transform: translateY(0) translateX(0); opacity: 0.3; }
    100% { transform: translateY(-80px) translateX(40px); opacity: 0.9; }
}

.weather-card, .metric-box, .forecast-card {
    background: rgba(45, 19, 4, 0.82) !important;
    border: 1px solid rgba(251, 191, 36, 0.35) !important;
    backdrop-filter: blur(16px);
    border-radius: 16px;
    box-shadow: 0 8px 32px 0 rgba(180, 83, 9, 0.4);
    transition: transform 0.3s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.3s ease, border-color 0.3s ease;
}
.forecast-card:hover, .weather-card:hover {
    transform: translateY(-8px) scale(1.02) !important;
    box-shadow: 0 20px 40px rgba(245, 158, 11, 0.4) !important;
    border-color: rgba(253, 224, 71, 0.7) !important;
}

.badge-sunny {
    background: rgba(251, 191, 36, 0.3);
    color: #fef08a;
    border: 1px solid rgba(253, 224, 71, 0.6);
}
</style>

<div class="sun-overlay">
    <div class="sun-rays"></div>
    <div class="sun-disc"></div>
</div>

<div class="solar-particle" style="top: 20%; right: 25%; animation-delay: 0.2s;"></div>
<div class="solar-particle" style="top: 35%; right: 40%; animation-delay: 1.5s;"></div>
<div class="solar-particle" style="top: 50%; right: 15%; animation-delay: 2.8s;"></div>
<div class="solar-particle" style="top: 70%; right: 30%; animation-delay: 0.9s;"></div>
""")
    else:
        # Clear Blue Sky theme with floating fluffy white clouds & shimmer
        theme_css = textwrap.dedent("""
<style>
.stApp {
    background: linear-gradient(135deg, #0284c7 0%, #0369a1 40%, #0f172a 90%) !important;
    color: #f0f7ff;
    animation: fadeIn 0.6s ease-out;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #024e77 0%, #0a1b33 100%) !important;
    border-right: 1px solid rgba(147, 197, 253, 0.2) !important;
}

/* Fluffy White Cloud Animations */
.sky-cloud-container {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 40vh;
    pointer-events: none;
    z-index: 0;
    overflow: hidden;
}

.white-cloud {
    position: absolute;
    background: rgba(255, 255, 255, 0.28);
    border-radius: 100px;
    filter: blur(4px);
    box-shadow: 0 8px 24px rgba(255, 255, 255, 0.2);
}

.white-cloud::before, .white-cloud::after {
    content: '';
    position: absolute;
    background: rgba(255, 255, 255, 0.28);
    border-radius: 50%;
}

.white-cloud-1 {
    width: 280px;
    height: 90px;
    top: 20px;
    left: -120px;
    animation: float-white-cloud 38s linear infinite;
}
.white-cloud-1::before { width: 120px; height: 120px; top: -50px; left: 35px; }
.white-cloud-1::after { width: 95px; height: 95px; top: -35px; left: 130px; }

.white-cloud-2 {
    width: 360px;
    height: 110px;
    top: 60px;
    right: -140px;
    animation: float-white-cloud-rev 48s linear infinite;
}
.white-cloud-2::before { width: 150px; height: 150px; top: -65px; left: 50px; }
.white-cloud-2::after { width: 115px; height: 115px; top: -45px; left: 170px; }

@keyframes float-white-cloud {
    0% { transform: translateX(0); }
    50% { transform: translateX(115vw); }
    100% { transform: translateX(0); }
}
@keyframes float-white-cloud-rev {
    0% { transform: translateX(0); }
    50% { transform: translateX(-115vw); }
    100% { transform: translateX(0); }
}

.weather-card, .metric-box, .forecast-card {
    background: rgba(15, 23, 42, 0.78) !important;
    border: 1px solid rgba(147, 197, 253, 0.3) !important;
    backdrop-filter: blur(16px);
    border-radius: 16px;
    box-shadow: 0 8px 32px 0 rgba(2, 132, 199, 0.3);
    transition: transform 0.3s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.3s ease, border-color 0.3s ease;
}
.forecast-card:hover, .weather-card:hover {
    transform: translateY(-8px) scale(1.02) !important;
    box-shadow: 0 20px 40px rgba(56, 189, 248, 0.4) !important;
    border-color: rgba(186, 230, 253, 0.7) !important;
}

.badge-clear {
    background: rgba(56, 189, 248, 0.3);
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.5);
}
</style>

<div class="sky-cloud-container">
    <div class="white-cloud white-cloud-1"></div>
    <div class="white-cloud white-cloud-2"></div>
</div>
""")


        
    common_css = textwrap.dedent("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200');

/* Streamlit Core Header Transparent Background & Zero Top Gap */
header[data-testid="stHeader"] {
    background: transparent !important;
    z-index: 100;
}

/* Eliminate large top whitespace gap across main layout and sidebar */
.block-container,
[data-testid="stMainBlockContainer"],
.main .block-container,
div.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 2rem !important;
}

[data-testid="stSidebar"],
[data-testid="stSidebarContent"],
[data-testid="stSidebarUserContent"],
[data-testid="stSidebarHeader"],
[data-testid="stSidebar"] .block-container,
section[data-testid="stSidebar"] > div {
    padding-top: 0.2rem !important;
    margin-top: 0rem !important;
}

[data-testid="stSidebarHeader"] {
    height: auto !important;
    min-height: 0rem !important;
    padding-top: 0.2rem !important;
    padding-bottom: 0rem !important;
}

/* Crucial Fix: Material Icons on Sidebar Collapse / Expand Button */
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button,
button[aria-label*="sidebar"],
button[aria-label*="Sidebar"] {
    color: #38bdf8 !important;
}

[data-testid="stSidebarCollapseButton"] *,
[data-testid="collapsedControl"] *,
button[aria-label*="sidebar"] *,
button[aria-label*="Sidebar"] * {
    font-family: 'Material Symbols Outlined', 'Material Symbols Rounded', 'Material Icons' !important;
    font-weight: normal !important;
    font-style: normal !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    display: inline-block !important;
    white-space: nowrap !important;
    word-wrap: normal !important;
    direction: ltr !important;
    -webkit-font-smoothing: antialiased !important;
}

/* Typography & Core Styling */
h1, h2, h3, h4, h5, h6, p, label {
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
}

.main-title {
    font-size: 2.3rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin-bottom: 0.2rem;
    background: linear-gradient(90deg, #ffffff, #e0f2fe);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.sub-title {
    font-size: 1.05rem;
    opacity: 0.85;
    margin-bottom: 1.5rem;
}

.hero-temp {
    font-size: 4rem;
    font-weight: 900;
    line-height: 1;
    margin: 0.5rem 0;
}

.animated-icon {
    display: inline-block;
    animation: float-icon 3s ease-in-out infinite alternate;
}
@keyframes float-icon {
    0% { transform: translateY(0px) rotate(0deg); }
    100% { transform: translateY(-7px) rotate(3deg); }
}

@keyframes fadeIn {
    0% { opacity: 0; transform: translateY(15px); }
    100% { opacity: 1; transform: translateY(0); }
}

.forecast-card {
    padding: 1.2rem;
    text-align: center;
    transition: transform 0.3s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.3s ease;
}
.forecast-card:hover {
    transform: translateY(-8px) scale(1.02);
    box-shadow: 0 16px 32px rgba(0,0,0,0.4);
}

.metric-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
}

/* Glassmorphic Dark Themed Table Styling */
.themed-table-container {
    width: 100%;
    max-height: 440px;
    overflow-x: auto;
    overflow-y: auto;
    border-radius: 14px;
    border: 1px solid rgba(255, 255, 255, 0.2);
    background: rgba(15, 23, 42, 0.75);
    backdrop-filter: blur(16px);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    margin: 1rem 0;
}

.themed-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.9rem;
    color: #f3f4f6;
    text-align: left;
}

.themed-table th {
    position: sticky;
    top: 0;
    z-index: 2;
    background: rgba(30, 41, 59, 0.95);
    color: #38bdf8;
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 12px 16px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.15);
}


.themed-table td {
    padding: 11px 16px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    font-size: 0.9rem;
    color: #f0f9ff;
}

.themed-table tr:hover {
    background: rgba(56, 189, 248, 0.12);
}

.badge-success {
    background: rgba(16, 185, 129, 0.25);
    color: #34d399;
    border: 1px solid rgba(52, 211, 153, 0.4);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}

.badge-danger {
    background: rgba(239, 68, 68, 0.25);
    color: #f87171;
    border: 1px solid rgba(248, 113, 113, 0.4);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}

/* Streamlit Native DataFrame Theme Matching Overrides */
div[data-testid="stDataFrame"],
div[data-testid="stTable"],
.stDataFrame {
    background-color: rgba(15, 23, 42, 0.75) !important;
    border-radius: 14px !important;
    border: 1px solid rgba(147, 197, 253, 0.3) !important;
    color: #ffffff !important;
}

/* Radio Button Styling & High Contrast Highlighting */
div[data-testid="stRadio"] > label {
    color: #38bdf8 !important;
    font-size: 1.15rem !important;
    font-weight: 800 !important;
    margin-bottom: 0.5rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] {
    background: rgba(15, 23, 42, 0.85) !important;
    padding: 12px 18px !important;
    border-radius: 14px !important;
    border: 1px solid rgba(56, 189, 248, 0.5) !important;
    backdrop-filter: blur(16px) !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5) !important;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
}

div[data-testid="stRadio"] div[role="radiogroup"] label {
    background: rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    padding: 8px 16px !important;
    border-radius: 999px !important;
    transition: all 0.25s ease !important;
    cursor: pointer !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: rgba(56, 189, 248, 0.25) !important;
    border-color: #38bdf8 !important;
    transform: translateY(-2px);
}

div[data-testid="stRadio"] div[role="radiogroup"] label * {
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    text-shadow: 0 1px 3px rgba(0, 0, 0, 0.8) !important;
}

/* Mapbox Popup and Hover Tooltip Glassmorphic Dark Styling */
.mapboxgl-popup-content,
.mapboxgl-popup-content *,
div.mapboxgl-popup-content,
.mapboxgl-popup-content div,
.mapboxgl-popup-content span {
    background: rgba(15, 23, 42, 0.95) !important;
    color: #ffffff !important;
    border-radius: 12px !important;
    border: 1px solid rgba(56, 189, 248, 0.6) !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.7) !important;
    padding: 10px 14px !important;
    font-family: 'Inter', sans-serif !important;
}

.mapboxgl-popup-tip {
    border-top-color: rgba(15, 23, 42, 0.95) !important;
    border-bottom-color: rgba(15, 23, 42, 0.95) !important;
    border-left-color: rgba(15, 23, 42, 0.95) !important;
    border-right-color: rgba(15, 23, 42, 0.95) !important;
}

/* Plotly Hoverlabel Tooltip Dark Overrides */
.js-plotly-plot .plotly .hoverlayer .hovertext path {
    fill: rgba(15, 23, 42, 0.95) !important;
    stroke: rgba(56, 189, 248, 0.6) !important;
}

.js-plotly-plot .plotly .hoverlayer .hovertext text,
.js-plotly-plot .plotly .hoverlayer .hovertext tspan {
    fill: #ffffff !important;
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* Sidebar Styling & Search Section Highlighting */



[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4 {
    color: #ffffff !important;
    font-weight: 700 !important;
    text-shadow: 0 2px 4px rgba(0,0,0,0.4);
}

/* Highlighting Search Any City label */
.search-header {
    font-size: 1.15rem;
    font-weight: 800;
    color: #38bdf8 !important;
    margin-top: 1rem;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 8px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* Input Boxes, Search Box, and Dropdowns in Theme */
div[data-baseweb="input"],
div[data-baseweb="input"] > div,
div[data-testid="stTextInput"] input,
div[data-baseweb="select"],
div[data-baseweb="select"] > div {
    background-color: rgba(15, 23, 42, 0.75) !important;
    color: #ffffff !important;
    border: 1px solid rgba(147, 197, 253, 0.3) !important;
    border-radius: 12px !important;
}

div[data-testid="stTextInput"] input {
    color: #ffffff !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}

div[data-testid="stTextInput"] input::placeholder {
    color: rgba(224, 242, 254, 0.7) !important;
}

div[data-baseweb="input"]:focus-within,
div[data-baseweb="select"]:focus-within {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.35) !important;
}

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p {
    color: #e0f2fe !important;
}

/* Button styling */
.stButton > button {
    border-radius: 12px !important;
    font-weight: 600 !important;
    background: rgba(56, 189, 248, 0.15) !important;
    color: #ffffff !important;
    border: 1px solid rgba(56, 189, 248, 0.3) !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: rgba(56, 189, 248, 0.3) !important;
    border-color: rgba(56, 189, 248, 0.6) !important;
    transform: translateY(-1px);
}

/* Tabs styling */
button[data-baseweb="tab"] {
    background: rgba(255, 255, 255, 0.05) !important;
    border-radius: 8px 8px 0 0 !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    padding: 10px 20px !important;
}
button[data-baseweb="tab"] * {
    color: #ffffff !important;
    font-weight: 700 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(255, 255, 255, 0.15) !important;
    border-bottom: 2px solid #38bdf8 !important;
}

/* Metric Cards Styling & High Contrast Labels */
div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.07) !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    padding: 1.2rem !important;
    border-radius: 14px !important;
    backdrop-filter: blur(12px) !important;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] *,
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] p {
    color: #e0f2fe !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    text-shadow: 0 1px 3px rgba(0,0,0,0.6) !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] *,
div[data-testid="stMetricValue"] div {
    color: #ffffff !important;
    font-weight: 900 !important;
    font-size: 2.2rem !important;
    text-shadow: 0 2px 5px rgba(0,0,0,0.5) !important;
}

/* Alert Banners (st.info / st.warning / st.error) */
div[data-testid="stAlert"],
div[data-testid="stNotification"],
.stAlert {
    background: rgba(15, 23, 42, 0.8) !important;
    border: 1px solid rgba(56, 189, 248, 0.3) !important;
    border-radius: 12px !important;
    backdrop-filter: blur(12px) !important;
}

div[data-testid="stAlert"] *,
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] div {
    color: #f0f7ff !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
}

/* Subheaders & Heading Contrast across all themes */
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, .stMarkdown h5,
.stMarkdown p, .stMarkdown span {
    color: #ffffff !important;
    text-shadow: 0 1px 3px rgba(0,0,0,0.5);
}

/* Plotly SVG Text Force High Contrast */
.js-plotly-plot .plotly .main-svg text,
.js-plotly-plot .plotly .gtitle,
.js-plotly-plot .plotly .xtick text,
.js-plotly-plot .plotly .ytick text,
.js-plotly-plot .plotly .legendtext {
    fill: #ffffff !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}
</style>
""")


    
    st.markdown(common_css + theme_css, unsafe_allow_html=True)



# Main Application Logic
def main():
    # Sidebar - Location Selector & Options
    st.sidebar.markdown("## 🌤️ Weather Predictor")
    st.sidebar.markdown("### 🗺️ Select Location")

    
    if "selected_lat" not in st.session_state:
        st.session_state.selected_lat = LAT
        st.session_state.selected_lon = LON
        st.session_state.selected_name = LOCATION_NAME
        
    def update_location(lat, lon, name):
        st.session_state.selected_lat = lat
        st.session_state.selected_lon = lon
        st.session_state.selected_name = name

    def on_preset_change():
        choice = st.session_state.preset_city_select
        city_info = PRESET_CITIES[choice]
        update_location(city_info["lat"], city_info["lon"], choice)

    current_preset_idx = list(PRESET_CITIES.keys()).index(st.session_state.selected_name) if st.session_state.selected_name in PRESET_CITIES else 0
    st.sidebar.selectbox(
        "Popular Cities",
        options=list(PRESET_CITIES.keys()),
        index=current_preset_idx,
        key="preset_city_select",
        on_change=on_preset_change
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("<div class='search-header'>🔍 Search Any City</div>", unsafe_allow_html=True)
    search_query = st.sidebar.text_input("Enter city name...", placeholder="e.g. Paris, Tokyo, Pune")
    
    if search_query:
        with st.spinner("Searching..."):
            results = geocode_city(search_query)
            if results:
                options = {
                    f"{r['name']}, {r.get('admin1', '')} ({r.get('country', '')})": (r['latitude'], r['longitude'], r['name'])
                    for r in results
                }

                def on_search_select_change():
                    sel = st.session_state.search_city_select
                    if sel in options:
                        lat, lon, name = options[sel]
                        update_location(lat, lon, name)

                selected_result = st.sidebar.selectbox(
                    "Matching Cities:",
                    options=list(options.keys()),
                    key="search_city_select",
                    on_change=on_search_select_change
                )
                
                # Auto-update location immediately for top match
                if selected_result in options:
                    top_lat, top_lon, top_name = options[selected_result]
                    if (st.session_state.selected_lat != top_lat or st.session_state.selected_lon != top_lon):
                        update_location(top_lat, top_lon, top_name)
                        st.rerun()
            else:
                st.sidebar.warning("No location matches found.")
                

    # Fetch live predictions and 7-day forecast
    with st.spinner(f"Fetching weather patterns for {st.session_state.selected_name}..."):
        try:
            pred_data = get_live_prediction(
                st.session_state.selected_lat,
                st.session_state.selected_lon,
                st.session_state.selected_name
            )
        except Exception as e:
            st.error(f"Failed to fetch live prediction: {e}")
            st.stop()
            
    # Inject dynamic CSS based on active weather theme
    active_theme = pred_data.get("active_theme", "clear")
    inject_custom_css(active_theme)
    
    # Main Header
    header_col1, header_col2 = st.columns([3, 1])
    with header_col1:
        st.markdown(f"<div class='main-title'>Weather Pattern Prediction System</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='sub-title'>Live Machine Learning Inference & 7-Day Forecast for <b>{pred_data['location']}</b></div>", unsafe_allow_html=True)
    with header_col2:
        theme_badges = {
            "rain": ("🌧️ Rainy Theme", "badge-rain"),
            "sunny": ("☀️ Sunny Theme", "badge-sunny"),
            "clear": ("🌤️ Clear Theme", "badge-clear")
        }
        label, badge_class = theme_badges.get(active_theme, ("🌤️ Clear Theme", "badge-clear"))
        st.markdown(f"<br><span class='metric-pill {badge_class}' style='font-size:1rem;'>{label}</span>", unsafe_allow_html=True)

    # Hero Row: Current Observed vs Tomorrow's ML Prediction
    hero_col1, hero_col2 = st.columns([1, 1])
    
    with hero_col1:
        st.markdown(f"""
        <div class="weather-card" style="padding: 1.8rem;">
            <div style="font-size:0.9rem; font-weight:700; opacity:0.8; letter-spacing:1px; text-transform:uppercase;">
                🤖 ML PREDICTED MAX TEMP (TOMORROW)
            </div>
            <div class="hero-temp" style="color: {'#60a5fa' if active_theme == 'rain' else '#fef08a' if active_theme == 'sunny' else '#38bdf8'};">
                {pred_data['predicted_temp_max']}°C
            </div>
            <div style="margin-top: 1rem; display: flex; gap: 1rem; align-items: center;">
                <span class="metric-pill {'badge-rain' if pred_data['rain_predicted'] else 'badge-clear'}">
                    {'🌧️ Rain Predicted' if pred_data['rain_predicted'] else '☀️ Clear / No Rain'}
                </span>
                <span style="font-size: 0.95rem; opacity: 0.9;">
                    Rain Probability: <b>{int(pred_data['rain_probability'] * 100)}%</b>
                </span>
            </div>
            <div style="margin-top: 1rem; font-size: 0.85rem; opacity: 0.7;">
                Target Date: <b>{pred_data['prediction_for']}</b> (Generated live from recent weather lag patterns)
            </div>
        </div>
        """, unsafe_allow_html=True)

    with hero_col2:
        st.markdown(f"""
        <div class="weather-card" style="padding: 1.8rem;">
            <div style="font-size:0.9rem; font-weight:700; opacity:0.8; letter-spacing:1px; text-transform:uppercase;">
                📡 LAST OBSERVED WEATHER ({pred_data['as_of']})
            </div>
            <div class="hero-temp">
                {pred_data['last_observed_temp_max']}°C
            </div>
            <div style="margin-top: 1rem; display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.5rem; text-align: center;">
                <div style="background: rgba(255,255,255,0.05); padding: 8px; border-radius: 8px;">
                    <div style="font-size:0.75rem; opacity:0.7;">MIN TEMP</div>
                    <div style="font-size:1.1rem; font-weight:700;">{pred_data['last_observed_temp_min']}°C</div>
                </div>
                <div style="background: rgba(255,255,255,0.05); padding: 8px; border-radius: 8px;">
                    <div style="font-size:0.75rem; opacity:0.7;">PRECIPITATION</div>
                    <div style="font-size:1.1rem; font-weight:700;">{pred_data['last_observed_precip']} mm</div>
                </div>
                <div style="background: rgba(255,255,255,0.05); padding: 8px; border-radius: 8px;">
                    <div style="font-size:0.75rem; opacity:0.7;">HUMIDITY</div>
                    <div style="font-size:1.1rem; font-weight:700;">{pred_data.get('last_observed_humidity', 'N/A')}%</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Tabs for 7-Day Forecast, Accuracy Track Record, and Geospatial Weather Map
    tab1, tab2, tab3 = st.tabs(["📅 7-Day Forecast", "📊 Accuracy Track Record", "🗺️ Geospatial Weather Map"])



    with tab1:
        st.subheader("📅 Next 7 Days Forecast")
        forecast_items = pred_data.get("forecast_7days", [])
        
        if forecast_items:
            # Render responsive grid of 7 day forecast cards
            cols = st.columns(len(forecast_items))
            for idx, item in enumerate(forecast_items):
                with cols[idx]:
                    st.markdown(textwrap.dedent(f"""
                        <div class="forecast-card">
                            <div style="font-size:0.85rem; font-weight:700; opacity:0.9;">{item['day_name']}</div>
                            <div style="font-size:2.2rem; margin:0.4rem 0;" class="animated-icon">{item['icon']}</div>
                            <div style="font-size:0.8rem; opacity:0.8; height:28px; line-height:1.2;">{item['condition']}</div>
                            <div style="font-size:1.2rem; font-weight:800; margin-top:0.4rem;">{item['temp_max']}°</div>
                            <div style="font-size:0.85rem; opacity:0.7;">{item['temp_min']}°</div>
                            <div style="margin-top:0.6rem; font-size:0.75rem; color:#60a5fa;">
                                💧 {item['rain_prob']}% rain
                            </div>
                        </div>
                    """), unsafe_allow_html=True)


            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Plotly 7-Day Temperature Trend Line
            dates = [item["day_name"] for item in forecast_items]
            max_temps = [item["temp_max"] for item in forecast_items]
            min_temps = [item["temp_min"] for item in forecast_items]
            
            title_color = "#fef08a" if active_theme == "sunny" else "#e0f2fe"
            line_max = "#fbbf24" if active_theme == "sunny" else "#60a5fa" if active_theme == "rain" else "#38bdf8"
            line_min = "#fed7aa" if active_theme == "sunny" else "#a5f3fc" if active_theme == "rain" else "#93c5fd"

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=dates, y=max_temps, name="Max Temp (°C)",
                line=dict(color=line_max, width=4),
                mode='lines+markers',
                marker=dict(size=8, color=line_max)
            ))
            fig.add_trace(go.Scatter(
                x=dates, y=min_temps, name="Min Temp (°C)",
                line=dict(color=line_min, width=3, dash="dash"),
                mode='lines+markers',
                marker=dict(size=7, color=line_min)
            ))
            fig.update_layout(
                title=dict(
                    text="📈 7-Day Temperature Projection",
                    font=dict(color=title_color, size=20, family="Inter"),
                    x=0
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#ffffff", family="Inter"),
                xaxis=dict(
                    showgrid=False,
                    tickfont=dict(color="#ffffff", size=13),
                    title_font=dict(color="#ffffff")
                ),
                yaxis=dict(
                    gridcolor="rgba(255,255,255,0.18)",
                    tickfont=dict(color="#ffffff", size=13),
                    title=dict(text="Temperature (°C)", font=dict(color="#ffffff", size=14))
                ),
                margin=dict(l=25, r=25, t=55, b=25),
                legend=dict(
                    font=dict(color="#ffffff", size=12),
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                )
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("📊 Accuracy Track Record")
        
        # Trigger daily log sync and auto-seed past predictions if log is empty
        try:
            log_new_prediction(pred_data)
            backfill_actuals(st.session_state.selected_lat, st.session_state.selected_lon)
            summary = get_accuracy_summary(last_n=30)
            if summary["n_scored"] == 0:
                seed_historical_predictions(st.session_state.selected_lat, st.session_state.selected_lon, days=14)
                summary = get_accuracy_summary(last_n=30)
        except Exception:
            summary = get_accuracy_summary(last_n=30)

        t3_col1, t3_col2 = st.columns([3, 1])
        with t3_col2:
            if st.button("⚡ Backfill 14-Day Track Record"):
                with st.spinner("Calculating historical model accuracy..."):
                    seed_historical_predictions(st.session_state.selected_lat, st.session_state.selected_lon, days=14)
                    st.rerun()

        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric("Total Scored Predictions", summary["n_scored"])
        with col_m2:
            st.metric("Mean Absolute Error (MAE)", f"{summary['avg_temp_error']}°C" if summary['avg_temp_error'] is not None else "N/A")
        with col_m3:
            st.metric("Rain Classification Accuracy", f"{int(summary['rain_accuracy'] * 100)}%" if summary['rain_accuracy'] is not None else "N/A")
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        if summary["history"]:
            st.markdown("#### Historical Predictions vs Actual Outcomes")
            
            rows_list = []
            for item in summary["history"]:
                badge = '<span class="badge-success">✅ Correct</span>' if item["rain_correct"] else '<span class="badge-danger">❌ Missed</span>'
                rows_list.append(f"<tr><td><b>{item['date']}</b></td><td><b>{item['predicted_temp_max']}°C</b></td><td>{item['actual_temp_max']}°C</td><td>{item['temp_error']}°C</td><td>{badge}</td></tr>")

            table_rows_html = "".join(rows_list)
            table_full_html = f'<div class="themed-table-container"><table class="themed-table"><thead><tr><th>Target Date</th><th>Predicted Max Temp</th><th>Actual Max Temp</th><th>Temp Error</th><th>Rain Prediction</th></tr></thead><tbody>{table_rows_html}</tbody></table></div>'
            st.markdown(table_full_html, unsafe_allow_html=True)

            hist_df = pd.DataFrame(summary["history"])
            
            # Interactive Chart
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Scatter(
                x=hist_df["date"], y=hist_df["predicted_temp_max"],
                name="Predicted Max Temp", mode="lines+markers", line=dict(color="#38bdf8", width=3)
            ))
            fig_hist.add_trace(go.Scatter(
                x=hist_df["date"], y=hist_df["actual_temp_max"],
                name="Actual Max Temp", mode="lines+markers", line=dict(color="#10b981", width=3)
            ))

            fig_hist.update_layout(
                title=dict(
                    text="Model Accuracy Performance",
                    font=dict(color="#ffffff", size=18, family="Inter")
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#ffffff", family="Inter"),
                xaxis=dict(
                    showgrid=False,
                    tickfont=dict(color="#ffffff", size=12)
                ),
                yaxis=dict(
                    gridcolor="rgba(255,255,255,0.18)",
                    tickfont=dict(color="#ffffff", size=12),
                    title=dict(text="Temperature (°C)", font=dict(color="#ffffff", size=13))
                ),
                legend=dict(font=dict(color="#ffffff", size=12))
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("No historical accuracy logs available yet. Click '⚡ Backfill 14-Day Track Record' above to populate past accuracy performance statistics!")

    with tab3:


        st.subheader("🗺️ Interactive Geospatial Weather Map")
        st.write("Explore multi-city live geospatial weather metrics, temperature heatmaps, precipitation layers, wind vectors, storm tracking alerts, and air quality indices.")
        
        with st.spinner("Fetching geospatial weather observation feed..."):
            map_df = fetch_geospatial_weather_data()
        
        layer_col1, layer_col2 = st.columns([3, 1])
        with layer_col1:
            selected_layer = st.radio(
                "Select Weather Visualization Layer:",
                options=[
                    "🌡️ Temperature Heatmap",
                    "🌧️ Rainfall Intensity Layer",
                    "💨 Wind Speed & Vectors",
                    "⚡ Storm Tracker Alerts",
                    "🟢 Air Quality Index (AQI)"
                ],
                horizontal=True,
                key="map_layer_radio"
            )
        with layer_col2:
            st.markdown("<div style='text-align:right; margin-top:0.5rem;'><span class='badge-clear'>📡 LIVE SATELLITE FEED</span></div>", unsafe_allow_html=True)
            
        if not map_df.empty:
            if "Temperature Heatmap" in selected_layer:
                fig_map = go.Figure(go.Scattermapbox(
                    lat=map_df["lat"],
                    lon=map_df["lon"],
                    mode="markers+text",
                    text=map_df["city"],
                    textposition="top center",
                    textfont=dict(color="#ffffff", size=12, family="Inter"),
                    marker=dict(
                        size=28,
                        color=map_df["temperature"],
                        colorscale=[[0, "#3b82f6"], [0.3, "#10b981"], [0.6, "#f59e0b"], [0.8, "#f97316"], [1.0, "#ef4444"]],
                        showscale=True,
                        colorbar=dict(title="Temp (°C)", tickfont=dict(color="#ffffff")),
                        opacity=0.9
                    ),
                    hovertemplate="<b>%{text}</b><br>Temperature: %{marker.color}°C<extra></extra>"
                ))
                st.caption("🔵 Cold (<15°C) • 🟢 Pleasant (15-25°C) • 🟡 Warm (25-30°C) • 🟠 Hot (30-35°C) • 🔴 Very Hot (>35°C)")
                
            elif "Rainfall" in selected_layer:
                fig_map = go.Figure(go.Scattermapbox(
                    lat=map_df["lat"],
                    lon=map_df["lon"],
                    mode="markers+text",
                    text=map_df["city"] + " " + map_df["rain_icon"],
                    textposition="top center",
                    textfont=dict(color="#ffffff", size=12, family="Inter"),
                    marker=dict(
                        size=26,
                        color=map_df["precipitation"],
                        colorscale="Blues",
                        showscale=True,
                        colorbar=dict(title="Rain (mm)", tickfont=dict(color="#ffffff")),
                        opacity=0.9
                    ),
                    hovertemplate="<b>%{text}</b><br>Precipitation: %{marker.color} mm<extra></extra>"
                ))
                rain_summaries = [f"<b>{r['city']}</b> {'🌧' * max(1, int(r['precipitation'])) if r['precipitation']>0 else '☁'}" for _, r in map_df.iterrows()]
                st.markdown("<div style='background:rgba(15,23,42,0.75); padding:10px 16px; border-radius:12px; font-size:0.9rem; border:1px solid rgba(147,197,253,0.3); color:#f0f9ff;'><b>Regional Rainfall Overview:</b> " + " &nbsp;|&nbsp; ".join(rain_summaries[:6]) + "</div><br>", unsafe_allow_html=True)

            elif "Wind" in selected_layer:
                fig_map = go.Figure(go.Scattermapbox(
                    lat=map_df["lat"],
                    lon=map_df["lon"],
                    mode="markers+text",
                    text=map_df["city"] + " " + map_df["wind_vector"],
                    textposition="top center",
                    textfont=dict(color="#ffffff", size=12, family="Inter"),
                    marker=dict(
                        size=24,
                        color=map_df["wind_speed"],
                        colorscale="Viridis",
                        showscale=True,
                        colorbar=dict(title="Wind Speed (km/h)", tickfont=dict(color="#ffffff")),
                        opacity=0.9
                    ),
                    hovertemplate="<b>%{text}</b><br>Wind Speed: %{marker.color} km/h<extra></extra>"
                ))
                st.caption("Wind direction arrows (↗↗↗ ↘↘↘ ↑↑↑) & velocity indicators")

            elif "Storm Tracker" in selected_layer:
                fig_map = go.Figure()
                for _, r in map_df.iterrows():
                    color = "#ef4444" if r["is_storm"] else "#38bdf8"
                    size = 32 if r["is_storm"] else 18
                    
                    fig_map.add_trace(go.Scattermapbox(
                        lat=[r["lat"]],
                        lon=[r["lon"]],
                        mode="markers+text",
                        text=[f"⚡ {r['city']}" if r["is_storm"] else r["city"]],
                        textposition="top center",
                        textfont=dict(color="#ffffff", size=12, family="Inter"),
                        marker=dict(size=size, color=color, opacity=0.95),
                        hovertemplate=f"<b>{r['city']}</b><br>Storm Status: {r['storm_type']}<br>Wind: {r['wind_speed']} km/h ({r['wind_direction']})<br>Risk: {r['risk_level']}<extra></extra>"
                    ))
                
                storms = map_df[map_df["is_storm"]]
                if not storms.empty:
                    for _, s in storms.iterrows():
                        st.warning(f"⚡ **{s['storm_type']}** detected in **{s['city']}** | Speed: **{int(s['wind_speed'])} km/h** | Direction: **{s['wind_direction']}** | Risk Level: **{s['risk_level']}**")
                else:
                    st.info("⚡ **Storm Tracker Alert**: All monitored regions are currently clear of severe cyclones or tornadoes!")

            else:
                fig_map = go.Figure(go.Scattermapbox(
                    lat=map_df["lat"],
                    lon=map_df["lon"],
                    mode="markers+text",
                    text=map_df["city"] + " (" + map_df["aqi_category"] + ")",
                    textposition="top center",
                    textfont=dict(color="#ffffff", size=12, family="Inter"),
                    marker=dict(
                        size=28,
                        color=map_df["aqi_val"],
                        colorscale=[[0, "#10b981"], [0.3, "#f59e0b"], [0.6, "#f97316"], [1.0, "#ef4444"]],
                        showscale=True,
                        colorbar=dict(title="AQI", tickfont=dict(color="#ffffff")),
                        opacity=0.9
                    ),
                    hovertemplate="<b>%{text}</b><br>AQI Value: %{marker.color}<extra></extra>"
                ))
                st.caption("🟢 Good (0-50) • 🟡 Moderate (51-100) • 🟠 Poor (101-200) • 🔴 Hazardous (>200)")

            fig_map.update_layout(
                mapbox=dict(
                    style="carto-darkmatter",
                    center=dict(lat=map_df["lat"].mean(), lon=map_df["lon"].mean()),
                    zoom=3.2
                ),
                margin=dict(l=0, r=0, t=0, b=0),
                height=520,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#ffffff", family="Inter"),
                hoverlabel=dict(
                    bgcolor="rgba(15, 23, 42, 0.95)",
                    font_size=13,
                    font_family="Inter",
                    font_color="#ffffff",
                    bordercolor="rgba(56, 189, 248, 0.6)"
                )
            )

            st.plotly_chart(fig_map, use_container_width=True)

            
            st.markdown("#### 🗺️ Regional Weather Observation Data")
            map_rows_list = []
            for _, r in map_df.iterrows():
                map_rows_list.append(f"<tr><td><b>{r['city']}</b> ({r['country']})</td><td>{r['temp_category']} ({r['temperature']}°C)</td><td>{r['rain_category']} ({r['precipitation']} mm)</td><td>{r['wind_vector']}</td><td>{r['aqi_category']} (AQI {r['aqi_val']})</td></tr>")
            
            map_rows_html = "".join(map_rows_list)
            st.markdown(f'<div class="themed-table-container"><table class="themed-table"><thead><tr><th>City</th><th>Temperature</th><th>Rainfall</th><th>Wind Velocity</th><th>Air Quality</th></tr></thead><tbody>{map_rows_html}</tbody></table></div>', unsafe_allow_html=True)


    # Refresh footer
    st.markdown("<br><hr>", unsafe_allow_html=True)
    st.caption("Weather Pattern Prediction System • Built with Streamlit, Python & Scikit-learn • Data powered by Open-Meteo")

if __name__ == "__main__":
    main()


