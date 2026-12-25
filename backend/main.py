r"""
Local-first FastAPI entrypoint for the YouTube Productivity Intelligence backend.

Run locally:
    .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api import analytics, classification, events, feedback, models, policy, training
from backend.config import APP_NAME, APP_VERSION, DEFAULT_TZ, SCHEMA_VERSION
from backend.ml.personal_model import get_personal_predictor
from backend.ml.predict import get_general_predictor
from backend.schemas import HealthResponse

app = FastAPI(title=APP_NAME, version=APP_VERSION)

# Allow only local development origins and Chrome extensions
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^(chrome-extension://.*|https?://(127\.0\.0\.1|localhost)(:\d+)?)$",
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Kuro-Admin-Token"],
)

app.include_router(classification.router)
app.include_router(events.router)
app.include_router(feedback.router)
app.include_router(analytics.router)
app.include_router(training.router)
app.include_router(models.router)
app.include_router(policy.router)

DASHBOARD_DIR = Path(__file__).resolve().parent / "dashboard"
if DASHBOARD_DIR.is_dir():
    app.mount("/dashboard/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="dashboard_static")


@app.get("/dashboard", include_in_schema=False)
def serve_dashboard():
    return FileResponse(DASHBOARD_DIR / "index.html")


@app.get("/demo", include_in_schema=False)
def serve_demo():
    return FileResponse(DASHBOARD_DIR / "demo.html")


@app.get("/", tags=["system"])
def root():
    return {
        "service": APP_NAME,
        "version": APP_VERSION,
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "links": {
            "demo": "/demo",
            "dashboard": "/dashboard",
            "health": "/health",
            "docs": "/docs",
            "models_status": "/api/v1/models/status",
            "daily_analytics": "/api/v1/analytics/daily",
            "weekly_analytics": "/api/v1/analytics/weekly",
            "review_queue": "/api/v1/youtube/review-queue",
        },
    }


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check():
    gen = get_general_predictor().status()
    per = get_personal_predictor().status()
    loaded = bool(gen.get("loaded"))
    return HealthResponse(
        status="ok" if loaded else "degraded",
        app_version=APP_VERSION,
        schema_version=SCHEMA_VERSION,
        general_model_loaded=loaded,
        general_model_version=gen.get("active_version"),
        personal_model_version=per.get("active_version"),
        timestamp=datetime.now(DEFAULT_TZ).isoformat(),
    )
