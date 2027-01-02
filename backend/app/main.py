"""
Backend of the rain forecast dashboard.

Run from the project folder with:
    uvicorn backend.app.main:app --port 8000

Interactive documentation: http://localhost:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.v1 import cities, forecast, health, sensors
from backend.app.core.config import Settings, get_settings
from backend.app.db.database import create_tables
from backend.app.jobs.refresh_forecast import start_scheduler
from ml.src.inference.predictor import RainPredictor


def check_device_cities(settings: Settings, predictor: RainPredictor):
    """Find typing mistakes in DEVICE_CITIES when the backend starts, not at the first forecast."""
    unknown = set(settings.DEVICE_CITIES.values()) - set(predictor.city_names)
    if unknown:
        raise RuntimeError(f"DEVICE_CITIES has cities the model does not know: {sorted(unknown)}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Everything before `yield` runs when the backend starts, everything after it when it stops."""
    settings = get_settings()

    create_tables()
    app.state.predictor = RainPredictor(settings.CHECKPOINT_PATH)
    check_device_cities(settings, app.state.predictor)
    scheduler = start_scheduler(app.state.predictor, settings) if settings.ENABLE_SCHEDULER else None

    yield

    if scheduler is not None:
        scheduler.shutdown(wait=False)


app = FastAPI(title="Rain forecast API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().FRONTEND_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

api = APIRouter(prefix="/api/v1")
api.include_router(health.router)       # /api/v1/health
api.include_router(cities.router)       # /api/v1/cities
api.include_router(forecast.router)     # /api/v1/forecasts
api.include_router(sensors.router)      # /api/v1/sensors
app.include_router(api)
