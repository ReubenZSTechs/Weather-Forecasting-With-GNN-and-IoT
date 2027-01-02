"""
Shared test setup. The tests need no internet, no Docker and no trained model:
  - a small GNN with random weights
  - invented weather
  - a temporary SQLite database in memory
"""
import os

# Must be set before the backend is imported
os.environ.update({
    "POSTGRES_PASSWORD": "not-used-in-tests",
    "API_KEY": "test-key-with-enough-characters",
    "DEVICE_CITIES": '{"esp32-jakarta-01": "Jakarta"}',
    "MIN_READINGS_PER_HOUR": "3",
    "ENABLE_SCHEDULER": "false",
})

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from backend.app.core.config import get_settings
from backend.app.db import database
from backend.app.main import app
from backend.app.services import forecast_service
from ml.src.config import CONFIG
from ml.src.models.checkpoint import save_checkpoint
from ml.src.models.gnn import RainGNN
from ml.src.util.graph import make_features

CITY_NAMES = ["Jakarta", "Bogor", "Bandung"]
API_KEY = {"X-API-Key": os.environ["API_KEY"]}


def make_weather(n_hours: int = 52, end: pd.Timestamp | None = None) -> tuple[pd.DatetimeIndex, dict]:
    """Invented weather in the same format as fetch_live_weather()."""
    end = end or pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    times = pd.date_range(end=end, periods=n_hours, freq="h")
    random = np.random.default_rng(0)

    typical = {"precipitation": 0.5, "temperature_2m": 28, "relative_humidity_2m": 80, "surface_pressure": 1008,
               "cloud_cover": 70, "shortwave_radiation": 200, "wind_speed_10m": 3, "wind_direction_10m": 180,
               "wind_speed_100m": 5, "wind_direction_100m": 190}
    weather = {
        name: (value * random.uniform(0.8, 1.2, size=(n_hours, len(CITY_NAMES)))).astype("float32")
        for name, value in typical.items()
    }
    return times, weather


@pytest.fixture
def weather():
    return make_weather()


@pytest.fixture(scope="session")
def checkpoint_path(tmp_path_factory):
    """A tiny untrained model, saved the same way as a real one."""
    torch.manual_seed(0)
    _, weather = make_weather()
    features, feature_names = make_features(weather)
    model_params = {"dim": 8, "heads": 2, "lead_dim": 4}
    model = RainGNN(n_features=len(feature_names), n_cities=len(CITY_NAMES), **model_params)

    path = tmp_path_factory.mktemp("model") / "tiny.pt"
    save_checkpoint(path, model, info={
        "model_params": model_params,
        "city_names": CITY_NAMES,
        "feature_names": feature_names,
        "mean": features.mean(axis=0),
        "std": features.std(axis=0) + 1e-6,
        "warning_cutoffs": {"any rain": {"1-3": 0.0, "4-12": 1.1, "13-24": 1.1, "25-48": 1.1}},
    })
    return path


@pytest.fixture
def client(checkpoint_path, monkeypatch):
    """The real API with a temporary database, the tiny model and invented live weather."""
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    monkeypatch.setattr(database, "get_engine", lambda: engine)
    monkeypatch.setattr(get_settings(), "CHECKPOINT_PATH", checkpoint_path)
    monkeypatch.setattr(forecast_service, "fetch_live_weather", lambda city_names: make_weather())

    with TestClient(app) as test_client:
        yield test_client
