"""
Makes, saves and reads the forecasts.

  1. Ask Open-Meteo for the last 48 hours of every city
  2. Replace the values of a city by our own sensor, for the hours with enough readings
  3. Run the GNN
  4. Save one forecast per city
"""
from datetime import datetime, timedelta
from threading import Lock

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import SENSOR_VARIABLES, Settings
from backend.app.core.times import to_utc
from backend.app.db.models import Forecast, utc_now
from backend.app.services.sensor_service import hourly_sensor_values
from ml.src.config import CONFIG
from ml.src.inference.predictor import RainPredictor
from ml.src.util.live import fetch_live_weather

# The hourly job and a manual refresh must not save the same forecast at the same time
refresh_lock = Lock()


# ---------------------------------------------------------
# Making a forecast
# ---------------------------------------------------------
def use_sensor_readings(session: Session, settings: Settings, city_names: list[str], times: pd.DatetimeIndex,
                        weather: dict[str, np.ndarray]) -> dict[str, int]:
    """Put the sensor values into `weather`. Returns how many hours were used for each city with a sensor."""
    sensor_hours = {}

    for city in sorted(set(settings.DEVICE_CITIES.values())):
        column = city_names.index(city)
        hourly = hourly_sensor_values(session, city, times, min_readings=settings.MIN_READINGS_PER_HOUR)

        for sensor_column, (variable, _) in SENSOR_VARIABLES.items():
            measured = hourly[sensor_column].to_numpy(dtype="float32")
            available = ~np.isnan(measured)
            weather[variable][available, column] = measured[available]

        in_history = hourly.iloc[-CONFIG["LOOKBACK"]:]
        sensor_hours[city] = int(in_history.notna().any(axis=1).sum())

    return sensor_hours


def save_forecasts(session: Session, issued_at: datetime, model_name: str, forecast: dict[str, list[dict]],
                   sensor_hours: dict[str, int]):
    """Save one row per city. A second forecast in the same hour replaces the first one."""
    earlier = select(Forecast).where(Forecast.issued_at == issued_at)
    rows_by_city = {row.city: row for row in session.scalars(earlier)}

    for city, hours in forecast.items():
        row = rows_by_city.get(city)
        if row is None:
            row = Forecast(city=city, issued_at=issued_at)
            session.add(row)

        row.created_at = utc_now()
        row.model_name = model_name
        row.sensor_hours = sensor_hours.get(city, 0)
        row.hours = hours

    session.commit()


def run_forecast(session: Session, predictor: RainPredictor, settings: Settings) -> datetime:
    """All four steps together. Returns the time the forecast was made for (UTC)."""
    with refresh_lock:
        times, weather = fetch_live_weather(predictor.city_names)
        sensor_hours = use_sensor_readings(session, settings, predictor.city_names, times, weather)
        forecast = predictor.forecast(times, weather)

        issued_at = times[-1].tz_localize("UTC").to_pydatetime()
        save_forecasts(session, issued_at, predictor.model_name, forecast, sensor_hours)
        return issued_at


# ---------------------------------------------------------
# Reading forecasts
# ---------------------------------------------------------
def get_last_forecast_time(session: Session) -> datetime | None:
    return session.scalar(select(func.max(Forecast.issued_at)))


def get_latest_forecasts(session: Session) -> list[Forecast]:
    """The newest forecast of every city."""
    newest = select(func.max(Forecast.issued_at)).scalar_subquery()
    return list(session.scalars(select(Forecast).where(Forecast.issued_at == newest).order_by(Forecast.id)))


def get_latest_forecast(session: Session, city: str) -> Forecast | None:
    """The newest forecast of one city."""
    query = select(Forecast).where(Forecast.city == city).order_by(Forecast.issued_at.desc()).limit(1)
    return session.scalar(query)


def describe_forecast(row: Forecast, stale_after_hours: int) -> dict:
    """The fields that every forecast answer has."""
    issued_at = to_utc(row.issued_at)
    return {
        "city": row.city,
        "issued_at": issued_at,
        "model_name": row.model_name,
        "sensor_hours": row.sensor_hours,
        "is_stale": utc_now() - issued_at > timedelta(hours=stale_after_hours),
    }


def summarise_periods(hours: list[dict]) -> list[dict]:
    """Highest rain chance within the next 12, 24 and 48 hours."""
    periods = []
    for within_hours in CONFIG["FRONTEND_HORIZONS"]:
        period = hours[:within_hours]
        peak = max(period, key=lambda hour: hour["rain_chance"])
        periods.append({
            "within_hours": within_hours,
            "peak_rain_chance": peak["rain_chance"],
            "peak_at": peak["valid_at"],
            "rain_warning": any(hour["rain_warning"] for hour in period),
        })
    return periods
