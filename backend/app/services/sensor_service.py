"""Saves the sensor readings and turns them into hourly values for the GNN."""
from datetime import timedelta

import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.config import SENSOR_VARIABLES
from backend.app.core.times import to_utc
from backend.app.db.models import SensorReading, utc_now
from backend.app.schemas.sensor import SensorReadingCreate


def find_reading(session: Session, reading: SensorReadingCreate) -> SensorReading | None:
    return session.scalar(select(SensorReading).where(
        SensorReading.device_id == reading.device_id,
        SensorReading.recorded_at == reading.recorded_at,
    ))


def save_reading(session: Session, reading: SensorReadingCreate, city: str) -> tuple[SensorReading, bool]:
    """Returns (the saved reading, True if it is new). A repeated message is not saved again."""
    row = SensorReading(**reading.model_dump(), city=city)
    session.add(row)

    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        existing = find_reading(session, reading)
        if existing is None:      # another rule was broken, so this is not a repeated message
            raise
        return existing, False

    return row, True


def get_readings(session: Session, hours: int, limit: int, device_id: str | None = None) -> list[SensorReading]:
    """Readings of the last hours, newest first."""
    query = select(SensorReading).where(SensorReading.recorded_at >= utc_now() - timedelta(hours=hours))
    if device_id is not None:
        query = query.where(SensorReading.device_id == device_id)
    return list(session.scalars(query.order_by(SensorReading.recorded_at.desc()).limit(limit)))


def get_latest_reading(session: Session, device_id: str) -> SensorReading | None:
    return session.scalar(
        select(SensorReading)
        .where(SensorReading.device_id == device_id)
        .order_by(SensorReading.recorded_at.desc())
        .limit(1)
    )


def hourly_sensor_values(session: Session, city: str, times: pd.DatetimeIndex, min_readings: int) -> pd.DataFrame:
    """
    One row per hour in `times` (UTC, without timezone) and one column per entry of SENSOR_VARIABLES.
    The value at 14:00 uses the readings after 13:00 up to 14:00, the same as in the training data.
    Hours with fewer than `min_readings` readings stay empty (NaN).
    """
    columns = list(SENSOR_VARIABLES)
    start = (times[0] - pd.Timedelta(hours=1)).tz_localize("UTC").to_pydatetime()
    end = times[-1].tz_localize("UTC").to_pydatetime()

    # 1. Readings in the history window
    rows = session.scalars(select(SensorReading).where(
        SensorReading.city == city,
        SensorReading.recorded_at > start,
        SensorReading.recorded_at <= end,
    )).all()
    if not rows:
        return pd.DataFrame(index=times, columns=columns, dtype=float)

    readings = pd.DataFrame([
        {
            "device_id": row.device_id,
            "hour": pd.Timestamp(to_utc(row.recorded_at)).tz_localize(None).ceil("h"),
            **{column: getattr(row, column) for column in columns},
        }
        for row in rows
    ])

    # 2. Combine the readings of each device per hour, then average the devices of this city
    hourly = pd.DataFrame(index=times)
    for column, (_, method) in SENSOR_VARIABLES.items():
        values = readings[column].astype(float)
        grouped = values.groupby([readings["hour"], readings["device_id"]])
        enough = grouped.count() >= min_readings
        hourly[column] = grouped.agg(method).where(enough).groupby("hour").mean()

    return hourly
