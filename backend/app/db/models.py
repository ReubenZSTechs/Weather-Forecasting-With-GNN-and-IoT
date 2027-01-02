"""The database tables."""
from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, Index, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class SensorReading(Base):
    """One message of one IoT device. A sensor that the device does not have stays empty."""

    __tablename__ = "sensor_readings"
    __table_args__ = (
        # MQTT may deliver a message twice. This rule makes the second copy harmless.
        UniqueConstraint("device_id", "recorded_at", name="one_reading_per_device_and_time"),
        Index("readings_by_city_and_time", "city", "recorded_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    device_id: Mapped[str] = mapped_column(String(64))
    city: Mapped[str] = mapped_column(String(64))
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    temperature: Mapped[float | None]      # degrees Celsius
    humidity: Mapped[float | None]         # %
    pressure: Mapped[float | None]         # hPa
    rainfall: Mapped[float | None]         # mm since the previous reading


class Forecast(Base):
    """The 48-hour forecast of one city, made at one moment."""

    __tablename__ = "forecasts"
    __table_args__ = (
        UniqueConstraint("city", "issued_at", name="one_forecast_per_city_and_time"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    city: Mapped[str] = mapped_column(String(64))
    issued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    model_name: Mapped[str] = mapped_column(String(128))
    sensor_hours: Mapped[int]              # how many of the 48 input hours came from our own sensor
    hours: Mapped[list[dict]] = mapped_column(JSON)
