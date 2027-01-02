"""What the sensor endpoints receive and return."""
from datetime import timedelta

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.app.core.times import UtcDatetime
from backend.app.db.models import utc_now

MAX_CLOCK_ERROR = timedelta(minutes=5)


class Measurements(BaseModel):
    """Values outside these limits mean that the sensor is broken, so they are refused."""

    temperature: float | None = Field(default=None, ge=-10, le=60, description="degrees Celsius")
    humidity: float | None = Field(default=None, ge=0, le=100, description="%")
    pressure: float | None = Field(default=None, ge=800, le=1100, description="hPa")
    rainfall: float | None = Field(default=None, ge=0, le=100, description="mm since the previous reading")


class SensorReadingCreate(Measurements):
    device_id: str = Field(min_length=1, max_length=64)
    recorded_at: UtcDatetime

    @field_validator("recorded_at")
    @classmethod
    def not_in_the_future(cls, recorded_at):
        if recorded_at > utc_now() + MAX_CLOCK_ERROR:
            raise ValueError("recorded_at is in the future; check the clock of the device")
        return recorded_at

    @model_validator(mode="after")
    def has_a_measurement(self):
        if all(getattr(self, name) is None for name in Measurements.model_fields):
            raise ValueError("the reading has no measurement")
        return self


class SensorReadingResponse(Measurements):
    model_config = ConfigDict(from_attributes=True)

    device_id: str
    city: str
    recorded_at: UtcDatetime
    received_at: UtcDatetime
