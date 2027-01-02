"""What the forecast endpoints return."""
from pydantic import BaseModel, Field

from backend.app.core.times import UtcDatetime


class HourForecast(BaseModel):
    valid_at: UtcDatetime
    hours_ahead: int
    rain_chance: float = Field(description="chance of at least 0.5 mm in this hour, 0 to 1")
    rain_class: str = Field(description="most likely class: no_rain, low, medium or high")
    rain_warning: bool = Field(description="the rain chance is above the model's warning cut-off")
    probabilities: dict[str, float]


class ForecastInfo(BaseModel):
    city: str
    issued_at: UtcDatetime
    model_name: str
    sensor_hours: int = Field(description="input hours that came from our own sensor, 0 to 48")
    is_stale: bool = Field(description="true when the forecast is too old, for example after a network problem")


class CityForecast(ForecastInfo):
    hours: list[HourForecast]


class PeriodSummary(BaseModel):
    within_hours: int
    peak_rain_chance: float = Field(description="highest hourly rain chance in this period")
    peak_at: UtcDatetime
    rain_warning: bool = Field(description="at least one hour has a rain warning")


class CityForecastSummary(ForecastInfo):
    periods: list[PeriodSummary]


class RefreshResult(BaseModel):
    issued_at: UtcDatetime
    cities: int
