"""What the city and health endpoints return."""
from pydantic import BaseModel

from backend.app.core.times import UtcDatetime


class City(BaseModel):
    name: str
    latitude: float
    longitude: float
    has_sensor: bool


class Health(BaseModel):
    status: str
    database: str
    model_name: str
    last_forecast_at: UtcDatetime | None
