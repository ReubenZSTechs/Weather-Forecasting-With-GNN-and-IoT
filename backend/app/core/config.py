"""Settings of the backend. Secrets come from the .env file in the project folder (see .env.example)."""
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

from ml.src.models.checkpoint import checkpoint_path

PROJECT_DIR = Path(__file__).resolve().parents[3]

# Sensor column -> (variable of the GNN, how to combine the readings of one hour).
# Before you enable a new sensor, compare it with Open-Meteo for a few days: a constant difference
# (for example pressure at another altitude) looks like extreme weather to the model.
SENSOR_VARIABLES = {
    "temperature": ("temperature_2m", "mean"),
    "humidity": ("relative_humidity_2m", "mean"),
    # "pressure": ("surface_pressure", "mean"),
    # "rainfall": ("precipitation", "sum"),
}


class Settings(BaseSettings):
    """Every field can be set in .env. Fields without a default are required."""

    model_config = SettingsConfigDict(env_file=PROJECT_DIR / ".env", extra="ignore")

    # Database
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "weather"
    POSTGRES_PASSWORD: str = Field(min_length=1)
    POSTGRES_DB: str = "weather"

    # API
    API_KEY: str = Field(min_length=16)                            # needed to save readings and refresh forecasts
    FRONTEND_ORIGINS: list[str] = ["http://localhost:5173"]        # websites that may call this API

    # Sensors: device id -> city of the graph. Readings of unknown devices are refused.
    DEVICE_CITIES: dict[str, str] = {"esp32-jakarta-01": "Jakarta"}
    MIN_READINGS_PER_HOUR: int = 20                                # fewer readings than this: use Open-Meteo instead

    # Forecasts
    CHECKPOINT_PATH: Path = checkpoint_path()                     # follows SEED in ml/src/config.py
    REFRESH_MINUTE: int = 5                                        # refresh at this minute of every hour
    STALE_AFTER_HOURS: int = 2                                     # older forecasts are marked as stale
    ENABLE_SCHEDULER: bool = True

    @property
    def database_url(self) -> URL:
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.POSTGRES_USER,
            password=self.POSTGRES_PASSWORD,
            host=self.POSTGRES_HOST,
            port=self.POSTGRES_PORT,
            database=self.POSTGRES_DB,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
