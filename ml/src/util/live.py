"""
The weather of the last two days for every city, from Open-Meteo's free live API (no key needed).

The result has the same variables, units and shape as the training data in graph.py.
"""
import numpy as np
import pandas as pd

from ml.src.config import CONFIG
from ml.src.util.download import DownloadError, get_json

EXTRA_HOURS = 3     # a few hours before the history window, used to fill small gaps at its start


def fetch_live_weather(city_names: list[str]) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    """Returns (hours in UTC up to the current hour, variable name -> array [T, N])."""
    variables = CONFIG["OPEN_METEO_VARIABLES"]
    coordinates = [CONFIG["CITIES"][city] for city in city_names]

    # 1. One request for all cities. Short waits, because a dashboard user may be waiting for this.
    answer = get_json(CONFIG["OPEN_METEO_LIVE_URL"], max_tries=3, first_wait=2, timeout=30, params={
        "latitude": ",".join(str(latitude) for latitude, _ in coordinates),
        "longitude": ",".join(str(longitude) for _, longitude in coordinates),
        "hourly": ",".join(variables),
        "past_hours": CONFIG["LOOKBACK"] + EXTRA_HOURS,
        "forecast_hours": 1,             # only the current hour, never the future
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    })

    if not isinstance(answer, list) or len(answer) != len(city_names):
        raise DownloadError(f"Expected live weather for {len(city_names)} cities, got another answer")

    # 2. The answers are in the same order as the cities we asked for
    times = pd.to_datetime(answer[0]["hourly"]["time"])
    weather = {}
    for variable in variables:
        columns = [np.array(city_answer["hourly"][variable], dtype="float32") for city_answer in answer]
        weather[variable] = np.stack(columns, axis=1)

    return times, weather
