"""
Download the hourly weather history of every city to data/cities/<source>/<city>.parquet (UTC).

    python -m ml.src.util.download                      # ERA5 from Open-Meteo (~25 km grid)
    python -m ml.src.util.download --start 1990         # fewer years
    python -m ml.src.util.download --source nasa        # NASA POWER (~50 km grid)

The years and variables are set in config.py. Every finished year is cached, so you can stop with
Ctrl+C and continue later with the same command. A new variable in config.py is added to the cached
years without downloading the other variables again.

Open-Meteo is free for about 10,000 calls per day, and one year of one city costs about 40 calls.
When the limit is reached, the script waits and continues by itself.

Data credit: Open-Meteo.com (CC BY 4.0), containing modified Copernicus Climate Change Service
information (ERA5) / NASA POWER project.
"""
import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ml.src.config import CONFIG


QUOTA_WAIT_MINUTES = 60


class DownloadError(Exception):
    """The weather service could not give us the data."""


class QuotaError(DownloadError):
    """The free hourly or daily limit is used up. Waiting helps."""


# ---------------------------------------------------------
# Asking a weather service for data
# ---------------------------------------------------------
def get_json(url: str, params: dict, max_tries: int = 5, first_wait: int = 15, timeout: int = 180) -> dict | list:
    """Send a GET request. Temporary problems are retried, and the waiting time doubles after each try."""
    problem = ""

    for attempt in range(max_tries):
        if attempt > 0:
            wait = first_wait * 2 ** (attempt - 1)
            print(f"{problem}; retrying in {wait}s", flush=True)
            time.sleep(wait)

        try:
            response = requests.get(url, params=params, timeout=timeout)
        except requests.RequestException as error:
            problem = type(error).__name__
            continue

        if response.ok:
            return response.json()

        problem = f"HTTP {response.status_code}: {response.text[:200]}"
        quota_used_up = response.status_code == 429 and ("aily" in response.text or "ourly" in response.text)

        if quota_used_up:
            raise QuotaError(f"Rate limit reached ({problem}). Try again later.")
        if response.status_code < 500 and response.status_code != 429:
            raise DownloadError(f"Request rejected. {problem}")

    raise DownloadError(f"Gave up after {max_tries} tries. Last problem: {problem}")


def fetch_open_meteo(latitude: float, longitude: float, start: date, end: date,
                     variables: list[str]) -> pd.DataFrame:
    """ERA5 history of one location from Open-Meteo."""
    answer = get_json(CONFIG["OPEN_METEO_ARCHIVE_URL"], params={
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(variables),
        "models": "era5",              # one model for all years, so the data stays consistent
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    })

    weather = pd.DataFrame(answer["hourly"])
    weather["time"] = pd.to_datetime(weather["time"])
    return weather.set_index("time")


def fetch_nasa(latitude: float, longitude: float, start: date, end: date, variables: list[str]) -> pd.DataFrame:
    """History of one location from NASA POWER."""
    nasa_names = [nasa_name for nasa_name, name in CONFIG["NASA_VARIABLES"].items() if name in variables]
    answer = get_json(CONFIG["NASA_URL"], params={
        "parameters": ",".join(nasa_names),
        "community": "RE",
        "latitude": latitude,
        "longitude": longitude,
        "start": start.strftime("%Y%m%d"),
        "end": end.strftime("%Y%m%d"),
        "format": "JSON",
        "time-standard": "UTC",
    })

    weather = pd.DataFrame(answer["properties"]["parameter"]).rename(columns=CONFIG["NASA_VARIABLES"])
    weather.index = pd.to_datetime(weather.index, format="%Y%m%d%H")
    weather.index.name = "time"

    # NASA labels an hour by its START, while Open-Meteo rain is the sum of the PRECEDING hour.
    # Shifting by 1 hour makes sure "the value at t" never contains anything measured after t.
    weather.index += pd.Timedelta(hours=1)

    return weather.replace(-999, np.nan)   # -999 is how NASA writes a missing value


SOURCES = {
    "open-meteo": {
        "fetch": fetch_open_meteo,
        "variables": CONFIG["OPEN_METEO_VARIABLES"],
        "first_year": CONFIG["FIRST_YEAR"],
        "last_day": date.fromisoformat(CONFIG["LAST_DAY"]),
        "pause_seconds": 30,                                     # stays below the limit of 5,000 calls per hour
    },
    "nasa": {
        "fetch": fetch_nasa,
        "variables": list(CONFIG["NASA_VARIABLES"].values()),
        "first_year": 2010,                                      # NASA has no hourly data before 2001
        "last_day": date.today() - timedelta(days=120),          # NASA publishes months late
        "pause_seconds": 1,
    },
}


# ---------------------------------------------------------
# Saving one file per city
# ---------------------------------------------------------
def save_safely(weather: pd.DataFrame, path: Path):
    """Write to a temporary file first, so stopping halfway never damages a finished file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".part")
    weather.to_parquet(temporary_path)
    temporary_path.replace(path)


def download_year(city: str, year: int, end: date, source: str) -> pd.DataFrame:
    """One year of one city. Only downloads the variables that are not in the cache yet."""
    settings = SOURCES[source]
    latitude, longitude = CONFIG["CITIES"][city]
    first_day, last_day = date(year, 1, 1), min(end, date(year, 12, 31))

    # 1. What do we already have?
    cache_path = CONFIG["CACHE_DIR"] / source / f"{latitude}_{longitude}_{first_day}_{last_day}.parquet"
    weather = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame()
    missing = [variable for variable in settings["variables"] if variable not in weather]

    # 2. Download the rest and add it to the cached file
    if missing:
        print(f"{city} {year}: downloading {len(missing)} variables", flush=True)
        new_weather = settings["fetch"](latitude, longitude, first_day, last_day, missing)
        weather = new_weather if weather.empty else weather.join(new_weather)
        save_safely(weather, cache_path)
        time.sleep(settings["pause_seconds"])      # be polite to the free service

    return weather[settings["variables"]]


def download_city(city: str, first_year: int, end: date, source: str) -> Path:
    """Join all years of one city and save them as one parquet file."""
    years = [download_year(city, year, end, source) for year in range(first_year, end.year + 1)]

    weather = pd.concat(years).sort_index()
    weather = weather[~weather.index.duplicated()]
    weather = weather.asfreq("h").astype("float32")

    path = CONFIG["CITY_DIR"] / source / f"{city}.parquet"
    save_safely(weather, path)

    print(f"{city}: {len(weather):,} hours saved, {weather.isna().mean().mean():.2%} missing")
    return path


def download_city_patiently(city: str, first_year: int, end: date, source: str):
    """Wait when the free limit is used up, then continue with the year that failed."""
    while True:
        try:
            download_city(city, first_year, end, source)
            return
        except QuotaError as error:
            print(f"{error}\nWaiting {QUOTA_WAIT_MINUTES} minutes. You can also stop now and continue another day.",
                  flush=True)
            time.sleep(QUOTA_WAIT_MINUTES * 60)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=list(SOURCES), default=CONFIG["DATA_SOURCE"])
    parser.add_argument("--start", type=int, help="first year (default: FIRST_YEAR in config.py)")
    parser.add_argument("--end", type=date.fromisoformat, help="last day, e.g. 2026-12-23 (default: LAST_DAY)")
    return parser.parse_args()


def main():
    args = parse_arguments()
    settings = SOURCES[args.source]
    first_year, end = args.start or settings["first_year"], args.end or settings["last_day"]
    print(f"{args.source}: {len(CONFIG['CITIES'])} cities, {first_year} to {end}, "
          f"{len(settings['variables'])} variables")

    for city in CONFIG["CITIES"]:
        try:
            download_city_patiently(city, first_year, end, source=args.source)
        except DownloadError as error:
            raise SystemExit(f"{error}\nFinished years are cached. Run the same command again later.")


if __name__ == "__main__":
    main()
