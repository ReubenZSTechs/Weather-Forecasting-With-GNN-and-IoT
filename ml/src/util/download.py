"""Download hourly weather for every city in config.CITIES to data/cities/<city>.parquet (UTC).

    python download_cities.py                     # ERA5 via Open-Meteo (~25 km grid)
    python download_cities.py --source nasa       # NASA POWER (~50 km grid, no daily quota hit)

Data credit (keep this in your README): Open-Meteo.com (CC BY 4.0), containing modified
Copernicus Climate Change Service information (ERA5) / NASA POWER project.
"""
import argparse
import sys
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

import ml.src.config as C
from ml.src.config import OPEN_METEO_URL, OPEN_METEO_VARS, NASA_URL, NASA_VARS



def get_json(url, params, tries=5):
    """GET with backoff. A used-up daily/hourly quota stops the run with a clear message."""
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=180)

        except requests.RequestException as exc:
            problem = type(exc).__name__

        else:
            if r.ok:
                return r.json()
            
            problem = f"HTTP {r.status_code}: {r.text[:200]}"

            if r.status_code == 429 and ("aily" in r.text or "ourly" in r.text):
                sys.exit(f"Rate limit reached ({problem}).\nFinished years are cached. Run the same command again later.")

            if r.status_code < 500 and r.status_code != 429:
                sys.exit(f"Request rejected. {problem}")

        wait = 15 * 2 ** attempt

        print(f"{problem}; retrying in {wait}s")

        time.sleep(wait)
    sys.exit("Gave up after repeated failures. Finished years are cached; try again later.")


def fetch_open_meteo(lat, lon, start, end):
    js = get_json(OPEN_METEO_URL, {
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        "hourly": ",".join(OPEN_METEO_VARS),
        "models": "era5", # one model for all years, so the data stays consistent
        "timezone": "GMT", "wind_speed_unit": "ms",
    })
    df = pd.DataFrame(js["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def fetch_nasa(lat, lon, start, end):
    js = get_json(NASA_URL, {
        "parameters": ",".join(NASA_VARS), "community": "RE",
        "latitude": lat, "longitude": lon,
        "start": start.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d"),
        "format": "JSON", "time-standard": "UTC",
    })
    df = pd.DataFrame(js["properties"]["parameter"]).rename(columns=NASA_VARS)
    df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
    df.index.name = "time"
    # NASA labels an hour by its START; Open-Meteo rain is the PRECEDING hour's sum.
    # Shift by 1 h so "value at t" never contains anything measured after t.
    df.index += pd.Timedelta(hours=1)
    return df.replace(-999, np.nan)





if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["open-meteo", "nasa"], default="open-meteo")
    p.add_argument("--start", type=int, default=2010, help="first year")
    a = p.parse_args()
    # Reanalysis is published late: ~5 days for ERA5, months for NASA POWER.
    fetch, delay, pause = ((fetch_open_meteo, 7, 20) if a.source == "open-meteo"
                            else (fetch_nasa, 120, 1))
    end = date.today() - timedelta(days=delay)
    cache_dir = C.DATA_DIR / "cache" / a.source
    cache_dir.mkdir(parents=True, exist_ok=True)
    C.CITY_DIR.mkdir(parents=True, exist_ok=True)

    for city, (lat, lon) in C.CITIES.items():
        parts = []

        for year in range(a.start, end.year + 1):
            s, e = date(year, 1, 1), min(end, date(year, 12, 31))
            cache = cache_dir / f"{lat}_{lon}_{s}_{e}.parquet"

            if not cache.exists():
                print(f"{city} {year}: downloading", flush=True)
                fetch(lat, lon, s, e).to_parquet(cache)
                time.sleep(pause)
                
            parts.append(pd.read_parquet(cache))
            
        df = pd.concat(parts).sort_index()
        df = df[~df.index.duplicated()].asfreq("h").astype("float32")
        df.to_parquet(C.CITY_DIR / f"{city}.parquet")
        print(f"{city}: {len(df):,} hours saved, {df.isna().mean().mean():.2%} missing")