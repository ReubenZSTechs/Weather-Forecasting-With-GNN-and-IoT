"""The downloader, without using the internet."""
from datetime import date

import pandas as pd
import pytest

from ml.src.config import CONFIG
from ml.src.util import download


@pytest.fixture
def requests_made(tmp_path, monkeypatch):
    """Temporary folders and a pretend weather service. Returns the list of (first day, variables) it was asked for."""
    asked = []

    def fake_fetch(latitude, longitude, start, end, variables):
        asked.append((start, variables))
        hours = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h", name="time")
        return pd.DataFrame({variable: float(len(asked)) for variable in variables}, index=hours)

    monkeypatch.setitem(CONFIG, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setitem(CONFIG, "CITY_DIR", tmp_path / "cities")
    monkeypatch.setitem(download.SOURCES, "open-meteo", {
        "fetch": fake_fetch, "variables": ["rain", "wind"], "first_year": 1976, "last_day": date(1977, 3, 1),
        "pause_seconds": 0,
    })
    return asked


def test_every_year_is_downloaded_once(requests_made, tmp_path):
    for _ in range(2):
        download.download_city("Jakarta", 1976, date(1977, 3, 1), "open-meteo")
    assert [start.year for start, _ in requests_made] == [1976, 1977]

    weather = pd.read_parquet(tmp_path / "cities" / "open-meteo" / "Jakarta.parquet")
    assert len(weather) == (366 + 31 + 28 + 1) * 24
    assert not weather.isna().any(axis=None)


def test_a_new_variable_is_added_to_the_cached_years(requests_made):
    download.download_year("Jakarta", 1976, date(1977, 3, 1), "open-meteo")
    download.SOURCES["open-meteo"]["variables"] = ["rain", "water_vapour", "wind"]
    weather = download.download_year("Jakarta", 1976, date(1977, 3, 1), "open-meteo")

    assert requests_made[1][1] == ["water_vapour"]
    assert list(weather) == ["rain", "water_vapour", "wind"]
    assert weather.iloc[0].tolist() == [1, 2, 1]             # the old values are still the old ones


def test_waits_when_the_limit_is_reached(requests_made, monkeypatch):
    real_fetch, waits = download.SOURCES["open-meteo"]["fetch"], []

    def limited_fetch(*arguments):
        if not waits:
            raise download.QuotaError("Daily limit")
        return real_fetch(*arguments)

    monkeypatch.setitem(download.SOURCES["open-meteo"], "fetch", limited_fetch)
    monkeypatch.setattr(download.time, "sleep", lambda seconds: seconds and waits.append(seconds))
    download.download_city_patiently("Jakarta", 1976, date(1976, 2, 1), "open-meteo")
    assert waits == [3600]
    assert len(requests_made) == 1
