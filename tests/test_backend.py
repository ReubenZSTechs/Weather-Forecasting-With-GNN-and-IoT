"""The REST API."""
from datetime import UTC, datetime, timedelta

import pytest

from backend.app.services import forecast_service
from ml.src.util.download import DownloadError
from tests.conftest import API_KEY, CITY_NAMES, make_weather

READINGS = "/api/v1/sensors/readings"


def make_reading(**changes) -> dict:
    recorded_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    return {"device_id": "esp32-jakarta-01", "recorded_at": recorded_at, "temperature": 30.0, "humidity": 70.0, **changes}


# ---------- Sensors ----------
def test_reading_is_saved_and_returned(client):
    answer = client.post(READINGS, json=make_reading(), headers=API_KEY)
    assert answer.status_code == 201
    assert answer.json()["city"] == "Jakarta"

    latest = client.get("/api/v1/sensors/latest").json()
    assert latest["temperature"] == 30.0
    assert latest["pressure"] is None


def test_repeated_message_is_saved_once(client):
    reading = make_reading()
    assert client.post(READINGS, json=reading, headers=API_KEY).status_code == 201
    assert client.post(READINGS, json=reading, headers=API_KEY).status_code == 200
    assert len(client.get(READINGS).json()) == 1


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
@pytest.mark.parametrize("path", [READINGS, "/api/v1/forecasts/refresh"])
def test_changes_need_the_api_key(client, path, headers):
    assert client.post(path, json=make_reading(), headers=headers).status_code == 401


@pytest.mark.parametrize("changes", [
    {"temperature": 85.0},                                            # the DHT22 is broken
    {"humidity": 101},
    {"temperature": None, "humidity": None},                          # nothing measured
    {"recorded_at": "2099-01-01T00:00:00Z"},                          # wrong clock
    {"recorded_at": "yesterday"},
])
def test_bad_reading_is_refused(client, changes):
    assert client.post(READINGS, json=make_reading(**changes), headers=API_KEY).status_code == 422


def test_unknown_device_is_refused(client):
    assert client.post(READINGS, json=make_reading(device_id="stranger"), headers=API_KEY).status_code == 404


# ---------- Forecasts ----------
def test_forecast_before_and_after_refresh(client):
    assert client.get("/api/v1/forecasts/Jakarta").status_code == 503

    refresh = client.post("/api/v1/forecasts/refresh", headers=API_KEY)
    assert refresh.json()["cities"] == 3

    forecast = client.get("/api/v1/forecasts/jakarta", params={"hours": 12}).json()
    assert forecast["city"] == "Jakarta"
    assert len(forecast["hours"]) == 12
    assert forecast["sensor_hours"] == 0
    assert forecast["is_stale"] is False


def test_summary_of_all_cities(client):
    client.post("/api/v1/forecasts/refresh", headers=API_KEY)
    client.post("/api/v1/forecasts/refresh", headers=API_KEY)         # replaces the first, no duplicates

    summaries = client.get("/api/v1/forecasts").json()
    assert [summary["city"] for summary in summaries] == CITY_NAMES
    assert [period["within_hours"] for period in summaries[0]["periods"]] == [12, 24, 48]

    hours = client.get("/api/v1/forecasts/Jakarta").json()["hours"]
    assert summaries[0]["periods"][0]["peak_rain_chance"] == max(hour["rain_chance"] for hour in hours[:12])


def test_unknown_city_and_wrong_hours(client):
    assert client.get("/api/v1/forecasts/Atlantis").status_code == 404
    assert client.get("/api/v1/forecasts/Jakarta", params={"hours": 49}).status_code == 422


def test_refresh_reports_a_weather_service_problem(client, monkeypatch):
    def broken(city_names):
        raise DownloadError("no internet")

    monkeypatch.setattr(forecast_service, "fetch_live_weather", broken)
    answer = client.post("/api/v1/forecasts/refresh", headers=API_KEY)
    assert answer.status_code == 503
    assert answer.json()["detail"] == "no internet"


# ---------- Sensor readings in the forecast ----------
def test_sensor_values_replace_open_meteo_only_with_enough_readings(client, monkeypatch):
    times, weather = make_weather()
    original = weather["temperature_2m"].copy()
    last_hour = times[-1].tz_localize("UTC").to_pydatetime()

    # The last hour gets 3 readings (enough), the hour before gets 2 (too few)
    for minutes_ago, temperature in [(0, 31.0), (20, 32.0), (40, 33.0), (60, 50.0), (80, 50.0)]:
        recorded_at = (last_hour - timedelta(minutes=minutes_ago)).isoformat()
        reading = make_reading(recorded_at=recorded_at, temperature=temperature)
        assert client.post(READINGS, json=reading, headers=API_KEY).status_code == 201

    monkeypatch.setattr(forecast_service, "fetch_live_weather", lambda city_names: (times, weather))
    client.post("/api/v1/forecasts/refresh", headers=API_KEY)

    assert weather["temperature_2m"][-1, 0] == pytest.approx(32.0)            # the average of 31, 32 and 33
    assert weather["temperature_2m"][-2, 0] == original[-2, 0]                # Open-Meteo is kept
    assert (weather["temperature_2m"][:, 1:] == original[:, 1:]).all()        # other cities are untouched
    assert client.get("/api/v1/forecasts/Jakarta").json()["sensor_hours"] == 1
    assert client.get("/api/v1/forecasts/Bogor").json()["sensor_hours"] == 0


# ---------- Other endpoints ----------
def test_cities_and_health(client):
    cities = client.get("/api/v1/cities").json()
    assert cities[0] == {"name": "Jakarta", "latitude": -6.2, "longitude": 106.85, "has_sensor": True}

    health = client.get("/api/v1/health").json()
    assert health["status"] == "ok"
    assert health["last_forecast_at"] is None
