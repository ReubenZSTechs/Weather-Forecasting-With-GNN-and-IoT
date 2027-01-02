"""Features, model, live data and predictor."""
import numpy as np
import pandas as pd
import pytest
import torch

from ml.src.config import CONFIG
from ml.src.inference.predictor import PredictionError, RainPredictor
from ml.src.models.gnn import GraphAttention
from ml.src.util import live
from ml.src.util.download import DownloadError
from ml.src.util.graph import add_wind_components, city_geometry, edge_features
from tests.conftest import CITY_NAMES, make_weather


# ---------- Features ----------
def test_wind_from_the_west_blows_to_the_east():
    weather = {"wind_speed_10m": np.array([[4.0]]), "wind_direction_10m": np.array([[270.0]])}
    wind = add_wind_components(weather)
    assert wind["wind_u_10m"] == pytest.approx(4.0)
    assert wind["wind_v_10m"] == pytest.approx(0.0, abs=1e-6)


def test_distance_and_direction_between_cities():
    distance_km, direction = city_geometry(["Jakarta", "Bandung"])
    assert distance_km[0, 1] == pytest.approx(115, abs=5)
    east, north = direction[1, 0]                    # to Bandung, from Jakarta
    assert east > 0 and north < 0                    # Bandung is south-east of Jakarta


def test_edge_is_positive_when_the_wind_blows_towards_the_city():
    _, direction = city_geometry(["Jakarta", "Bandung"])
    wind = torch.tensor([[[5.0, -5.0], [5.0, -5.0]]])           # towards the south-east everywhere
    edges = edge_features(wind, torch.ones(2, 2), torch.tensor(direction, dtype=torch.float32))
    assert edges.shape == (1, 2, 2, 3)
    assert edges[0, 1, 0, 1] > 0 > edges[0, 0, 1, 1]


# ---------- Model ----------
def test_a_city_never_listens_to_itself():
    attention_layer = GraphAttention(dim=8, edge_dim=3, heads=2)
    messages, attention = attention_layer(torch.randn(2, 4, 8), torch.randn(2, 4, 4, 3))
    assert messages.shape == (2, 4, 8)
    assert torch.diagonal(attention, dim1=-2, dim2=-1).abs().max() == 0


def test_dim_must_be_divisible_by_heads():
    with pytest.raises(ValueError):
        GraphAttention(dim=10, edge_dim=3, heads=4)


# ---------- Live data ----------
def test_live_weather_has_the_training_shape(monkeypatch):
    hours = [f"2027-01-01T{hour:02d}:00" for hour in range(5)]

    def fake_answer(url, params, **options):
        n_cities = len(params["latitude"].split(","))
        return [{"hourly": {"time": hours, **{name: [city] * 5 for name in CONFIG["OPEN_METEO_VARIABLES"]}}}
                for city in range(n_cities)]

    monkeypatch.setattr(live, "get_json", fake_answer)
    times, weather = live.fetch_live_weather(CITY_NAMES)

    assert len(times) == 5
    assert list(weather) == CONFIG["OPEN_METEO_VARIABLES"]
    assert weather["precipitation"].shape == (5, 3)
    assert weather["precipitation"][0].tolist() == [0, 1, 2]     # the cities keep their order


def test_live_weather_refuses_a_strange_answer(monkeypatch):
    monkeypatch.setattr(live, "get_json", lambda *args, **options: {"error": True})
    with pytest.raises(DownloadError):
        live.fetch_live_weather(CITY_NAMES)


# ---------- Predictor ----------
@pytest.fixture
def predictor(checkpoint_path):
    return RainPredictor(checkpoint_path)


def test_forecast_covers_every_city_and_hour(predictor, weather):
    times, values = weather
    forecast = predictor.forecast(times, values)

    assert list(forecast) == CITY_NAMES
    for hours in forecast.values():
        assert [hour["hours_ahead"] for hour in hours] == list(range(1, 49))
        assert pd.Timestamp(hours[0]["valid_at"]).tz_localize(None) == times[-1] + pd.Timedelta(hours=1)
        for hour in hours:
            assert sum(hour["probabilities"].values()) == pytest.approx(1, abs=1e-3)
            assert hour["rain_chance"] == pytest.approx(1 - hour["probabilities"]["no_rain"], abs=1e-3)


def test_warning_uses_the_cutoff_of_that_hour(predictor, weather):
    hours = predictor.forecast(*weather)["Jakarta"]
    assert all(hour["rain_warning"] for hour in hours[:3])            # cut-off 0.0
    assert not any(hour["rain_warning"] for hour in hours[3:])        # cut-off 1.1


def test_short_gap_is_filled_and_long_gap_is_refused(predictor):
    times, weather = make_weather()
    weather["temperature_2m"][10:13, 0] = np.nan
    predictor.predict(times, weather)

    weather["temperature_2m"][10:14, 0] = np.nan
    with pytest.raises(PredictionError, match="temperature_2m.*Jakarta"):
        predictor.predict(times, weather)


def test_missing_rain_is_never_invented(predictor):
    times, weather = make_weather()
    weather["precipitation"][-1, 1] = np.nan
    with pytest.raises(PredictionError, match="precipitation.*Bogor"):
        predictor.predict(times, weather)


def test_newer_live_variables_are_ignored(predictor, weather):
    times, values = weather
    normal = predictor.predict(times, values)
    extra = {"boundary_layer_height": np.full_like(values["precipitation"], np.nan), **values}
    assert np.array_equal(predictor.predict(times, extra), normal)


def test_missing_variable_is_refused(predictor, weather):
    times, values = weather
    del values["cloud_cover"]
    with pytest.raises(PredictionError, match="cloud_cover"):
        predictor.predict(times, values)


def test_too_little_history_is_refused(predictor):
    with pytest.raises(PredictionError):
        predictor.predict(*make_weather(n_hours=47))


def test_rain_in_one_city_changes_the_forecast_of_another(predictor):
    times, weather = make_weather()
    before = predictor.predict(times, weather)
    weather["precipitation"][-3:, 1] = 20                             # heavy rain in Bogor
    after = predictor.predict(times, weather)
    assert np.abs(after[0] - before[0]).max() > 1e-6                  # Jakarta notices
