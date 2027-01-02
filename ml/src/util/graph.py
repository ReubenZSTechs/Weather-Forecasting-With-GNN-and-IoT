"""
Turns the weather of all cities into the tensors the GNN reads.

  1. load_cities         : read one parquet file per city
  2. make_features       : rain on a log scale, wind speed + direction -> east/north wind
  3. RainGraph           : scale the features, make the rain classes and the edges between cities

Shapes used in this file: T = hours, N = cities, F = features, B = batch,
L = hours of history (48), H = hours to predict (48).
"""
import numpy as np
import pandas as pd
import torch

from ml.src.config import CONFIG

EARTH_RADIUS_KM = 6371
CLOSENESS_KM = 300        # closeness = exp(-distance / 300 km)
WIND_SCALE = 5            # m/s, brings the wind feature to roughly [-2, 2]


# ---------------------------------------------------------
# Step 1: load the city files
# ---------------------------------------------------------
def fill_short_gaps(table: pd.DataFrame) -> pd.DataFrame:
    """Repeat the last known value for at most MAX_GAP_HOURS hours."""
    return table.ffill(limit=CONFIG["MAX_GAP_HOURS"])


def find_twin_city(weather: pd.DataFrame, loaded: dict[str, pd.DataFrame]) -> str | None:
    """Name of a loaded city with exactly the same rain, which means it is in the same grid cell."""
    for city, other in loaded.items():
        if other["precipitation"].equals(weather["precipitation"]):
            return city
    return None


def read_city_files() -> dict[str, pd.DataFrame]:
    """Read every downloaded city. Two cities in one grid cell are one node, so the second is dropped."""
    city_dir = CONFIG["CITY_DIR"] / CONFIG["DATA_SOURCE"]
    loaded = {}

    for city in CONFIG["CITIES"]:
        path = city_dir / f"{city}.parquet"
        if not path.exists():
            print(f"skipping {city}: not downloaded yet")
            continue

        weather = pd.read_parquet(path)
        twin = find_twin_city(weather, loaded)
        if twin:
            print(f"dropping {city}: same grid cell as {twin} (use a finer data source)")
            continue

        loaded[city] = weather

    if CONFIG["TARGET_CITY"] not in loaded or len(loaded) < 2:
        raise SystemExit(f"Need {CONFIG['TARGET_CITY']} and at least one other city in {city_dir}. "
                         "Run: python -m ml.src.util.download")
    return loaded


def load_cities() -> tuple[list[str], pd.DatetimeIndex, dict[str, np.ndarray]]:
    """Returns (city names, hours, variable name -> array [T, N])."""
    loaded = read_city_files()
    city_names = list(loaded)

    # 1. Keep only the hours that every city has
    common_hours = set.intersection(*(set(weather.index) for weather in loaded.values()))
    times = pd.date_range(min(common_hours), max(common_hours), freq="h")

    # 2. Keep only the variables that every city has
    variables = [
        variable for variable in loaded[city_names[0]]
        if all(variable in weather for weather in loaded.values())
    ]

    # 3. One table [T, N] per variable. Missing rain is never invented, so it is not filled.
    weather_by_variable = {}
    for variable in variables:
        table = pd.DataFrame({city: loaded[city][variable].reindex(times) for city in city_names})
        if variable != "precipitation":
            table = fill_short_gaps(table)
        weather_by_variable[variable] = table.to_numpy("float32")

    return city_names, times, weather_by_variable


# ---------------------------------------------------------
# Step 2: features (shared by training and live forecasts)
# ---------------------------------------------------------
def wind_levels(names: list[str]) -> list[str]:
    """Heights with wind data, for example ['10m', '100m']."""
    return [name.removeprefix("wind_speed_") for name in names if name.startswith("wind_speed_")]


def add_wind_components(weather: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Replace wind speed and direction by the wind towards the east (u) and towards the north (v).
    A direction in degrees is hard to learn from: 359 and 1 are almost the same wind.
    """
    weather = dict(weather)

    for level in wind_levels(list(weather)):
        speed = weather.pop(f"wind_speed_{level}")
        angle = np.deg2rad(weather.pop(f"wind_direction_{level}"))

        # The direction says where the wind comes FROM, hence the minus signs
        weather[f"wind_u_{level}"] = -speed * np.sin(angle)
        weather[f"wind_v_{level}"] = -speed * np.cos(angle)

    return weather


def make_features(weather: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Returns (unscaled features [T, N, F], feature names)."""
    features = add_wind_components(weather)
    features["precipitation"] = np.log1p(features["precipitation"])   # a few very wet hours would dominate otherwise
    return np.stack(list(features.values()), axis=-1), list(features)


def weather_variables(feature_names: list[str]) -> list[str]:
    """The opposite of make_features: which weather variables are needed for these features?"""
    return [name.replace("wind_u_", "wind_speed_").replace("wind_v_", "wind_direction_") for name in feature_names]


def steering_wind(features: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """East and north wind [T, N, 2] at the highest level, which is the wind that moves rain showers."""
    levels = [name.removeprefix("wind_u_") for name in feature_names if name.startswith("wind_u_")]
    highest = max(levels, key=lambda level: int(level.rstrip("m")))
    columns = [feature_names.index(f"wind_u_{highest}"), feature_names.index(f"wind_v_{highest}")]
    return features[..., columns]


def calendar_features(times: pd.DatetimeIndex) -> np.ndarray:
    """
    Hour of the day and day of the year as points on a circle [T, 4].
    One clock (WIB) is enough for all cities, because every city also has its own learned embedding.
    """
    local_times = times + pd.Timedelta(hours=7)
    hour_angle = 2 * np.pi * local_times.hour / 24
    day_angle = 2 * np.pi * local_times.dayofyear / 365.25

    circle = [np.sin(hour_angle), np.cos(hour_angle), np.sin(day_angle), np.cos(day_angle)]
    return np.stack(circle, axis=1).astype("float32")


# ---------------------------------------------------------
# Edges between the cities
# ---------------------------------------------------------
def city_geometry(city_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Returns (distance in km [to, from], unit vectors pointing from -> to [to, from, 2] as (east, north))."""
    coordinates = np.deg2rad(np.array([CONFIG["CITIES"][city] for city in city_names]))
    latitude, longitude = coordinates.T

    latitude_difference = latitude[:, None] - latitude[None]
    longitude_difference = longitude[:, None] - longitude[None]

    # 1. Distance over the globe (haversine formula)
    a = (np.sin(latitude_difference / 2) ** 2
         + np.cos(latitude[:, None]) * np.cos(latitude[None]) * np.sin(longitude_difference / 2) ** 2)
    distance_km = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))

    # 2. Direction
    east = longitude_difference * np.cos((latitude[:, None] + latitude[None]) / 2)
    north = latitude_difference
    length = np.maximum(np.hypot(east, north), 1e-9)

    return distance_km, np.stack([east / length, north / length], axis=-1)


def edge_features(wind: torch.Tensor, closeness: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """
    Edge features [B, to, from, 3]: how close the cities are, how strongly the wind blows from one
    to the other, and both multiplied. `wind` is [B, N, 2].
    """
    blowing = torch.einsum("bjc,ijc->bij", wind, direction) / WIND_SCALE
    closeness = closeness.expand_as(blowing)
    return torch.stack([closeness, blowing, blowing * closeness], dim=-1)


# ---------------------------------------------------------
# Step 3: the dataset
# ---------------------------------------------------------
class RainGraph:
    """The full weather history as tensors, ready for training and testing."""

    def __init__(self):
        self.city_names, self.times, weather = load_cities()
        self.set_target(CONFIG["TARGET_CITY"])

        features, self.feature_names = make_features(weather)
        rain = weather["precipitation"]

        # 1. An hour is broken when any city misses a value. Forecasts that touch it are skipped.
        self.is_broken = np.isnan(features).any(axis=(1, 2)) | np.isnan(rain).any(axis=1)

        # 2. Scale with the training years only, so nothing leaks from validation or test
        is_train = self.times < CONFIG["TRAIN_END"]
        self.mean = np.nanmean(features[is_train], axis=0)
        self.std = np.nanstd(features[is_train], axis=0) + 1e-6
        self.inputs = torch.tensor(np.nan_to_num((features - self.mean) / self.std))

        # 3. Calendar and rain classes
        self.calendar = torch.tensor(calendar_features(self.times))
        self.labels = torch.tensor(np.digitize(rain, CONFIG["RAIN_EDGES_MM"]).astype("int64"))

        # 4. Edges
        self.distance_km, direction = city_geometry(self.city_names)
        self.closeness = torch.tensor(np.exp(-self.distance_km / CLOSENESS_KM), dtype=torch.float32)
        self.direction = torch.tensor(direction, dtype=torch.float32)
        self.wind = torch.tensor(steering_wind(features, self.feature_names), dtype=torch.float32)

    def set_target(self, city: str):
        """Choose the city that the result tables are about."""
        if city not in self.city_names:
            raise SystemExit(f"Unknown city '{city}'. Choose from: {', '.join(self.city_names)}")
        self.target_city = city
        self.target_index = self.city_names.index(city)

    def use_scaling(self, mean: np.ndarray, std: np.ndarray):
        """Scale the inputs with the numbers saved in a checkpoint instead of our own."""
        unscaled = self.inputs.numpy() * self.std + self.mean
        self.inputs = torch.tensor((unscaled - mean) / std, dtype=torch.float32)
        self.mean, self.std = mean, std

    def split(self, name: str) -> np.ndarray:
        """
        Forecast times (positions in self.times) of the 'train', 'val' or 'test' period.
        History and targets never cross the border of a period.
        """
        periods = {
            "train": (None, CONFIG["TRAIN_END"]),
            "val": (CONFIG["TRAIN_END"], CONFIG["VAL_END"]),
            "test": (CONFIG["VAL_END"], None),
        }
        start, end = periods[name]
        first = 0 if start is None else self.times.searchsorted(pd.Timestamp(start))
        last = len(self.times) if end is None else self.times.searchsorted(pd.Timestamp(end))

        forecast_times = np.arange(first + CONFIG["LOOKBACK"], last - CONFIG["MAX_HORIZON"])
        if len(forecast_times) == 0:
            raise SystemExit(f"No data in the '{name}' period. Check the dates in config.py")

        # Keep a forecast only if there is no broken hour between its first input and its last target
        broken_so_far = np.concatenate([[0], np.cumsum(self.is_broken)])
        before = broken_so_far[forecast_times - CONFIG["LOOKBACK"] + 1]
        after = broken_so_far[forecast_times + CONFIG["MAX_HORIZON"] + 1]
        return forecast_times[before == after]

    def make_batch(self, forecast_times: np.ndarray, device: str,
                   shuffled_city: int | None = None,
                   shuffled_variable: int | None = None) -> tuple[dict, torch.Tensor]:
        """
        Returns (model inputs, rain classes [B, N, H]). Except for the calendar, the inputs never
        contain anything after the forecast time. `shuffled_city` or `shuffled_variable` gets the
        values of a random other moment, which shows how much the model relies on it.
        """
        forecast_times = torch.as_tensor(forecast_times)
        past = forecast_times[:, None] + torch.arange(-CONFIG["LOOKBACK"] + 1, 1)
        future = forecast_times[:, None] + torch.arange(1, CONFIG["MAX_HORIZON"] + 1)

        weather = self.inputs[past]
        edges = edge_features(self.wind[forecast_times], self.closeness, self.direction)

        if shuffled_city is not None:
            order = torch.randperm(len(forecast_times))
            weather[:, :, shuffled_city] = weather[order][:, :, shuffled_city]
            edges[:, :, shuffled_city] = edges[order][:, :, shuffled_city]

        if shuffled_variable is not None:       # the edges keep the real wind
            order = torch.randperm(len(forecast_times))
            weather[..., shuffled_variable] = weather[order][..., shuffled_variable]

        inputs = {
            "weather": weather.to(device),
            "calendar_past": self.calendar[past].to(device),
            "calendar_future": self.calendar[future].to(device),
            "edges": edges.to(device),
        }
        return inputs, self.labels[future].transpose(1, 2)

    def true_classes(self, forecast_times: np.ndarray) -> np.ndarray:
        """The rain classes that really happened [forecasts, N, H]."""
        future = torch.as_tensor(forecast_times)[:, None] + torch.arange(1, CONFIG["MAX_HORIZON"] + 1)
        return self.labels[future].transpose(1, 2).numpy()
