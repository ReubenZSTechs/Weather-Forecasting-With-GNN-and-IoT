"""Loads all cities into arrays shaped [time, city, feature] and builds the edge features."""
import numpy as np
import pandas as pd
import torch

import ml.src.config as C


def load_cities():
    """Returns (names, times, dict of variable -> [T, N] array). Drops duplicate grid cells."""
    frames = {}
    for city in C.CITIES:
        path = C.CITY_DIR / f"{city}.parquet"

        if not path.exists():
            print(f"skipping {city}: not downloaded yet")
            continue

        df = pd.read_parquet(path)

        # Two cities inside one grid cell have identical rain: they are one node, not two.
        twin = next((n for n, f in frames.items() if f["precipitation"].equals(df["precipitation"])), None)

        if twin:
            print(f"dropping {city}: same grid cell as {twin} (use a finer data source)")
            continue

        frames[city] = df

    if C.TARGET_CITY not in frames or len(frames) < 2:
        raise SystemExit("Need the target city and at least one other. Run download_cities.py")
    
    times = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    times = pd.date_range(times[0], times[-1], freq="h")
    names = list(frames)

    variables = [v for v in frames[names[0]] if all(v in f for f in frames.values())]
    data = {}

    for v in variables:
        table = pd.DataFrame({n: frames[n][v].reindex(times) for n in names})

        if v != "precipitation":
            table = table.ffill(limit=3)

        data[v] = table.to_numpy("float32")

    return names, times, data


def calendar(times):
    """Local-solar hour matters per city, but one national clock (WIB) is enough here because every city also has its own learned embedding."""
    local = times + pd.Timedelta(hours=7)
    h, d = 2 * np.pi * local.hour / 24, 2 * np.pi * local.dayofyear / 365.25

    return np.stack([np.sin(h), np.cos(h), np.sin(d), np.cos(d)], 1).astype("float32")


def geometry(names):
    """distance_km[to, from] and unit vectors pointing from -> to (east, north)."""
    lat, lon = np.deg2rad(np.array([C.CITIES[n] for n in names])).T
    dlat, dlon = lat[:, None] - lat[None], lon[:, None] - lon[None]

    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin(dlon / 2) ** 2
    dist = 2 * 6371 * np.arcsin(np.sqrt(a))

    east, north = dlon * np.cos((lat[:, None] + lat[None]) / 2), dlat
    norm = np.maximum(np.hypot(east, north), 1e-9)

    return dist, east / norm, north / norm


class RainGraph:
    """Everything the model needs, held in memory as tensors."""

    def __init__(self):
        self.names, self.times, data = load_cities()
        self.target = self.names.index(C.TARGET_CITY)

        rain = data["precipitation"]
        winds = {}

        for level in [v.removeprefix("wind_speed_") for v in data if v.startswith("wind_speed_")]:
            speed = data.pop(f"wind_speed_{level}")

            rad = np.deg2rad(data.pop(f"wind_direction_{level}"))
            winds[level] = (-speed * np.sin(rad), -speed * np.cos(rad))

            data[f"wind_u_{level}"], data[f"wind_v_{level}"] = winds[level]

        data["precipitation"] = np.log1p(rain)
        x = np.stack(list(data.values()), -1)                          # [T, N, F]

        self.features = list(data)

        # Scale with training years only.
        is_train = self.times < C.TRAIN_END

        mean, std = np.nanmean(x[is_train], 0), np.nanstd(x[is_train], 0) + 1e-6
        x = (x - mean) / std

        self.bad = np.isnan(x).any((1, 2)) | np.isnan(rain).any(1)
        self.x = torch.tensor(np.nan_to_num(x))
        self.mean, self.std = mean, std
        self.cal = torch.tensor(calendar(self.times))
        self.rain = rain
        self.y = torch.tensor(np.digitize(rain, C.RAIN_EDGES_MM).astype("int64"))

        # Edge features [T, to, from, 2]: closeness, and "is the wind blowing from there to here".
        # Highest available wind level steers showers best.
        top = max(winds, key=lambda s: int(s.rstrip("m")))
        dist, east, north = geometry(self.names)
        self.dist = dist
        self.close = torch.tensor(np.exp(-dist / 300), dtype=torch.float32)
        self.wind = torch.tensor(np.stack(winds[top], -1), dtype=torch.float32)
        self.unit = torch.tensor(np.stack([east, north], -1), dtype=torch.float32)

    def edges(self, t):
        blow = torch.einsum("bjc,ijc->bij", self.wind[t], self.unit) / 5     # ~[-2, 2]
        close = self.close.expand_as(blow)
        return torch.stack([close, blow, blow * close], -1)


    def split(self, name):
        """Issue times for a split. History and targets never cross a split boundary."""
        lo, hi = {"train": (None, C.TRAIN_END), "val": (C.TRAIN_END, C.VAL_END), "test": (C.VAL_END, None)}[name]

        first = 0 if lo is None else self.times.searchsorted(pd.Timestamp(lo))
        last = len(self.times) if hi is None else self.times.searchsorted(pd.Timestamp(hi))

        t = np.arange(first + C.LOOKBACK, last - C.MAX_HORIZON)

        if len(t) == 0:
            raise SystemExit(f"No data in the '{name}' period. Check dates in config.py")
        
        broken = np.concatenate([[0], np.cumsum(self.bad)])
        return t[broken[t + C.MAX_HORIZON + 1] == broken[t - C.LOOKBACK + 1]]