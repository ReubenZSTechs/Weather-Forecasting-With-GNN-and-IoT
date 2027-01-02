"""
Use a trained rain GNN to forecast the next 48 hours.

    python -m ml.src.inference.predictor                # live forecast for Jakarta
    python -m ml.src.inference.predictor --city Bogor

The predictor only needs the checkpoint, not the training data:
  1. prepare_inputs  : fill small gaps, build the features, scale them as in training
  2. predict         : run the model
  3. format_forecast : turn the probabilities into plain Python values for the API
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ml.src.config import CONFIG
from ml.src.models.checkpoint import checkpoint_path, load_checkpoint
from ml.src.util.graph import (
    CLOSENESS_KM,
    calendar_features,
    city_geometry,
    edge_features,
    fill_short_gaps,
    make_features,
    steering_wind,
    weather_variables,
)
from ml.src.util.live import fetch_live_weather


class PredictionError(Exception):
    """The weather data cannot be used for a forecast."""


class RainPredictor:
    """Loads the model once, then makes as many forecasts as needed."""

    def __init__(self, checkpoint_path: str | Path, device: str = "cpu"):
        self.device = device
        self.model_name = Path(checkpoint_path).stem
        self.model, checkpoint = load_checkpoint(Path(checkpoint_path), device=device)

        self.city_names = checkpoint["city_names"]
        self.feature_names = checkpoint["feature_names"]
        self.variables = weather_variables(self.feature_names)
        self.mean, self.std = checkpoint["mean"], checkpoint["std"]
        self.rain_cutoffs = self.cutoff_per_hour(checkpoint["warning_cutoffs"]["any rain"])

        distance_km, direction = city_geometry(self.city_names)
        self.closeness = torch.tensor(np.exp(-distance_km / CLOSENESS_KM), dtype=torch.float32)
        self.direction = torch.tensor(direction, dtype=torch.float32)

    @staticmethod
    def cutoff_per_hour(cutoff_by_bucket: dict[str, float]) -> np.ndarray:
        """{'1-3': 0.3, '4-12': 0.2, ...} -> one warning cut-off for each of the 48 hours."""
        cutoffs = np.ones(CONFIG["MAX_HORIZON"])
        for bucket, cutoff in cutoff_by_bucket.items():
            first_hour, last_hour = map(int, bucket.split("-"))
            cutoffs[first_hour - 1:last_hour] = cutoff
        return cutoffs

    def fill_gaps(self, times: pd.DatetimeIndex, weather: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Fill short gaps (never rain, as in training) and keep the last 48 hours."""
        lookback = CONFIG["LOOKBACK"]
        filled = {}

        for variable, values in weather.items():
            table = pd.DataFrame(values, index=times, columns=self.city_names)
            if variable != "precipitation":
                table = fill_short_gaps(table)
            table = table.iloc[-lookback:]

            if table.isna().any().any():
                cities = ", ".join(table.columns[table.isna().any()])
                raise PredictionError(f"Too many missing hours of '{variable}' for: {cities}")
            filled[variable] = table.to_numpy("float32")

        return filled

    def prepare_inputs(self, times: pd.DatetimeIndex, weather: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        """`weather` is variable name -> array [hours, cities]. The last hour is the forecast time."""
        lookback, horizon = CONFIG["LOOKBACK"], CONFIG["MAX_HORIZON"]

        # 1. Check the hours and fill small gaps
        is_hourly = len(times) >= lookback and (np.diff(times) == np.timedelta64(1, "h")).all()
        if not is_hourly:
            raise PredictionError(f"Need at least {lookback} hours in a row, got {len(times)}")

        # 2. Keep only what this model was trained on. The live data may have newer variables.
        missing = [variable for variable in self.variables if variable not in weather]
        if missing:
            raise PredictionError(f"The model needs these variables too: {', '.join(missing)}")
        weather = self.fill_gaps(times, {variable: weather[variable] for variable in self.variables})

        # 3. Same features and scaling as in training
        features, feature_names = make_features(weather)
        scaled = (features - self.mean) / self.std

        # 4. Calendar of the past and of the hours to predict
        future_times = pd.date_range(times[-1], periods=horizon + 1, freq="h")[1:]
        wind_now = torch.tensor(steering_wind(features, feature_names)[-1:], dtype=torch.float32)

        # [None] adds the batch dimension: this is a batch of one forecast
        return {
            "weather": torch.tensor(scaled, dtype=torch.float32)[None],
            "calendar_past": torch.tensor(calendar_features(times[-lookback:]))[None],
            "calendar_future": torch.tensor(calendar_features(future_times))[None],
            "edges": edge_features(wind_now, self.closeness, self.direction),
        }

    @torch.no_grad()
    def predict(self, times: pd.DatetimeIndex, weather: dict[str, np.ndarray]) -> np.ndarray:
        """Returns class probabilities [cities, 48 hours, 4 classes]."""
        inputs = self.prepare_inputs(times, weather)
        inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}
        scores, _ = self.model(**inputs)
        return scores[0].softmax(dim=-1).cpu().numpy()

    def format_forecast(self, issued_at: pd.Timestamp, probabilities: np.ndarray) -> dict[str, list[dict]]:
        """City name -> list of 48 hourly forecasts. Times are in UTC."""
        forecast = {}

        for city, city_probabilities in zip(self.city_names, probabilities):
            hours = []
            for index, class_probabilities in enumerate(city_probabilities):
                rain_chance = float(1 - class_probabilities[0])
                hours.append({
                    "valid_at": (issued_at + pd.Timedelta(hours=index + 1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "hours_ahead": index + 1,
                    "rain_chance": round(rain_chance, 4),
                    "rain_class": CONFIG["CLASS_NAMES"][int(class_probabilities.argmax())],
                    "rain_warning": bool(rain_chance >= self.rain_cutoffs[index]),
                    "probabilities": {
                        name: round(float(probability), 4)
                        for name, probability in zip(CONFIG["CLASS_NAMES"], class_probabilities)
                    },
                })
            forecast[city] = hours

        return forecast

    def forecast(self, times: pd.DatetimeIndex, weather: dict[str, np.ndarray]) -> dict[str, list[dict]]:
        """All steps together: recent weather in, readable forecast out."""
        probabilities = self.predict(times, weather)
        return self.format_forecast(issued_at=times[-1], probabilities=probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=checkpoint_path())
    parser.add_argument("--city", default=CONFIG["TARGET_CITY"])
    args = parser.parse_args()

    predictor = RainPredictor(args.checkpoint)
    if args.city not in predictor.city_names:
        raise SystemExit(f"Unknown city. Choose from: {', '.join(predictor.city_names)}")

    times, weather = fetch_live_weather(predictor.city_names)
    hours = predictor.forecast(times, weather)[args.city]

    print(f"Forecast for {args.city}, made at {times[-1]:%Y-%m-%d %H:%M} UTC")
    print(pd.DataFrame(hours).drop(columns="probabilities").to_string(index=False))


if __name__ == "__main__":
    main()
