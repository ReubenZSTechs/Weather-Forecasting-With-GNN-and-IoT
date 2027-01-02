"""
Everything used to judge a model.

Shapes: `probabilities` [forecasts, cities, hours, 4] and `labels` [forecasts, cities, hours].
Class 0 is "no rain", so the chance of rain is 1 - probability of class 0.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from tqdm.auto import tqdm

from ml.src.config import CONFIG
from ml.src.models.gnn import RainGNN
from ml.src.util.graph import RainGraph

PREDICT_BATCH_SIZE = 256


def bucket_name(first_hour: int, last_hour: int) -> str:
    return f"{first_hour}-{last_hour}"


def level_chance(probabilities: np.ndarray, lowest_class: int) -> np.ndarray:
    """Chance of this class or any heavier one."""
    return probabilities[..., lowest_class:].sum(axis=-1)


# ---------------------------------------------------------
# Predictions to compare
# ---------------------------------------------------------
@torch.no_grad()
def predict_probabilities(model: RainGNN, graph: RainGraph, forecast_times: np.ndarray, device: str,
                          description: str | None = None, **shuffle: int) -> np.ndarray:
    """
    Class probabilities of the model. Give a `description` to see a progress bar.
    `shuffle` is passed on to RainGraph.make_batch (shuffled_city or shuffled_variable).
    """
    model.eval()
    batches = np.array_split(forecast_times, max(1, len(forecast_times) // PREDICT_BATCH_SIZE))
    hide_bar = True if description is None else None     # None = show the bar only in a terminal

    probabilities = []
    for batch_times in tqdm(batches, desc=description, leave=False, disable=hide_bar):
        inputs, _ = graph.make_batch(batch_times, device=device, **shuffle)
        scores, _ = model(**inputs)
        probabilities.append(scores.softmax(dim=-1).cpu())

    return torch.cat(probabilities).numpy()


def climatology(graph: RainGraph, train_times: np.ndarray, forecast_times: np.ndarray) -> np.ndarray:
    """
    The usual class mix of every city for that month and hour of the day.
    A model is only useful when it beats this simple forecast.
    """
    month_hour = (graph.times.month * 24 + graph.times.hour).to_numpy()
    n_cities, n_classes = len(graph.city_names), len(CONFIG["CLASS_NAMES"])

    # 1. Count the classes per month-hour and city. Starting at 0.25 avoids dividing by zero.
    hours = np.arange(train_times[-1])
    hours = hours[~graph.is_broken[hours]]
    labels = graph.labels.numpy()[hours]

    counts = np.full((month_hour.max() + 1, n_cities, n_classes), 0.25)
    for city in range(n_cities):
        np.add.at(counts, (month_hour[hours], city, labels[:, city]), 1)
    usual_mix = counts / counts.sum(axis=-1, keepdims=True)

    # 2. Look up the mix for every predicted hour
    future = forecast_times[:, None] + np.arange(1, CONFIG["MAX_HORIZON"] + 1)
    return usual_mix[month_hour[future]].transpose(0, 2, 1, 3)


# ---------------------------------------------------------
# Skill: is the model better than the usual rain chance?
# ---------------------------------------------------------
def skill_row(probabilities: np.ndarray, usual: np.ndarray, labels: np.ndarray) -> dict:
    """Skill and average precision for one group of cities and hours."""
    is_rain = labels > 0
    is_heavy = labels >= CONFIG["RAIN_LEVELS"]["medium or high"]
    rain_chance, usual_chance = 1 - probabilities[..., 0], 1 - usual[..., 0]

    # Brier score = mean squared error of a probability (0 is perfect)
    brier = ((rain_chance - is_rain) ** 2).mean()
    usual_brier = ((usual_chance - is_rain) ** 2).mean()

    row = {
        "rain_skill": 1 - brier / usual_brier,     # 0 = no better than usual, 1 = perfect
        "rain_AP": average_precision_score(is_rain.ravel(), rain_chance.ravel()),
        "medium_high_AP": np.nan,
        "medium_high_AP_usual": np.nan,
    }
    if is_heavy.any():
        row["medium_high_AP"] = average_precision_score(is_heavy.ravel(), level_chance(probabilities, 2).ravel())
        row["medium_high_AP_usual"] = average_precision_score(is_heavy.ravel(), level_chance(usual, 2).ravel())
    return row


def skill_table(graph: RainGraph, probabilities: np.ndarray, usual: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """One row per group of lead hours, for the target city and for all cities together."""
    scopes = {
        graph.target_city: slice(graph.target_index, graph.target_index + 1),
        "all cities": slice(None),
    }

    rows = []
    for scope, cities in scopes.items():
        for first_hour, last_hour in CONFIG["HOUR_BUCKETS"]:
            hours = slice(first_hour - 1, last_hour)
            row = skill_row(probabilities[:, cities, hours], usual[:, cities, hours], labels[:, cities, hours])
            rows.append({"scope": scope, "hours_ahead": bucket_name(first_hour, last_hour), **row})
    return pd.DataFrame(rows)


def rain_skill(probabilities: np.ndarray, usual: np.ndarray, labels: np.ndarray, axis: tuple) -> np.ndarray:
    """Rain skill, averaged over the given axes only. Used for the charts per hour and per city."""
    is_rain = labels > 0
    brier = ((1 - probabilities[..., 0] - is_rain) ** 2).mean(axis=axis)
    usual_brier = ((1 - usual[..., 0] - is_rain) ** 2).mean(axis=axis)
    return 1 - brier / usual_brier


def hourly_skill_table(graph: RainGraph, probabilities: np.ndarray, usual: np.ndarray,
                       labels: np.ndarray) -> pd.DataFrame:
    """Rain skill for every single hour ahead."""
    target = slice(graph.target_index, graph.target_index + 1)
    return pd.DataFrame({
        "hour_ahead": np.arange(1, CONFIG["MAX_HORIZON"] + 1),
        graph.target_city: rain_skill(probabilities[:, target], usual[:, target], labels[:, target], axis=(0, 1)),
        "all cities": rain_skill(probabilities, usual, labels, axis=(0, 1)),
    })


def city_skill_table(graph: RainGraph, probabilities: np.ndarray, usual: np.ndarray,
                     labels: np.ndarray) -> pd.DataFrame:
    """Rain skill of every city for every group of hours, best city first."""
    table = pd.DataFrame({"city": graph.city_names})
    for first_hour, last_hour in CONFIG["HOUR_BUCKETS"]:
        hours = slice(first_hour - 1, last_hour)
        table[bucket_name(first_hour, last_hour)] = rain_skill(
            probabilities[:, :, hours], usual[:, :, hours], labels[:, :, hours], axis=(0, 2))
    return table.sort_values(table.columns[1], ascending=False)


def confusion_table(probabilities: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Number of hours per real class (rows) and most likely class (columns)."""
    class_names = list(CONFIG["CLASS_NAMES"])
    counts = confusion_matrix(labels.ravel(), probabilities.argmax(axis=-1).ravel(), labels=range(len(class_names)))
    return pd.DataFrame(counts, index=class_names, columns=class_names)


# ---------------------------------------------------------
# F1 and average precision: used to compare hyperparameters
# ---------------------------------------------------------
def f1_curve(event: np.ndarray, chance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """F1 score for every possible cut-off. Returns (f1 scores, cut-offs)."""
    precision, recall, cutoffs = precision_recall_curve(event, chance)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return f1, cutoffs


def compute_metrics(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    """All cities and all 48 hours together, averaged over the three rain levels."""
    probabilities = probabilities.reshape(-1, probabilities.shape[-1])
    labels = labels.ravel()

    f1_scores, average_precisions = [], []
    for lowest_class in CONFIG["RAIN_LEVELS"].values():
        event, chance = labels >= lowest_class, level_chance(probabilities, lowest_class)

        # F1 at the best cut-off. Taking the most likely class instead would almost never warn.
        f1, _ = f1_curve(event, chance)
        f1_scores.append(f1.max())
        average_precisions.append(average_precision_score(event, chance))

    return {
        "f1": float(np.mean(f1_scores)),
        "f1_rain": float(f1_scores[0]),
        "avg_precision": float(np.mean(average_precisions)),
        "accuracy": float((probabilities.argmax(axis=1) == labels).mean()),
    }


# ---------------------------------------------------------
# Alerts: how good are the rain warnings?
# ---------------------------------------------------------
def find_warning_cutoffs(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, dict[str, float]]:
    """
    The chance above which to warn: the cut-off with the best F1, per rain level and group of hours.
    Use validation data here, so the test period stays an honest check.
    """
    cutoffs = {}
    for level, lowest_class in CONFIG["RAIN_LEVELS"].items():
        cutoffs[level] = {}
        for first_hour, last_hour in CONFIG["HOUR_BUCKETS"]:
            hours = slice(first_hour - 1, last_hour)
            event = labels[:, :, hours] >= lowest_class
            if not event.any():
                continue

            chance = level_chance(probabilities[:, :, hours], lowest_class)
            f1, possible_cutoffs = f1_curve(event.ravel(), chance.ravel())
            best = f1[:-1].argmax()        # the last F1 value has no cut-off
            cutoffs[level][bucket_name(first_hour, last_hour)] = float(possible_cutoffs[best])
    return cutoffs


def alert_table(graph: RainGraph, cutoffs: dict, probabilities: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Warnings for the target city: how often are they right, and how many events do they catch?"""
    rows = []
    for level, lowest_class in CONFIG["RAIN_LEVELS"].items():
        for first_hour, last_hour in CONFIG["HOUR_BUCKETS"]:
            bucket = bucket_name(first_hour, last_hour)
            if bucket not in cutoffs[level]:
                continue

            hours = slice(first_hour - 1, last_hour)
            event = labels[:, graph.target_index, hours] >= lowest_class
            warned = level_chance(probabilities[:, graph.target_index, hours], lowest_class) >= cutoffs[level][bucket]
            hits = (event & warned).sum()

            rows.append({
                "level": level,
                "hours_ahead": bucket,
                "warn_above": cutoffs[level][bucket],
                "events": int(event.sum()),
                "right_when_warned": hits / warned.sum() if warned.any() else np.nan,
                "events_caught": hits / event.sum() if event.any() else np.nan,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Calibration: when the model says 70%, does it rain 70% of the time?
# ---------------------------------------------------------
def calibration_table(probabilities: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """All cities and hours together, in groups of 10%."""
    rain_chance = 1 - probabilities[..., 0].ravel()
    is_rain = labels.ravel() > 0
    group = np.minimum((rain_chance * 10).astype(int), 9)

    rows = []
    for number in range(10):
        in_group = group == number
        if in_group.any():
            rows.append({
                "forecast": f"{number * 10}-{number * 10 + 10}%",
                "mean_forecast": rain_chance[in_group].mean(),
                "actually_rained": is_rain[in_group].mean(),
                "cases": int(in_group.sum()),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Inside the model: what does it listen to, and what does it need?
# ---------------------------------------------------------
@torch.no_grad()
def average_attention(model: RainGNN, graph: RainGraph, forecast_times: np.ndarray, device: str) -> pd.DataFrame:
    """Mean attention [to, from] over all forecasts and heads. What is left over goes to 'nobody'."""
    if not model.use_graph:
        raise SystemExit("This model was trained with --no-graph, so it has no attention.")

    model.eval()
    total = torch.zeros(len(graph.city_names), len(graph.city_names))
    for start in range(0, len(forecast_times), PREDICT_BATCH_SIZE):
        inputs, _ = graph.make_batch(forecast_times[start:start + PREDICT_BATCH_SIZE], device=device)
        _, attention = model(**inputs)                               # [B, heads, to, from]
        total += attention.mean(dim=1).sum(dim=0).cpu()

    table = pd.DataFrame((total / len(forecast_times)).numpy(), index=graph.city_names, columns=graph.city_names)
    table["nobody"] = 1 - table.sum(axis=1)
    return table


def rain_error(model: RainGNN, graph: RainGraph, forecast_times: np.ndarray, device: str, cities: slice,
               n_hours: int, **shuffle: int) -> float:
    """Brier score of the rain chance for some cities and the first `n_hours` hours."""
    is_rain = graph.true_classes(forecast_times)[:, cities, :n_hours] > 0
    probabilities = predict_probabilities(model, graph, forecast_times, device, **shuffle)
    return ((1 - probabilities[:, cities, :n_hours, 0] - is_rain) ** 2).mean()


def city_influence(model: RainGNN, graph: RainGraph, forecast_times: np.ndarray, device: str,
                   n_hours: int = 12) -> pd.DataFrame:
    """
    How much worse the target city's forecast gets when one city receives the weather of a random
    other moment. This is more trustworthy than reading the attention weights.
    """
    target = slice(graph.target_index, graph.target_index + 1)
    normal_error = rain_error(model, graph, forecast_times, device, target, n_hours)

    rows = []
    for index, city in enumerate(tqdm(graph.city_names, desc="city influence", leave=False, disable=None)):
        error = rain_error(model, graph, forecast_times, device, target, n_hours, shuffled_city=index)
        rows.append({
            "city": city,
            "km": round(graph.distance_km[graph.target_index, index]),
            "error_increase_%": 100 * (error / normal_error - 1),
        })
    return pd.DataFrame(rows).sort_values("error_increase_%", ascending=False)


def variable_influence(model: RainGNN, graph: RainGraph, forecast_times: np.ndarray, device: str,
                       n_hours: int = 12) -> pd.DataFrame:
    """The same test for one weather variable at a time, judged on all cities."""
    everywhere = slice(None)
    normal_error = rain_error(model, graph, forecast_times, device, everywhere, n_hours)

    rows = []
    for index, variable in enumerate(tqdm(graph.feature_names, desc="variable influence", leave=False, disable=None)):
        error = rain_error(model, graph, forecast_times, device, everywhere, n_hours, shuffled_variable=index)
        rows.append({"variable": variable, "error_increase_%": 100 * (error / normal_error - 1)})
    return pd.DataFrame(rows).sort_values("error_increase_%", ascending=False)
