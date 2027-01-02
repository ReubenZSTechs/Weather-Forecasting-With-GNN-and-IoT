"""Charts of the final test."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from ml.src.config import CONFIG
from ml.src.plots.style import (
    AQUA, BLUE, GREY, LIGHT_BLUE, ORANGE, draw_heatmap, draw_reference_line, save_figure,
)


def plot_skill_by_hour(hourly_skill: pd.DataFrame, target_city: str, folder: Path):
    """How fast does the forecast get worse when we look further ahead?"""
    figure, axes = plt.subplots(figsize=(9, 4.5))
    axes.plot(hourly_skill["hour_ahead"], hourly_skill["all cities"], color=BLUE, label="all cities")
    axes.plot(hourly_skill["hour_ahead"], hourly_skill[target_city], color=ORANGE, label=target_city)
    draw_reference_line(axes, 0, "no better than the usual rain chance")

    axes.set(title="Rain skill per hour ahead", xlabel="hours ahead", ylabel="rain skill (1 = perfect)",
             xticks=range(0, CONFIG["MAX_HORIZON"] + 1, 6))
    axes.legend(loc="upper right")
    save_figure(figure, folder / "skill_by_hour.png")


def plot_skill_heatmap(city_skill: pd.DataFrame, folder: Path):
    """Rain skill of every city and group of hours."""
    figure, axes = plt.subplots(figsize=(7, 9))
    draw_heatmap(axes, city_skill.set_index("city"), title="Where does the forecast work?",
                 label="rain skill (0 = usual rain chance)", diverging=True, number_format=".2f")
    axes.set(xlabel="hours ahead", ylabel="")
    save_figure(figure, folder / "skill_heatmap.png")


def plot_confusion_matrix(confusion: pd.DataFrame, folder: Path):
    """Most likely class against what really happened. Every row adds up to 100%."""
    shares = 100 * confusion.div(confusion.sum(axis=1), axis=0)

    figure, axes = plt.subplots(figsize=(6.5, 5))
    draw_heatmap(axes, shares, title="Confusion matrix (all cities, 1-48 hours ahead)",
                 label="% of the hours that were really this class", limit=100, number_format=".1f")
    axes.set(xlabel="most likely class according to the model", ylabel="what really happened")
    save_figure(figure, folder / "confusion_matrix.png")


def plot_calibration(calibration: pd.DataFrame, folder: Path):
    """Forecast chance against how often it rained, and how often each chance is given."""
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(6.5, 7), height_ratios=[3, 1], sharex=True)

    top.plot([0, 1], [0, 1], color=GREY, linestyle=(0, (6, 4)), linewidth=1.5, label="perfect")
    top.plot(calibration["mean_forecast"], calibration["actually_rained"], color=BLUE, marker="o", label="model")
    top.set(title="Calibration: does it rain as often as the model says?", ylabel="how often it rained")
    top.legend(loc="upper left")

    bottom.bar(calibration["mean_forecast"], calibration["cases"], width=0.06, color=LIGHT_BLUE)
    bottom.set(yscale="log", xlabel="rain chance given by the model", ylabel="hours (log scale)")
    save_figure(figure, folder / "calibration.png")


def plot_precision_recall(probabilities: np.ndarray, labels: np.ndarray, folder: Path):
    """The trade-off behind every warning: catch more rain, or be right more often."""
    figure, grid = plt.subplots(1, len(CONFIG["RAIN_LEVELS"]), figsize=(14, 4.2), sharey=True)

    for axes, (level, lowest_class) in zip(grid, CONFIG["RAIN_LEVELS"].items()):
        for (first_hour, last_hour), colour in zip(CONFIG["HOUR_BUCKETS"], (BLUE, ORANGE, AQUA, GREY)):
            hours = slice(first_hour - 1, last_hour)
            event = labels[:, :, hours].ravel() >= lowest_class
            chance = probabilities[:, :, hours, lowest_class:].sum(axis=-1).ravel()
            precision, recall, _ = precision_recall_curve(event, chance, drop_intermediate=True)
            axes.plot(recall, precision, color=colour, label=f"{first_hour}-{last_hour} h ahead")

        how_often = (labels >= lowest_class).mean()
        draw_reference_line(axes, how_often, "random guessing")
        axes.set(title=f"{level} ({100 * how_often:.1f}% of all hours)", xlabel="share of the events caught",
                 xlim=(0, 1), ylim=(0, 1))

    grid[0].set_ylabel("share of the warnings that are right")
    grid[-1].legend(loc="upper right")
    save_figure(figure, folder / "precision_recall.png")


def plot_alerts(alerts: pd.DataFrame, city: str, folder: Path):
    """Warnings with the saved cut-offs: right when warned, and events caught."""
    levels = list(CONFIG["RAIN_LEVELS"])
    figure, grid = plt.subplots(1, len(levels), figsize=(14, 4), sharey=True)

    for axes, level in zip(grid, levels):
        table = alerts[alerts["level"] == level]
        positions = np.arange(len(table))
        axes.bar(positions - 0.19, 100 * table["right_when_warned"], width=0.35, color=BLUE, label="right when warned")
        axes.bar(positions + 0.19, 100 * table["events_caught"], width=0.35, color=ORANGE, label="events caught")
        axes.set_xticks(positions, table["hours_ahead"])
        axes.set(title=level, xlabel="hours ahead", ylim=(0, 100))
        axes.grid(axis="x", visible=False)

    grid[0].set_ylabel(f"% ({city})")
    grid[-1].legend(loc="upper right")
    save_figure(figure, folder / "alerts.png")


def plot_example_forecast(example: pd.DataFrame, city: str, folder: Path):
    """The first two weeks of the test period: forecast chance above, real rain below."""
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(13, 5.5), height_ratios=[3, 2], sharex=True)
    top.plot(example["time"], 100 * example["usual_chance"], color=GREY, linewidth=1.2, label="usual rain chance")
    top.plot(example["time"], 100 * example["rain_chance"], color=BLUE, label="forecast")
    top.set(title=f"{city}: rain chance given at most {CONFIG['EVAL_STEP']} hours ahead", ylabel="rain chance (%)",
            ylim=(0, 100))
    top.legend(loc="upper right")

    bottom.bar(example["time"], example["rain_mm"], width=1 / 24, color=BLUE)
    bottom.set(title="What really fell", ylabel="mm per hour", xlabel="time (UTC)")
    save_figure(figure, folder / "example_forecast.png")
