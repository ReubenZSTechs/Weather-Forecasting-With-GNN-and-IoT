"""Charts of the weather data, before any model is involved."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.src.plots.style import BLUE, RAIN_COLOURS, draw_heatmap, save_figure


def plot_class_distribution(class_shares: pd.DataFrame, folder: Path):
    """How often does each city have low, medium and high rain? The rest of the hours are dry."""
    wettest_last = class_shares.set_index("city").drop(columns="no_rain")
    wettest_last = wettest_last.loc[wettest_last.sum(axis=1).sort_values().index]

    figure, axes = plt.subplots(figsize=(8, 7.5))
    left = np.zeros(len(wettest_last))
    for name, colour in zip(wettest_last, RAIN_COLOURS):
        axes.barh(wettest_last.index, wettest_last[name], left=left, height=0.65, color=colour, edgecolor="white",
                  label=name)
        left += wettest_last[name].to_numpy()

    axes.set(title="How often does it rain? (all other hours are dry)", xlabel="% of all hours")
    axes.grid(axis="y", visible=False)
    axes.legend(loc="lower right")
    save_figure(figure, folder / "class_distribution.png")


def plot_rain_calendar(rain_calendar: pd.DataFrame, city: str, folder: Path):
    """Chance of rain for every month and hour. This is the 'usual rain chance' a model has to beat."""
    figure, axes = plt.subplots(figsize=(11, 4.5))
    draw_heatmap(axes, 100 * rain_calendar, title=f"When does it rain in {city}?", label="% of hours with rain")
    axes.set(xlabel="hour of the day (WIB)", ylabel="month")
    axes.tick_params(axis="y", rotation=0)
    save_figure(figure, folder / "rain_calendar.png")


def plot_feature_distributions(features: pd.DataFrame, city: str, folder: Path):
    """Histogram of every input variable."""
    figure, grid = plt.subplots(2, int(np.ceil(features.shape[1] / 2)), figsize=(15, 5.5))
    for axes, name in zip(grid.flat, features):
        axes.hist(features[name], bins=40, color=BLUE, edgecolor="white", linewidth=0.3)
        axes.set_title(name)
        axes.set_yticks([])
        axes.locator_params(axis="x", nbins=4)
    for axes in grid.flat[features.shape[1]:]:
        axes.set_visible(False)

    figure.suptitle(f"Distribution of the model inputs in {city} (training years)", x=0.01, ha="left",
                    fontweight="bold")
    save_figure(figure, folder / "feature_distributions.png")


def plot_feature_correlation(features: pd.DataFrame, city: str, folder: Path):
    """Variables that say almost the same thing have a correlation close to 1 or -1."""
    figure, axes = plt.subplots(figsize=(9, 7.5))
    draw_heatmap(axes, features.corr(method="spearman"), title=f"Correlation between the variables in {city}",
                 label="rank correlation", diverging=True, limit=1, number_format=".2f")
    save_figure(figure, folder / "feature_correlation.png")


def plot_city_rain_correlation(correlation: pd.DataFrame, folder: Path):
    """Which cities have rain at the same time?"""
    correlation = correlation.mask(np.eye(len(correlation), dtype=bool))      # a city with itself is always 1
    figure, axes = plt.subplots(figsize=(10, 8.5))
    draw_heatmap(axes, correlation, title="Do two cities have rain in the same hour?",
                 label="correlation of rain / no rain", diverging=True)
    save_figure(figure, folder / "city_rain_correlation.png")
