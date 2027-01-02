"""Charts of the hyperparameter search."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from ml.src.plots.style import BLUE, GREY, LIGHT_GREY, ORANGE, draw_heatmap, save_figure

LOG_SCALE_PARAMS = ("lr", "weight_decay")
PLOTS_PER_ROW = 5


def plot_search_progress(results: pd.DataFrame, metric: str, folder: Path):
    """Score of every trial, and the best score found so far."""
    trial_numbers = results["trial"] + 1
    best_trial = results[metric].idxmax()

    figure, axes = plt.subplots(figsize=(9, 4))
    axes.scatter(trial_numbers, results[metric], color=LIGHT_GREY, s=40, label="one trial")
    axes.step(trial_numbers, results[metric].cummax(), where="post", color=BLUE, label="best so far")
    axes.scatter(trial_numbers[best_trial], results[metric][best_trial], color=ORANGE, s=80, zorder=3,
                 label=f"winner: trial {trial_numbers[best_trial]} ({results[metric][best_trial]:.4f})")

    axes.set(title="Search progress: is the search still finding better models?", xlabel="trial",
             ylabel=f"validation {metric}")
    axes.legend(loc="lower right")
    save_figure(figure, folder / "search_progress.png")


def plot_hyperparameters(results: pd.DataFrame, param_names: list[str], metric: str, folder: Path):
    """One small chart per hyperparameter: its value against the score."""
    n_rows = int(np.ceil(len(param_names) / PLOTS_PER_ROW))
    figure, grid = plt.subplots(n_rows, PLOTS_PER_ROW, figsize=(15, 2.9 * n_rows), sharey=True)
    best_row = results.loc[results[metric].idxmax()]

    for axes, name in zip(grid.flat, param_names):
        axes.scatter(results[name], results[metric], color=BLUE, alpha=0.5, s=28, linewidths=0)
        axes.scatter(best_row[name], best_row[metric], color=ORANGE, s=70, zorder=3)
        axes.set_title(name)
        if name in LOG_SCALE_PARAMS:
            axes.set_xscale("log")
            axes.xaxis.set_minor_formatter(NullFormatter())      # the labels in between would overlap
    for axes in grid[:, 0]:
        axes.set_ylabel(f"validation {metric}")
    for axes in grid.flat[len(param_names):]:
        axes.set_visible(False)

    figure.suptitle("Which values work? Every dot is one trial, orange is the winner", x=0.01, ha="left",
                    fontweight="bold")
    save_figure(figure, folder / "hyperparameters.png")


def plot_hyperparameter_heatmap(results: pd.DataFrame, param_names: list[str], metrics: list[str], folder: Path):
    """Rank correlation between every hyperparameter and every score."""
    correlation = results[param_names + metrics].corr(method="spearman").loc[param_names, metrics]
    order = correlation[metrics[0]].abs().sort_values(ascending=False).index

    # With n trials, a correlation closer to 0 than this easily happens by chance
    noise_level = 2 / np.sqrt(len(results))

    figure, axes = plt.subplots(figsize=(8, 7))
    draw_heatmap(axes, correlation.loc[order], title="Which hyperparameters matter?",
                 label="rank correlation", diverging=True, limit=1, number_format=".2f")
    axes.set_xlabel(f"Between -{noise_level:.2f} and {noise_level:.2f} can be pure chance with {len(results)} trials.\n"
                    "For a loss, lower is better, so its signs are reversed.", color=GREY)
    save_figure(figure, folder / "hyperparameter_heatmap.png")
