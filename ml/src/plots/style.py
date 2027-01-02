"""The look of every chart: colours, fonts, and two helpers that all chart files use."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")      # draw straight to files, so it also works without a screen

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# Colours that colour-blind readers can also tell apart
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LIGHT_BLUE, DARK_BLUE = "#84b9f3", "#0e3d7e"
INK, GREY, LIGHT_GREY, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
RAIN_COLOURS = (LIGHT_BLUE, BLUE, DARK_BLUE)      # low, medium, high

# Small to large: light to dark blue.  Negative to positive: red, grey, blue
SEQUENTIAL = LinearSegmentedColormap.from_list("sequential", ["#f4f9ff", LIGHT_BLUE, BLUE, DARK_BLUE])
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#a61c1d", "#ec4647", "#efefef", BLUE, DARK_BLUE])

plt.rcParams.update({
    "figure.dpi": 130,
    "figure.constrained_layout.use": True,
    "font.size": 10,
    "text.color": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": GREY,
    "axes.edgecolor": LIGHT_GREY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "lines.linewidth": 2,
    "legend.frameon": False,
})


def save_figure(figure: plt.Figure, path: Path) -> Path:
    """Save the chart, close it to free memory, and say where it is."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(figure)
    print(f"  chart saved: {path}")
    return path


def draw_heatmap(axes: plt.Axes, table: pd.DataFrame, title: str, label: str, diverging: bool = False,
                 limit: float | None = None, number_format: str | None = None):
    """
    One heatmap. `diverging` puts grey at 0, with red below and blue above.
    `limit` is the value of the darkest colour. `number_format`, e.g. ".2f", writes the values in the cells.
    """
    limit = limit or float(table.abs().max().max())
    sns.heatmap(
        table, ax=axes,
        cmap=DIVERGING if diverging else SEQUENTIAL,
        vmin=-limit if diverging else 0, vmax=limit,
        annot=number_format is not None, fmt=number_format or "",
        linewidths=1, linecolor="white",
        cbar_kws={"label": label, "shrink": 0.8},
    )
    axes.set_title(title)
    axes.grid(False)
    axes.tick_params(length=0)


def draw_reference_line(axes: plt.Axes, value: float, label: str):
    """A dashed horizontal line to compare with, explained in the legend."""
    axes.axhline(value, color=GREY, linestyle=(0, (6, 4)), linewidth=1.5, label=label)
