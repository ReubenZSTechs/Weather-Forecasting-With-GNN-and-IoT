"""Charts of one training run."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from ml.src.plots.style import BLUE, GREY, LIGHT_GREY, ORANGE, draw_reference_line, save_figure


def plot_learning_curve(history: pd.DataFrame, usual_loss: float, folder: Path):
    """Training and validation loss after every epoch. `usual_loss` is the loss of the usual rain chance."""
    best = history.loc[history["val_loss"].idxmin()]

    figure, axes = plt.subplots(figsize=(9, 4.5))
    axes.plot(history["epoch"], history["train_loss"], color=BLUE, marker="o", label="training")
    axes.plot(history["epoch"], history["val_loss"], color=ORANGE, marker="o", label="validation")
    axes.axvline(best["epoch"], color=LIGHT_GREY, zorder=0)
    axes.annotate(f"saved model: epoch {best['epoch']:.0f}\nvalidation loss {best['val_loss']:.4f}",
                  xy=(best["epoch"], best["val_loss"]), xytext=(8, 22), textcoords="offset points", color=GREY)
    draw_reference_line(axes, usual_loss, f"usual rain chance ({usual_loss:.4f})")

    axes.set(title="Learning curve: does the model learn, and does it start to memorise?", xlabel="epoch",
             ylabel="cross entropy loss (lower is better)")
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.legend(loc="upper right")
    save_figure(figure, folder / "learning_curve.png")


def plot_training_process(history: pd.DataFrame, folder: Path):
    """Learning rate, gradient size and overfitting gap per epoch, each in its own chart."""
    panels = {
        "Learning rate": history["lr"],
        "Gradient size (before clipping at 1)": history["grad_norm"],
        "Overfitting gap (validation - training loss)": history["val_loss"] - history["train_loss"],
    }

    figure, grid = plt.subplots(1, len(panels), figsize=(14, 3.6))
    for axes, (title, values) in zip(grid, panels.items()):
        axes.plot(history["epoch"], values, color=BLUE, marker="o")
        axes.set(title=title, xlabel="epoch")
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    save_figure(figure, folder / "training_process.png")
