"""
Random hyperparameter search for the rain GNN.

    python -m ml.src.training.gnn_tune --trials 60

Every trial is a short training run, scored on the validation period. The test period is never used
here, so the final test score stays honest. Each trial is saved when it finishes: run the same command
again to continue an interrupted search, or raise --trials to add more.

Writes results/tuning.csv, results/best_params.json and the charts in results/figures/tuning/.
Running a finished search again only draws the charts. Then train properly with:
    python -m ml.src.training.gnn_train --params results/best_params.json
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.stats import loguniform, uniform
from sklearn.model_selection import ParameterSampler
from tqdm.auto import tqdm

from ml.src.config import CONFIG
from ml.src.models.gnn import RainGNN
from ml.src.plots import tuning_plots
from ml.src.training.gnn_train import get_device, split_params, train_model
from ml.src.training.metrics import compute_metrics, predict_probabilities
from ml.src.util.console import print_section, print_settings, print_table
from ml.src.util.graph import RainGraph

SEARCH_SPACE = {
    # Model (every dim must be divisible by every value of heads)
    "dim": [32, 64, 96, 128, 256],
    "mlp_hidden_dim_1": [32, 64, 128, 256],
    "mlp_hidden_dim_2": [16, 32, 64, 128],
    "mlp_hidden_dim_3": [8, 16, 32, 64, 128],
    "mlp_dropout_1": uniform(0.0, 0.4),
    "mlp_dropout_2": uniform(0.0, 0.3),
    "mlp_dropout_3": uniform(0.0, 0.2),
    "heads": [1, 2, 4, 8],
    "lead_dim": [4, 8, 16, 32],
    "dropout": uniform(0.0, 0.5),

    # Training
    "lr": loguniform(3e-4, 5e-3),
    "weight_decay": loguniform(1e-5, 1e-1),
    "warmup_fraction": [0.0, 0.05, 0.1, 0.15, 0.2],
    "max_epochs": [8, 10, 12, 16, 20, 25],
    "patience": [2, 3, 4, 5, 6],
}
METRICS = ("f1", "f1_rain", "avg_precision", "accuracy")


def np_to_py(params: dict) -> dict:
    """ParameterSampler and pandas return numpy values; JSON and checkpoints need plain Python ones."""
    return {name: value.item() if isinstance(value, np.generic) else value for name, value in params.items()}


# ---------------------------------------------------------
# Continuing an earlier search
# ---------------------------------------------------------
def describe_setup(args: argparse.Namespace, graph: RainGraph, train_times: np.ndarray) -> dict:
    """Scores can only be compared between trials with the same data and the same budget."""
    return {
        "data_source": CONFIG["DATA_SOURCE"],
        "space": " ".join(sorted(SEARCH_SPACE)),
        "samples": args.samples,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "cities": len(graph.city_names),
        "train_hours": len(train_times),
    }


def load_finished_trials(path: Path, setup: dict) -> list[dict]:
    """Trials saved by an earlier run with the same setup."""
    if not path.exists():
        return []

    rows = pd.read_csv(path, float_precision="round_trip").to_dict("records")
    for name, value in setup.items():
        if rows and rows[0].get(name) != value:
            raise SystemExit(f"{path} was made with another '{name}' ({rows[0].get(name)}, now {value}). "
                             "Use the old value to continue it, or rename the file to start a new search.")
    return rows


# ---------------------------------------------------------
# The search
# ---------------------------------------------------------
def run_trial(params: dict, graph: RainGraph, train_times: np.ndarray, val_times: np.ndarray, device: str,
              args: argparse.Namespace) -> dict:
    """Train one model and score it. Returns no scores when the trial fails."""
    model_params, training_params = split_params(params)
    torch.manual_seed(args.seed)
    model = RainGNN(n_features=len(graph.feature_names), n_cities=len(graph.city_names), **model_params).to(device)

    try:
        history = train_model(model, graph, train_times, val_times, device, samples=args.samples,
                              batch_size=args.batch_size, seed=args.seed, show_epochs=False, **training_params)
        probabilities = predict_probabilities(model, graph, val_times, device, description="scoring")
    except RuntimeError as error:       # out of memory or diverged: skip it and keep searching
        tqdm.write(f"  failed: {error}")
        return {}

    best = history.loc[history["val_loss"].idxmin()]
    return {
        "final_val_loss": history["val_loss"].iloc[-1],
        "best_val_loss": best["val_loss"],
        **compute_metrics(probabilities, graph.true_classes(val_times)),
        "train_loss": best["train_loss"],
        "best_epoch": int(best["epoch"]),
        "epochs": len(history),
    }


def print_trial(trial: int, scores: dict, seconds: float, rows: list[dict], args: argparse.Namespace):
    """The result of one trial, and whether it is the best one so far."""
    if not scores:
        return

    earlier_scores = [row.get(args.metric, np.nan) for row in rows]
    best_before = np.nanmax(earlier_scores) if np.isfinite(earlier_scores).any() else -np.inf
    is_best = scores[args.metric] > best_before

    tqdm.write("  " + "  ".join(f"{name} {scores[name]:.4f}" for name in METRICS))
    tqdm.write(f"  train loss {scores['train_loss']:.4f}  val loss {scores['best_val_loss']:.4f}  "
               f"best epoch {scores['best_epoch']}/{scores['epochs']}  {seconds:.0f} seconds")
    tqdm.write(f"  NEW BEST: trial {trial + 1}" if is_best else f"  best so far: {args.metric} {best_before:.4f}")


def hyperparameter_search(args: argparse.Namespace, graph: RainGraph, device: str) -> pd.DataFrame:
    """Run all trials that are not finished yet and return the table with every trial."""
    train_times = graph.split("train")
    val_times = graph.split("val")[::CONFIG["EVAL_STEP"]]

    result_path = CONFIG["RESULT_DIR"] / "tuning.csv"
    result_path.parent.mkdir(exist_ok=True)
    setup = describe_setup(args, graph, train_times)
    rows = load_finished_trials(result_path, setup)
    finished = {row["trial"] for row in rows}

    # The same seed always gives the same list of trials, which makes continuing safe
    trials = ParameterSampler(SEARCH_SPACE, n_iter=args.trials, random_state=args.seed)

    for trial, params in enumerate(tqdm(list(trials), desc="tuning", unit="trial", disable=None)):
        if trial in finished:
            continue

        params = np_to_py(params)
        tqdm.write(f"\ntrial {trial + 1}/{args.trials}: "
                   + ", ".join(f"{name}={value:.3g}" for name, value in sorted(params.items())))

        start_time = perf_counter()
        scores = run_trial(params, graph, train_times, val_times, device, args)
        seconds = perf_counter() - start_time
        print_trial(trial, scores, seconds, rows, args)

        rows.append({"trial": trial, **scores, **params, "seconds": round(seconds), **setup})
        pd.DataFrame(rows).to_csv(result_path, index=False)

    return pd.DataFrame(rows)


def best_params(results: pd.DataFrame, metric: str) -> dict:
    """Hyperparameters of the best trial."""
    best_row = results.sort_values(metric, ascending=False).iloc[0]    # failed trials (NaN) go last

    params = {}
    for name, choices in SEARCH_SPACE.items():
        is_whole_number = isinstance(choices, list) and all(isinstance(choice, int) for choice in choices)
        params[name] = int(best_row[name]) if is_whole_number else float(best_row[name])
    return params


# ---------------------------------------------------------
# Command line
# ---------------------------------------------------------
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--samples", type=int, default=6_000, help="forecasts per epoch")
    parser.add_argument("--batch-size", type=int, default=CONFIG["BATCH_SIZE"])
    parser.add_argument("--metric", choices=METRICS, default="f1", help="how to pick the winner")
    parser.add_argument("--seed", type=int, default=CONFIG["SEED"])
    return parser.parse_args()


def report(results: pd.DataFrame, params: dict, metric: str):
    """The best trials, the winner, and the charts."""
    failed = int(results[metric].isna().sum())
    columns = ["trial", *METRICS, "best_val_loss", "seconds"]
    best_trials = results.sort_values(metric, ascending=False)[columns].head(10)

    print_section(f"SEARCH RESULT: {len(results)} trials, {failed} failed, {results['seconds'].sum() / 60:.0f} minutes")
    print_table(best_trials.assign(trial=best_trials["trial"] + 1), title=f"Best trials by {metric}", decimals=4)
    print(f"\n{metric} of all trials: worst {results[metric].min():.4f}, middle {results[metric].median():.4f}, "
          f"best {results[metric].max():.4f}")
    print("\nWinning hyperparameters")
    print_settings(params)

    print_section("CHARTS")
    folder = CONFIG["FIGURE_DIR"] / "tuning"
    finished = results.dropna(subset=[metric])
    tuning_plots.plot_search_progress(finished, metric, folder)
    tuning_plots.plot_hyperparameters(finished, list(SEARCH_SPACE), metric, folder)
    score_names = [metric, *(name for name in METRICS if name != metric), "best_val_loss"]
    tuning_plots.plot_hyperparameter_heatmap(finished, list(SEARCH_SPACE), score_names, folder)


def main():
    args = parse_arguments()
    graph, device = RainGraph(), get_device()

    print_section("HYPERPARAMETER SEARCH")
    print_settings({
        "device": device,
        "data": f"{CONFIG['DATA_SOURCE']}, {len(graph.city_names)} cities, {len(graph.feature_names)} variables",
        "trials": args.trials,
        "forecasts per epoch": args.samples,
        "winner chosen by": f"validation {args.metric}",
        "seed": args.seed,
    })
    results = hyperparameter_search(args, graph, device)

    if args.metric not in results or results[args.metric].isna().all():
        raise SystemExit("Every trial failed.")

    params = best_params(results, metric=args.metric)
    params_path = CONFIG["RESULT_DIR"] / "best_params.json"
    params_path.write_text(json.dumps(params, indent=2))
    report(results, params, metric=args.metric)
    print(f"  hyperparameters saved: {params_path}")


if __name__ == "__main__":
    main()
