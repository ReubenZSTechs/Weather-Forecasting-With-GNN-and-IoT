"""
Train the rain GNN and check it on the test period.

    python -m ml.src.training.gnn_train --params results/best_params.json              # with the city graph
    python -m ml.src.training.gnn_train --params results/best_params.json --no-graph   # every city on its own

Run both: the difference between them is what connecting the cities is really worth.

Writes results/<run>.pt, results/<run>_history.csv, results/<run>_metrics.csv, (graph only)
results/<run>_influence.csv, and the charts in results/figures/<run>/training/
"""
import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as func
from tqdm.auto import tqdm

from ml.src.config import CONFIG
from ml.src.models.checkpoint import checkpoint_path, save_checkpoint
from ml.src.models.gnn import RainGNN
from ml.src.models.summary import count_parameters, layer_table
from ml.src.plots import training_plots
from ml.src.training.metrics import (
    city_influence,
    climatology,
    find_warning_cutoffs,
    predict_probabilities,
    skill_table,
)
from ml.src.util.console import print_section, print_settings, print_table
from ml.src.util.graph import RainGraph

# These belong to train_model(). All other hyperparameters belong to RainGNN().
TRAINING_PARAMS = ("lr", "weight_decay", "warmup_fraction", "max_epochs", "patience")


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def split_params(params: dict) -> tuple[dict, dict]:
    """Returns (hyperparameters for RainGNN, hyperparameters for train_model)."""
    model_params = {name: value for name, value in params.items() if name not in TRAINING_PARAMS}
    training_params = {name: value for name, value in params.items() if name in TRAINING_PARAMS}
    return model_params, training_params


# ---------------------------------------------------------
# Training
# ---------------------------------------------------------
def make_warmup_schedule(optimizer: torch.optim.Optimizer, warmup_fraction: float, total_steps: int):
    """
    The learning rate climbs from 0 to lr, then falls in a straight line back to 0.
    warmup_fraction = 0 switches the schedule off (constant learning rate).
    """
    warmup_steps = max(1, round(warmup_fraction * total_steps))

    def lr_factor(step: int) -> float:
        if not warmup_fraction:
            return 1.0
        if step < warmup_steps:
            return step / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def cross_entropy(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """The training loss, calculated from probabilities instead of scores."""
    log_probabilities = torch.tensor(probabilities).clamp_min(1e-7).log()
    return func.nll_loss(log_probabilities.flatten(0, 2), torch.tensor(labels).flatten()).item()


def validation_loss(model: RainGNN, graph: RainGraph, val_times: np.ndarray, device: str) -> float:
    """Loss on the validation period."""
    probabilities = predict_probabilities(model, graph, val_times, device, description="validating")
    return cross_entropy(probabilities, graph.true_classes(val_times))


def train_one_epoch(model: RainGNN, graph: RainGraph, epoch_times: np.ndarray, batch_size: int,
                    optimizer: torch.optim.Optimizer, scheduler, device: str,
                    description: str) -> tuple[float, float]:
    """Go through the chosen forecast times once. Returns (mean loss, mean gradient size)."""
    model.train()
    losses, grad_norms = [], []
    progress_bar = tqdm(range(0, len(epoch_times), batch_size), desc=description, unit="batch",
                        leave=False, disable=None)

    for start in progress_bar:
        inputs, labels = graph.make_batch(epoch_times[start:start + batch_size], device=device)
        scores, _ = model(**inputs)
        loss = func.cross_entropy(scores.flatten(0, 2), labels.to(device).flatten())

        optimizer.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), CONFIG["DEFAULT_GRAD_CLIP"])
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        grad_norms.append(grad_norm.item())
        progress_bar.set_postfix(loss=f"{losses[-1]:.3f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")

    return float(np.mean(losses)), float(np.mean(grad_norms))


def train_model(
        model: RainGNN,
        graph: RainGraph,
        train_times: np.ndarray,
        val_times: np.ndarray,
        device: str,
        samples: int = CONFIG["DEFAULT_SAMPLES"],
        batch_size: int = CONFIG["BATCH_SIZE"],
        lr: float = CONFIG["DEFAULT_LR"],
        weight_decay: float = CONFIG["DEFAULT_WEIGHT_DECAY"],
        warmup_fraction: float = CONFIG["DEFAULT_WARMUP_FRACTION"],
        max_epochs: int = CONFIG["DEFAULT_MAX_EPOCHS"],
        patience: int = CONFIG["DEFAULT_PATIENCE"],
        seed: int = CONFIG["SEED"],
        show_epochs: bool = True
    ) -> pd.DataFrame:
    """
    Train with early stopping and leave the best weights in `model`.
    Returns the history: one row per epoch.
    """
    samples = min(samples, len(train_times))
    steps_per_epoch = int(np.ceil(samples / batch_size))

    random_generator = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = make_warmup_schedule(optimizer, warmup_fraction, total_steps=max_epochs * steps_per_epoch)

    best_loss, best_state, bad_epochs, history = np.inf, None, 0, []
    if show_epochs:
        print(f"{'epoch':>7}  {'train loss':>10}  {'val loss':>8}  {'learning rate':>13}  {'seconds':>7}")

    for epoch in range(1, max_epochs + 1):
        start_time = perf_counter()

        # 1. Training phase, on a new random part of the training period
        epoch_times = random_generator.choice(train_times, samples, replace=False)
        train_loss, grad_norm = train_one_epoch(model, graph, epoch_times, batch_size, optimizer, scheduler, device,
                                                description=f"epoch {epoch}/{max_epochs}")

        # 2. Validation phase
        loss = validation_loss(model, graph, val_times, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": loss,
            "lr": scheduler.get_last_lr()[0],
            "grad_norm": grad_norm,
            "seconds": perf_counter() - start_time,
        })
        if show_epochs:
            tqdm.write(f"{epoch:>4}/{max_epochs:<2}  {train_loss:>10.4f}  {loss:>8.4f}  {history[-1]['lr']:>13.2e}  "
                       f"{history[-1]['seconds']:>7.1f}{'  <- best so far' if loss < best_loss else ''}")

        # 3. Early stopping
        if loss < best_loss:
            best_loss, bad_epochs = loss, 0
            best_state = {name: weight.detach().cpu().clone() for name, weight in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs == patience:
                if show_epochs:
                    print(f"Stopped early: no improvement for {patience} epochs.")
                break

    if best_state is None:
        raise RuntimeError("Validation loss was never a number; try a lower learning rate")

    model.load_state_dict(best_state)
    return pd.DataFrame(history)


# ---------------------------------------------------------
# Command line
# ---------------------------------------------------------
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-graph", action="store_true", help="do not connect the cities")
    parser.add_argument("--params", help="best_params.json from gnn_tune; replaces the options below it covers")
    parser.add_argument("--lr", type=float, default=CONFIG["DEFAULT_LR"])
    parser.add_argument("--weight-decay", type=float, default=CONFIG["DEFAULT_WEIGHT_DECAY"])
    parser.add_argument("--warmup-fraction", type=float, default=CONFIG["DEFAULT_WARMUP_FRACTION"],
                        help="share of training spent warming up, e.g. 0.1; 0 = constant learning rate")
    parser.add_argument("--max-epochs", type=int, default=CONFIG["DEFAULT_MAX_EPOCHS"])
    parser.add_argument("--patience", type=int, default=CONFIG["DEFAULT_PATIENCE"])
    parser.add_argument("--samples", type=int, default=CONFIG["DEFAULT_SAMPLES"], help="forecasts per epoch")
    parser.add_argument("--batch-size", type=int, default=CONFIG["BATCH_SIZE"])
    parser.add_argument("--seed", type=int, default=CONFIG["SEED"])
    return parser.parse_args()


def read_params(args: argparse.Namespace) -> dict:
    """Hyperparameters from the command line, replaced by the ones in the --params file."""
    params = {name: getattr(args, name) for name in TRAINING_PARAMS}
    if args.params:
        with open(args.params) as file:
            params.update(json.load(file))
    return params


def print_training_summary(history: pd.DataFrame, usual_loss: float):
    """The learning curve in words."""
    best = history.loc[history["val_loss"].idxmin()]
    print()
    print_settings({
        "best epoch": f"{best['epoch']:.0f} of {len(history)}",
        "validation loss": f"{best['val_loss']:.4f} (usual rain chance: {usual_loss:.4f}, "
                           f"so {100 * (1 - best['val_loss'] / usual_loss):.1f}% better)",
        "overfitting gap": f"{best['val_loss'] - best['train_loss']:+.4f} (validation - training loss)",
        "training time": f"{history['seconds'].sum():.0f} seconds",
    })


def main():
    args = parse_arguments()
    device = get_device()
    model_path = checkpoint_path(use_graph=not args.no_graph, seed=args.seed)
    run_name = model_path.stem
    figure_dir = CONFIG["FIGURE_DIR"] / run_name / "training"
    model_params, training_params = split_params(read_params(args))
    CONFIG["RESULT_DIR"].mkdir(exist_ok=True)      # now, so that saving cannot fail after the training

    # 1. Data
    graph = RainGraph()
    train_times = graph.split("train")
    val_times = graph.split("val")[::CONFIG["EVAL_STEP"]]
    test_times = graph.split("test")[::CONFIG["EVAL_STEP"]]
    val_labels = graph.true_classes(val_times)

    print_section(f"TRAINING {run_name}")
    print_settings({
        "device": device,
        "data": f"{CONFIG['DATA_SOURCE']}, {len(graph.city_names)} cities, {len(graph.feature_names)} variables",
        "forecasts": f"{len(train_times):,} training, {len(val_times):,} validation, {len(test_times):,} test",
        "forecasts per epoch": args.samples,
        "batch size": args.batch_size,
        **model_params,
        **training_params,
    })

    # 2. Model
    torch.manual_seed(args.seed)
    model = RainGNN(n_features=len(graph.feature_names), n_cities=len(graph.city_names),
                    use_graph=not args.no_graph, **model_params).to(device)
    print_table(layer_table(model), title=f"Model with {count_parameters(model):,} weights", decimals=1)

    # 3. Training
    print_section("EPOCHS")
    history = train_model(model, graph, train_times, val_times, device, samples=args.samples,
                          batch_size=args.batch_size, seed=args.seed, **training_params)
    usual_loss = cross_entropy(climatology(graph, train_times, val_times), val_labels)
    history.to_csv(CONFIG["RESULT_DIR"] / f"{run_name}_history.csv", index=False)
    print_training_summary(history, usual_loss)
    training_plots.plot_learning_curve(history, usual_loss, figure_dir)
    training_plots.plot_training_process(history, figure_dir)

    # 4. Save the model with its warning cut-offs, which are chosen on the validation period
    val_probabilities = predict_probabilities(model, graph, val_times, device, description="finding cut-offs")
    save_checkpoint(model_path, model, info={
        "model_params": model_params,
        "city_names": graph.city_names,
        "feature_names": graph.feature_names,
        "mean": graph.mean,
        "std": graph.std,
        "warning_cutoffs": find_warning_cutoffs(val_probabilities, val_labels),
        "data_source": CONFIG["DATA_SOURCE"],
        "seed": args.seed,
    })
    print(f"  model saved: {model_path}")

    # 5. Quick test. Run gnn_test for the full one.
    metrics = skill_table(
        graph,
        probabilities=predict_probabilities(model, graph, test_times, device, description="testing"),
        usual=climatology(graph, train_times, test_times),
        labels=graph.true_classes(test_times),
    )
    metrics.to_csv(CONFIG["RESULT_DIR"] / f"{run_name}_metrics.csv", index=False)
    print_section("QUICK TEST (rain_skill: 0 = no better than the usual chance, 1 = perfect)")
    print_table(metrics)

    # 6. Which cities matter?
    if not args.no_graph:
        influence = city_influence(model, graph, test_times[::4], device)
        influence.to_csv(CONFIG["RESULT_DIR"] / f"{run_name}_influence.csv", index=False)
        print_table(influence.head(10), title=f"Cities the {graph.target_city} forecast relies on (1-12 h ahead)",
                    decimals=2)


if __name__ == "__main__":
    main()
