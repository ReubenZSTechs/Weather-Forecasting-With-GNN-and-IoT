"""Random hyperparameter search for the rain GNN.

    python -m rain_gnn.training.tune --trials 20

Each trial is a short training run, scored by validation loss. The test period is never
used here, so the final test score stays honest. Every trial is saved as it finishes:
run the same command again to resume, or raise --trials to add more.

Writes results/tuning.csv and results/best_params.json. Then train properly with:
    python -m rain_gnn.training.train --params results/best_params.json
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import loguniform, uniform
from sklearn.metrics import average_precision_score, precision_recall_curve
from tqdm.auto import tqdm
from sklearn.model_selection import ParameterSampler

import ml.src.config as C
from ml.src.models.gnn import RainGNN
from ml.src.util.graph import RainGraph
from ml.src.training.gnn_train import EVAL_STEP, fit, predict, truth

SPACE = {
    # model (every dim must be divisible by every heads value)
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

    # optimiser
    "lr": loguniform(3e-4, 5e-3),
    "weight_decay": loguniform(1e-5, 1e-1),
    "warmup_frac": [0.0, 0.05, 0.1, 0.15, 0.2],
    'epochs': [8, 10, 12, 16, 20, 25],
    'patience': [2, 3, 4, 5, 6]
}
OPTIMISER = ("lr", "weight_decay", "warmup_frac", "epochs", "patience")
METRICS = ("f1", "f1_rain", "avg_precision", "accuracy")


def scores(prob, y):
    """All metrics for one model: every city and all 48 hours together."""
    prob, y = prob.reshape(-1, prob.shape[-1]), y.ravel()
    f1, ap = [], []
    for level in (1, 2, 3):                 # any rain, medium or high, high
        event, p = y >= level, prob[:, level:].sum(1)
        precision, recall, _ = precision_recall_curve(event, p)
        # F1 at the best cut-off. Using "most likely class" instead would almost never warn.
        f1.append((2 * precision * recall / np.maximum(precision + recall, 1e-9)).max())
        ap.append(average_precision_score(event, p))
    return {"f1": float(np.mean(f1)), "f1_rain": float(f1[0]),
            "avg_precision": float(np.mean(ap)),
            "accuracy": float((prob.argmax(1) == y).mean())}



if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--samples", type=int, default=6_000, help="issue times per epoch")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--metric", choices=METRICS, default="f1", help="how to pick the winner")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = RainGraph()
    train_t, val_t = g.split("train"), g.split("val")[::EVAL_STEP]

    C.RESULTS_DIR.mkdir(exist_ok=True)
    log = C.RESULTS_DIR / "tuning.csv"
    # Scores are only comparable between trials run with the same budget and data.
    setup = {"space": " ".join(sorted(SPACE)), "metrics": " ".join(METRICS),
             "samples": a.samples, "batch": a.batch, "seed": a.seed,
             "cities": len(g.names), "train_hours": len(train_t)}
    rows = pd.read_csv(log).to_dict("records") if log.exists() else []
    if rows and any(rows[0].get(k) != v for k, v in setup.items()):
        raise SystemExit(f"{log} was made with other settings or data. Rename it to start again.")
    done = {r["trial"] for r in rows}

    # The same seed always gives the same list, which is what makes resuming safe.
    trials = list(enumerate(ParameterSampler(SPACE, a.trials, random_state=a.seed)))
    todo = [(i, params) for i, params in trials if i not in done]
    val_y = truth(g, val_t)
    bar = tqdm(todo, desc="tuning", unit="trial", total=len(trials),
               initial=len(trials) - len(todo), disable=None)
    for trial, params in bar:
        params = {k: v.item() if hasattr(v, "item") else v for k, v in params.items()}
        tqdm.write(f"\ntrial {trial + 1}/{a.trials}: "
                   + ", ".join(f"{k}={v:.3g}" for k, v in sorted(params.items())))
        optim = {k: params[k] for k in OPTIMISER}
        shape = {k: v for k, v in params.items() if k not in OPTIMISER}
        torch.manual_seed(a.seed)
        model = RainGNN(len(g.features), len(g.names), **shape).to(device)
        start = time.time()
        try:
            best_loss, final_loss = fit(model, g, train_t, val_t, device, samples=a.samples,
                                        batch_size=a.batch, seed=a.seed, **optim)
            result = {"final_val_loss": final_loss, "best_val_loss": best_loss,
                      **scores(predict(model, g, val_t, device, desc="scoring"), val_y)}
        except RuntimeError as exc:         # out of memory or diverged: skip, keep searching
            tqdm.write(f"  failed: {exc}")
            result = {}
        else:
            tqdm.write("  result: " + ", ".join(f"{k}={v:.4f}" for k, v in result.items()))
        rows.append({"trial": trial, **result, **params,
                     "seconds": round(time.time() - start), **setup})
        pd.DataFrame(rows).to_csv(log, index=False)
        so_far = pd.Series([r.get(a.metric) for r in rows], dtype=float).max()
        bar.set_postfix({f"best {a.metric}": f"{so_far:.4f}"})

    table = pd.DataFrame(rows)
    if a.metric not in table or table[a.metric].isna().all():
        raise SystemExit("Every trial failed.")
    table = table.sort_values(a.metric, ascending=False)       # failed trials go last
    best = table.iloc[0]
    whole = ("dim", "heads", "lead_dim", "epochs", "patience")
    best = {k: int(best[k]) if k in whole else float(best[k]) for k in SPACE}
    (C.RESULTS_DIR / "best_params.json").write_text(json.dumps(best, indent=2))
    print(f"\nBest trials by {a.metric}:")
    print(table[["trial", *METRICS, "final_val_loss", "best_val_loss"]].head(5)
          .round(4).to_string(index=False))
    print(f"\nSaved {C.RESULTS_DIR / 'best_params.json'}: {best}")