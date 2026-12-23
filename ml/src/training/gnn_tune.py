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

import pandas as pd
import torch
from scipy.stats import loguniform, uniform
from sklearn.model_selection import ParameterSampler

import ml.src.config as C
from ml.src.models.gnn import RainGNN
from ml.src.util.graph import RainGraph
from ml.src.training.gnn_train import EVAL_STEP, fit

SPACE = {
    # model (every dim must be divisible by every heads value)
    "dim": [32, 64, 96, 128],               # city embedding + GRU + attention width
    "heads": [2, 4, 8],
    "lead_dim": [8, 16, 32],                # embedding of "hours ahead"
    "dropout": uniform(0.0, 0.5),           # 0.0 to 0.5
    # optimiser
    "lr": loguniform(3e-4, 5e-3),
    "weight_decay": loguniform(1e-5, 1e-1),
}
OPTIMISER = ("lr", "weight_decay")



if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--samples", type=int, default=6_000, help="issue times per epoch")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = RainGraph()
    train_t, val_t = g.split("train"), g.split("val")[::EVAL_STEP]

    C.RESULTS_DIR.mkdir(exist_ok=True)
    log = C.RESULTS_DIR / "tuning.csv"
    # Scores are only comparable between trials run with the same budget and data.
    setup = {"epochs": a.epochs, "samples": a.samples, "batch": a.batch,
                "patience": a.patience, "seed": a.seed,
                "cities": len(g.names), "train_hours": len(train_t)}
    rows = pd.read_csv(log).to_dict("records") if log.exists() else []
    if rows and any(rows[0].get(k) != v for k, v in setup.items()):
        raise SystemExit(f"{log} was made with other settings or data. Rename it to start again.")
    done = {r["trial"] for r in rows}

    # The same seed always gives the same list, which is what makes resuming safe.
    for trial, params in enumerate(ParameterSampler(SPACE, a.trials, random_state=a.seed)):
        if trial in done:
            continue
        params = {k: v.item() if hasattr(v, "item") else v for k, v in params.items()}
        print(f"\ntrial {trial + 1}/{a.trials}: "
                + ", ".join(f"{k}={v:.3g}" for k, v in sorted(params.items())), flush=True)
        optim = {k: params[k] for k in OPTIMISER}
        shape = {k: v for k, v in params.items() if k not in OPTIMISER}
        torch.manual_seed(a.seed)
        model = RainGNN(len(g.features), len(g.names), **shape).to(device)
        start = time.time()
        try:
            loss = fit(model, g, train_t, val_t, device, epochs=a.epochs, samples=a.samples,
                        batch_size=a.batch, patience=a.patience, seed=a.seed, **optim)
        except RuntimeError as exc:         # out of memory or diverged: skip, keep searching
            print(f"  failed: {exc}")
            loss = float("inf")
        rows.append({"trial": trial, "val_loss": loss, **params,
                        "seconds": round(time.time() - start), **setup})
        pd.DataFrame(rows).to_csv(log, index=False)

    table = pd.DataFrame(rows).sort_values("val_loss")
    best = table.iloc[0]
    if best["val_loss"] == float("inf"):
        raise SystemExit("Every trial failed.")
    whole = ("dim", "heads", "lead_dim")
    best = {k: int(best[k]) if k in whole else float(best[k]) for k in SPACE}
    (C.RESULTS_DIR / "best_params.json").write_text(json.dumps(best, indent=2))
    print("\nBest trials:")
    print(table[["trial", "val_loss", *SPACE, "seconds"]].head(5).to_string(index=False))
    print(f"\nSaved {C.RESULTS_DIR / 'best_params.json'}: {best}")