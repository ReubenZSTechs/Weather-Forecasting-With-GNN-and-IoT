"""Test a trained rain GNN on the test period (VAL_END in config.py onward).

    python -m rain_gnn.training.gnn_test
    python -m rain_gnn.training.gnn_test --checkpoint results/gnn_seed1.pt --city Bogor

Prints three things, and saves them next to the checkpoint:
  1. skill      - is it better than the usual rain chance for that month and hour?
  2. alerts     - if the app warns about rain, how often is it right, and what does it miss?
  3. calibration- when it says 70%, does it rain about 70% of the time?
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve

from ml.src import config as C
from ml.src.util.graph import RainGraph
from ml.src.models.gnn import RainGNN
from ml.src.training.gnn_train import BUCKETS, EVAL_STEP, climatology, predict, report, truth

LEVELS = {"any rain": 1, "medium or high": 2, "high": 3}


def load(path, device):
    """Rebuild the model from its checkpoint, with the data scaled exactly as in training."""
    # weights_only=False because the file also holds numpy arrays. Only open files you trust.
    ck = torch.load(path, map_location=device, weights_only=False)
    g = RainGraph()
    if g.names != ck["cities"] or g.features != ck["features"]:
        raise SystemExit("The downloaded data has different cities or variables from the ones this "
                         "model was trained on. Retrain, or restore the original data.")
    g.x = torch.tensor(((g.x.numpy() * g.std + g.mean) - ck["mean"]) / ck["std"],
                       dtype=torch.float32)
    model = RainGNN(len(g.features), len(g.names), use_graph=ck["use_graph"],
                    **ck.get("model_params", {})).to(device)
    model.load_state_dict(ck["state"])
    return model, g


def best_threshold(event, prob):
    """The probability cut-off with the best F1 score."""
    precision, recall, cut = precision_recall_curve(event, prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return cut[f1[:-1].argmax()]


def alerts(g, p_val, y_val, p_test, y_test):
    """Cut-offs are chosen on validation data (all cities), then judged on the test period."""
    rows = []
    for level, k in LEVELS.items():
        for lo, hi in BUCKETS:
            s = slice(lo - 1, hi)
            event_val = y_val[:, :, s] >= k
            if not event_val.any():
                continue
            cut = best_threshold(event_val.ravel(), p_val[:, :, s, k:].sum(-1).ravel())
            event = y_test[:, g.target, s] >= k
            warned = p_test[:, g.target, s, k:].sum(-1) >= cut
            hits = (event & warned).sum()
            rows.append({"level": level, "hours_ahead": f"{lo}-{hi}", "warn_above": cut,
                         "events": int(event.sum()),
                         "right_when_warned": hits / warned.sum() if warned.any() else np.nan,
                         "events_caught": hits / event.sum() if event.any() else np.nan})
    return pd.DataFrame(rows)


def calibration(p_test, y_test):
    """All cities and lead times together."""
    prob, rain = 1 - p_test[..., 0].ravel(), y_test.ravel() > 0
    group = np.minimum((prob * 10).astype(int), 9)
    rows = [{"forecast": f"{b * 10}-{b * 10 + 10}%", "mean_forecast": prob[group == b].mean(),
             "actually_rained": rain[group == b].mean(), "cases": int((group == b).sum())}
            for b in range(10) if (group == b).any()]
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=C.RESULTS_DIR / "gnn_seed0.pt")
    p.add_argument("--city", default=C.TARGET_CITY)
    a = p.parse_args()
    if not a.checkpoint.exists():
        raise SystemExit(f"{a.checkpoint} not found. Train a model first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, g = load(a.checkpoint, device)
    if a.city not in g.names:
        raise SystemExit(f"Unknown city. Choose from: {', '.join(g.names)}")
    C.TARGET_CITY, g.target = a.city, g.names.index(a.city)

    val_t, test_t = g.split("val")[::EVAL_STEP], g.split("test")[::EVAL_STEP]
    print(f"{a.checkpoint} on {device}: {len(test_t):,} forecasts, "
          f"{g.times[test_t[0]]:%Y-%m-%d} to {g.times[test_t[-1]]:%Y-%m-%d}")
    p_val = predict(model, g, val_t, device, desc="validation period")
    p_test = predict(model, g, test_t, device, desc="test period")
    y_val, y_test = truth(g, val_t), truth(g, test_t)

    tables = {
        "skill": report(g, p_test, climatology(g, g.split("train"), test_t), y_test),
        "alerts": alerts(g, p_val, y_val, p_test, y_test),
        "calibration": calibration(p_test, y_test),
    }
    titles = {"skill": "Skill (rain_skill: 0 = no better than the usual chance, 1 = perfect)",
              "alerts": f"Rain warnings for {a.city}",
              "calibration": "Calibration, all cities (the two middle columns should match)"}
    for name, table in tables.items():
        out = a.checkpoint.with_name(f"{a.checkpoint.stem}_{a.city.replace(' ', '_')}_{name}.csv")
        table.to_csv(out, index=False)
        print(f"\n{titles[name]}\n{table.round(3).to_string(index=False)}")
    print(f"\nSaved 3 tables in {a.checkpoint.parent}/")


if __name__ == "__main__":
    main()