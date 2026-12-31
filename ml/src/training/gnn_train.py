"""Train and test the rain GNN.

    python train_gnn.py                 # with the city graph
    python train_gnn.py --no-graph      # same network, every city on its own

Run both. The difference between them is what connecting the cities is really worth.
Writes results/<run>_metrics.csv, results/<run>.pt and (graph only) results/<run>_influence.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import json
from sklearn.metrics import average_precision_score
from torch.nn import functional as F
from tqdm.auto import tqdm

import ml.src.config as C
from ml.src.models.gnn import RainGNN
from ml.src.util.graph import RainGraph

BUCKETS = ((1, 3), (4, 12), (13, 24), (25, 48))
EVAL_STEP = 8 # val/test: one forecast every 5 h (cycles through the clock)


def batch(g, t, device, shuffle_city=None):
    """Inputs for issue times t (np.array). Nothing after t is read except the calendar."""
    t = torch.as_tensor(t)
    past = t[:, None] + torch.arange(-C.LOOKBACK + 1, 1)
    future = t[:, None] + torch.arange(1, C.MAX_HORIZON + 1)
    x, edge = g.x[past], g.edges(t)
    if shuffle_city is not None:        # give one city another day's weather
        perm = torch.randperm(len(t))
        x[:, :, shuffle_city] = x[perm][:, :, shuffle_city]
        edge[:, :, shuffle_city] = edge[perm][:, :, shuffle_city]
    return [v.to(device) for v in (x, g.cal[past], g.cal[future], edge)], g.y[future].transpose(1, 2)


@torch.no_grad()
def predict(model, g, times, device, city=None, shuffle_city=None, desc=None):
    """desc: text for a progress bar; leave it out for no bar."""
    model.eval()
    out = []
    chunks = np.array_split(times, max(1, len(times) // 256))
    for t in tqdm(chunks, desc=desc, leave=False, disable=True if desc is None else None):
        inputs, _ = batch(g, t, device, shuffle_city)
        p = model(*inputs)[0].softmax(-1).cpu()
        out.append(p if city is None else p[:, city])
    return torch.cat(out).numpy()


def truth(g, times):
    return g.y[torch.as_tensor(times)[:, None] + torch.arange(1, C.MAX_HORIZON + 1)
               ].transpose(1, 2).numpy() # [T, N, H]


def climatology(g, train_t, times):
    """Usual class mix per city for that month and hour: the score any model has to beat."""
    slot = (g.times.month * 24 + g.times.hour).to_numpy()
    use = np.arange(train_t[-1])
    table = np.full((400, len(g.names), 4), 0.25)
    y = g.y.numpy()
    ok = ~g.bad[use]
    for n in range(len(g.names)):
        np.add.at(table, (slot[use[ok]], n, y[use[ok], n]), 1)
    table /= table.sum(-1, keepdims=True)
    future = times[:, None] + np.arange(1, C.MAX_HORIZON + 1)
    return table[slot[future]].transpose(0, 2, 1, 3) # [T, N, H, 4]


def report(g, p, clim, y):
    rows = []
    for scope, sel in ((C.TARGET_CITY, [g.target]), ("all cities", range(len(g.names)))):
        sel = list(sel)
        for lo, hi in BUCKETS:
            s = slice(lo - 1, hi)
            pp, cc, yy = p[:, sel, s], clim[:, sel, s], y[:, sel, s]
            rain = yy > 0
            brier = ((1 - pp[..., 0] - rain) ** 2).mean()
            usual = ((1 - cc[..., 0] - rain) ** 2).mean()
            heavy = yy >= 2
            rows.append({"scope": scope, "hours_ahead": f"{lo}-{hi}",
                         "rain_skill": 1 - brier / usual,
                         "rain_AP": average_precision_score(rain.ravel(), 1 - pp[..., 0].ravel()),
                         "medium_high_AP": average_precision_score(
                             heavy.ravel(), pp[..., 2:].sum(-1).ravel()) if heavy.any() else np.nan,
                         "medium_high_AP_usual": average_precision_score(
                             heavy.ravel(), cc[..., 2:].sum(-1).ravel()) if heavy.any() else np.nan})
    return pd.DataFrame(rows)


def influence(model, g, times, device):
    """How much worse the target city's 1-12 h rain forecast gets when one city's data is
    replaced with another day's. More trustworthy than reading attention weights."""
    rain = truth(g, times)[:, g.target, :12] > 0

    def brier(shuffle=None):
        p = predict(model, g, times, device, g.target, shuffle)[:, :12, 0]
        return ((1 - p - rain) ** 2).mean()

    base = brier()
    rows = [(n, round(g.dist[g.target, i]), 100 * (brier(i) / base - 1))
            for i, n in enumerate(tqdm(g.names, desc="city influence", leave=False, disable=None))]
    return pd.DataFrame(rows, columns=["city", "km", "error_increase_%"]
                        ).sort_values("error_increase_%", ascending=False)


def linear_warmup(opt, warmup_frac, total_steps):
    """Learning rate climbs from 0 to lr, then falls in a straight line back to 0.
    warmup_frac = 0 switches the schedule off (constant learning rate)."""
    if not warmup_frac:
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    warm = max(1, round(warmup_frac * total_steps))
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda step: step / warm if step < warm
                                             else max(0.0, (total_steps - step) / max(1, total_steps - warm)))


def fit(model, g, train_t, val_t, device, *, epochs, samples, batch_size, lr, weight_decay,
        patience, seed, warmup_frac=0.0):
    """Train with early stopping. Leaves the best weights in `model`.
    Returns (best val loss, val loss of the last epoch)."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=weight_decay)
    steps_per_epoch = -(-min(samples, len(train_t)) // batch_size)      # rounded up
    schedule = linear_warmup(opt, warmup_frac, epochs * steps_per_epoch)
    val_y = torch.tensor(truth(g, val_t)).flatten()
    best, best_state, waited, start = np.inf, None, 0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        chosen = rng.choice(train_t, min(samples, len(train_t)), replace=False)

        bar = tqdm(range(0, len(chosen), batch_size), desc=f"epoch {epoch}/{epochs}", unit="batch", leave=False, disable=None)
        for i in bar:
            inputs, y = batch(g, chosen[i:i + batch_size], device)
            loss = F.cross_entropy(model(*inputs)[0].flatten(0, 2), y.to(device).flatten())

            opt.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            opt.step()
            schedule.step()
            bar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{schedule.get_last_lr()[0]:.1e}")

        prob = torch.tensor(predict(model, g, val_t, device, desc="validating"))
        val = F.nll_loss(prob.clamp_min(1e-7).log().flatten(0, 2), val_y).item()
        tqdm.write(f"epoch {epoch:2d}  val loss {val:.4f}  {time.time() - start:.0f}s")

        if val < best:
            best, waited = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited == patience:
                break
    if best_state is None:
        raise RuntimeError("Validation loss was never a number; try a lower learning rate")
    model.load_state_dict(best_state)
    return best, val



if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--samples", type=int, default=12_000, help="issue times per epoch")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--params", help="best_params.json from tune.py; overrides --lr/--weight-decay")
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup-frac", type=float, default=0.0,
                   help="share of training spent warming up, e.g. 0.1; 0 = constant lr")

    a = p.parse_args()
    params = {"lr": a.lr, "weight_decay": a.weight_decay, "warmup_frac": a.warmup_frac, "epochs": a.epochs, "patience": a.patience}

    if a.params:
        with open(a.params) as f:
            params.update(json.load(f))
    optim = {k: params.pop(k) for k in ("lr", "weight_decay", "warmup_frac", "epochs", "patience")}     # the rest go to the model


    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    run = f"{'nograph' if a.no_graph else 'gnn'}_seed{a.seed}"

    g = RainGraph()
    train_t, val_t, test_t = g.split("train"), g.split("val")[::EVAL_STEP], g.split("test")[::EVAL_STEP]

    print(f"{run} on {device}: {len(g.names)} cities, {len(g.features)} variables, {len(train_t):,} training issue times")
    heavy = (g.y[:train_t[-1]] == 3).sum(0)
    print(f"'high' training hours: {C.TARGET_CITY} {heavy[g.target]}, all cities {heavy.sum()}")

    model = RainGNN(len(g.features), len(g.names), use_graph=not a.no_graph, **params).to(device)
    fit(model, g, train_t, val_t, device, samples=a.samples, batch_size=a.batch, seed=a.seed, **optim)
    
    C.RESULTS_DIR.mkdir(exist_ok=True)

    torch.save({"state": model.state_dict(), "cities": g.names, "features": g.features,
                "mean": g.mean, "std": g.std, "use_graph": not a.no_graph, "model_params": params},
                C.RESULTS_DIR / f"{run}.pt")
    
    table = report(g, predict(model, g, test_t, device, desc="testing"), climatology(g, train_t, test_t), truth(g, test_t))
    table.to_csv(C.RESULTS_DIR / f"{run}_metrics.csv", index=False)
    
    print("\nTest period. rain_skill: 0 = no better than the usual chance for that month/hour")
    print(table.round(3).to_string(index=False))

    if not a.no_graph:
        inf = influence(model, g, test_t[::4], device)
        inf.to_csv(C.RESULTS_DIR / f"{run}_influence.csv", index=False)
        print(f"\nCities the {C.TARGET_CITY} forecast relies on (1-12 h ahead):")
        print(inf.head(10).round(2).to_string(index=False))