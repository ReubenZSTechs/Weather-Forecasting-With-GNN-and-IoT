"""Answers "if it is raining in city A now, how likely is rain in city B soon?" with plain counts.

    python city_links.py            # -> results/city_links.csv, prints links into TARGET_CITY

Only hours when B is still dry are counted, so B's own ongoing rain cannot fake a link.
`lift` divides by what is normal for that month and hour: two cities that are both wet every
January afternoon are not connected, they just share a season. lift 1 = no link.
Uses training years only.
"""
import numpy as np
import pandas as pd

import ml.src.config as C
from ml.src.util.graph import geometry, load_cities

LAGS = (1, 3, 6, 12, 24)
MIN_CASES = 100


def main():
    names, times, data = load_cities()
    keep = times < C.TRAIN_END
    rain, times = data["precipitation"][keep], times[keep]
    wet = np.where(np.isnan(rain), np.nan, rain >= C.RAIN_EDGES_MM[0])
    slot = times.month.to_numpy() * 24 + times.hour.to_numpy()
    dist, *_ = geometry(names)

    rows = []
    for lag in LAGS:
        now, later, s = wet[:-lag], wet[lag:], slot[:-lag]
        for b, to in enumerate(names):
            dry = (now[:, b] == 0) & ~np.isnan(later[:, b])
            total = np.bincount(s[dry], minlength=400)
            normal = np.bincount(s[dry], later[dry, b], minlength=400) / np.maximum(total, 1)
            for a, frm in enumerate(names):
                if a == b:
                    continue
                rainy, clear = dry & (now[:, a] == 1), dry & (now[:, a] == 0)
                if rainy.sum() < MIN_CASES:
                    continue
                p, usual = later[rainy, b].mean(), normal[s[rainy]].mean()
                rows.append((frm, to, lag, round(dist[b, a]), int(rainy.sum()), p,
                             later[clear, b].mean(), usual, p / max(usual, 1e-6)))
    links = pd.DataFrame(rows, columns=["from", "to", "hours_later", "km", "cases",
                                        "p_rain_if_raining", "p_rain_if_dry",
                                        "p_usual_month_hour", "lift"])
    C.RESULTS_DIR.mkdir(exist_ok=True)
    links.round(4).to_csv(C.RESULTS_DIR / "city_links.csv", index=False)

    into = links[(links["to"] == C.TARGET_CITY) & (links["hours_later"] == 3)]
    print(f"\nChance of rain in {C.TARGET_CITY} 3 h later, while it is still dry there:")
    print(into.sort_values("lift", ascending=False).drop(columns=["to", "hours_later"])
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
