"""
Answers "if it is raining in city A now, how likely is rain in city B soon?" by counting.

    python -m ml.src.analysis.city_links      # writes results/city_links.csv

Two rules keep the answer fair:
  1. Only hours when B is still dry are counted, so rain that already started in B cannot fake a link.
  2. `lift` divides by what is normal for that month and hour. Two cities that are both wet every
     January afternoon are not connected, they just share a season. lift 1 = no link.

Uses the training years only.
"""
import numpy as np
import pandas as pd

from ml.src.config import CONFIG
from ml.src.util.graph import city_geometry, load_cities

HOURS_LATER = (1, 3, 6, 12, 24)
MIN_CASES = 100      # skip a pair of cities with fewer examples than this


def usual_rain_chance(month_hour: np.ndarray, rains_later: np.ndarray) -> np.ndarray:
    """Normal chance of rain for every month-hour number."""
    size = month_hour.max() + 1
    n_hours = np.bincount(month_hour, minlength=size)
    n_rainy = np.bincount(month_hour, weights=rains_later, minlength=size)
    return n_rainy / np.maximum(n_hours, 1)


def links_into_city(receiver: int, city_names: list[str], distance_km: np.ndarray, rain_now: np.ndarray,
                    rain_later: np.ndarray, month_hour: np.ndarray) -> list[dict]:
    """One row for every other city that may send its rain to `receiver`."""
    # 1. Keep only the hours when the receiver is still dry
    still_dry = (rain_now[:, receiver] == 0) & ~np.isnan(rain_later[:, receiver])
    senders_now = rain_now[still_dry]
    rains_later = rain_later[still_dry, receiver]
    month_hour = month_hour[still_dry]
    usual = usual_rain_chance(month_hour, rains_later)

    # 2. Compare the hours with and without rain in every other city
    rows = []
    for sender, sender_name in enumerate(city_names):
        sender_rains = senders_now[:, sender] == 1
        sender_dry = senders_now[:, sender] == 0
        if sender == receiver or sender_rains.sum() < MIN_CASES:
            continue

        chance = rains_later[sender_rains].mean()
        usual_chance = usual[month_hour[sender_rains]].mean()
        rows.append({
            "from": sender_name,
            "to": city_names[receiver],
            "km": round(distance_km[receiver, sender]),
            "cases": int(sender_rains.sum()),
            "p_rain_if_raining": chance,
            "p_rain_if_dry": rains_later[sender_dry].mean(),
            "p_usual_month_hour": usual_chance,
            "lift": chance / max(usual_chance, 1e-6),
        })
    return rows


def find_city_links() -> pd.DataFrame:
    """All pairs of cities for every number of hours later."""
    city_names, times, weather = load_cities()
    distance_km, _ = city_geometry(city_names)

    # 1. Training years only. 1 = rain, 0 = dry, NaN = unknown
    is_train = times < CONFIG["TRAIN_END"]
    times, rain = times[is_train], weather["precipitation"][is_train]
    is_raining = np.where(np.isnan(rain), np.nan, rain >= CONFIG["RAIN_EDGES_MM"][0])
    month_hour = times.month.to_numpy() * 24 + times.hour.to_numpy()

    # 2. Compare "now" with "a few hours later"
    rows = []
    for hours in HOURS_LATER:
        for receiver in range(len(city_names)):
            links = links_into_city(receiver, city_names, distance_km, rain_now=is_raining[:-hours],
                                    rain_later=is_raining[hours:], month_hour=month_hour[:-hours])
            rows.extend({**link, "hours_later": hours} for link in links)

    columns = ["from", "to", "hours_later", "km", "cases", "p_rain_if_raining", "p_rain_if_dry",
               "p_usual_month_hour", "lift"]
    return pd.DataFrame(rows, columns=columns)


def main():
    links = find_city_links()
    CONFIG["RESULT_DIR"].mkdir(exist_ok=True)
    links.round(4).to_csv(CONFIG["RESULT_DIR"] / "city_links.csv", index=False)

    target = CONFIG["TARGET_CITY"]
    into_target = links[(links["to"] == target) & (links["hours_later"] == 3)]
    into_target = into_target.sort_values("lift", ascending=False).drop(columns=["to", "hours_later"])
    print(f"\nChance of rain in {target} 3 h later, while it is still dry there:")
    print(into_target.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
