"""
What does the weather data look like? Uses the training years only.

    python -m ml.src.analysis.data_report      # charts in results/figures/data/
"""
import numpy as np
import pandas as pd

from ml.src.config import CONFIG
from ml.src.plots import data_plots
from ml.src.util.console import print_section, print_settings, print_table
from ml.src.util.graph import RainGraph


def split_table(graph: RainGraph) -> pd.DataFrame:
    """Size and rain of the three periods. Very different numbers would make the test unfair."""
    rows = []
    for name in ("train", "val", "test"):
        forecast_times = graph.split(name)
        labels = graph.labels[forecast_times].numpy()
        rows.append({
            "period": name,
            "from": f"{graph.times[forecast_times[0]]:%Y-%m-%d}",
            "to": f"{graph.times[forecast_times[-1]]:%Y-%m-%d}",
            "forecasts": len(forecast_times),
            **{f"{class_name}_%": 100 * (labels == number).mean()
               for number, class_name in enumerate(CONFIG["CLASS_NAMES"])},
        })
    return pd.DataFrame(rows)


def class_share_table(graph: RainGraph, hours: np.ndarray) -> pd.DataFrame:
    """Percentage of the hours in every rain class, per city."""
    labels = graph.labels[hours].numpy()
    shares = {
        class_name: 100 * (labels == number).mean(axis=0)
        for number, class_name in enumerate(CONFIG["CLASS_NAMES"])
    }
    return pd.DataFrame({"city": graph.city_names, **shares})


def rain_calendar(graph: RainGraph, hours: np.ndarray) -> pd.DataFrame:
    """Chance of rain in the target city for every month (rows) and local hour (columns)."""
    local_times = graph.times[hours] + pd.Timedelta(hours=7)
    is_rain = pd.Series(graph.labels[hours, graph.target_index].numpy() > 0)
    return is_rain.groupby([local_times.month, local_times.hour]).mean().unstack()


def target_features(graph: RainGraph, hours: np.ndarray) -> pd.DataFrame:
    """The inputs of the target city in their real units (rain as log(1 + mm))."""
    city = graph.target_index
    values = graph.inputs[hours, city].numpy() * graph.std[city] + graph.mean[city]
    return pd.DataFrame(values, columns=graph.feature_names)


def main():
    graph = RainGraph()
    hours = graph.split("train")
    folder = CONFIG["FIGURE_DIR"] / "data"

    print_section("DATA")
    print_settings({
        "source": CONFIG["DATA_SOURCE"],
        "hours": f"{len(graph.times):,} ({graph.times[0]:%Y-%m-%d} to {graph.times[-1]:%Y-%m-%d})",
        "cities": len(graph.city_names),
        "variables": ", ".join(graph.feature_names),
        "hours with a missing value": int(graph.is_broken.sum()),
    })
    print_table(split_table(graph), title="The three periods", decimals=2)
    class_shares = class_share_table(graph, hours)
    print_table(class_shares.sort_values("no_rain"), title="% of hours per rain class, wettest city first", decimals=2)

    print_section("CHARTS")
    features = target_features(graph, hours)
    is_rain = pd.DataFrame(graph.labels[hours].numpy() > 0, columns=graph.city_names)
    data_plots.plot_class_distribution(class_shares, folder)
    data_plots.plot_rain_calendar(rain_calendar(graph, hours), graph.target_city, folder)
    data_plots.plot_feature_distributions(features, graph.target_city, folder)
    data_plots.plot_feature_correlation(features, graph.target_city, folder)
    data_plots.plot_city_rain_correlation(is_rain.astype(float).corr(), folder)


if __name__ == "__main__":
    main()
