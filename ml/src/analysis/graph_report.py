"""
What does the graph look like, and how does the trained model use it?

    python -m ml.src.analysis.graph_report      # charts in results/figures/graph/

The structure is always shown. Attention and influence need a trained model (see --checkpoint).
"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from ml.src.config import CONFIG
from ml.src.models.checkpoint import checkpoint_path
from ml.src.models.summary import count_parameters, layer_table
from ml.src.plots import graph_plots
from ml.src.training.gnn_test import load_model_and_data
from ml.src.training.gnn_train import get_device
from ml.src.training.metrics import average_attention, city_influence, variable_influence
from ml.src.util.console import print_section, print_settings, print_table
from ml.src.util.graph import RainGraph, edge_features

NEAR_KM = 300
WIND_MONTHS = {"January": 1, "July": 7}      # the wet west monsoon and the dry east monsoon


def average_wind_edges(graph: RainGraph, month: int) -> pd.DataFrame:
    """Edge feature 2 for the average wind of one month [to, from]."""
    wind = torch.nanmean(graph.wind[graph.times.month == month], dim=0, keepdim=True)
    edges = edge_features(wind, graph.closeness, graph.direction)
    return pd.DataFrame(edges[0, :, :, 1].numpy(), index=graph.city_names, columns=graph.city_names)


def report_structure(graph: RainGraph, folder: Path):
    """Nodes, edges and edge features. Needs no trained model."""
    n_cities = len(graph.city_names)
    closeness = pd.DataFrame(graph.closeness.numpy(), index=graph.city_names, columns=graph.city_names)
    distance_km = pd.DataFrame(graph.distance_km, index=graph.city_names, columns=graph.city_names)

    print_section("GRAPH STRUCTURE")
    print_settings({
        "nodes": f"{n_cities} cities",
        "edges": f"{n_cities * (n_cities - 1)} = every city to every other city, in both directions, no self-loops",
        "node features": f"{CONFIG['LOOKBACK']} hours x {len(graph.feature_names)} variables",
        "variables": ", ".join(graph.feature_names),
        "edge feature 1": "closeness = exp(-distance / 300 km), never changes",
        "edge feature 2": "wind from the sender towards the receiver, changes every hour",
        "edge feature 3": "closeness x wind, strong only for a near city upwind",
        "edge weights": "attention, calculated again for every forecast",
    })

    neighbours = pd.DataFrame({"km": distance_km.loc[graph.target_city], "closeness": closeness.loc[graph.target_city]})
    neighbours = neighbours.sort_values("km").rename_axis("city").reset_index()
    print_table(neighbours.iloc[1:9], title=f"Nearest neighbours of {graph.target_city}", decimals=2)

    sample_hours = graph.split("train")[::97]
    edges = edge_features(graph.wind[sample_hours], graph.closeness, graph.direction)
    not_itself = ~torch.eye(n_cities, dtype=torch.bool)

    print()
    graph_plots.plot_city_map(closeness, distance_km, folder)
    graph_plots.plot_closeness_heatmap(closeness, folder)
    graph_plots.plot_wind_heatmaps({name: average_wind_edges(graph, month) for name, month in WIND_MONTHS.items()},
                                   folder)
    graph_plots.plot_edge_distributions(distance_km, edges[:, not_itself, 1].flatten().numpy(), NEAR_KM, folder)


def report_model(path: Path, device: str, folder: Path):
    """Layers, attention and influence of a trained model."""
    model, graph, _ = load_model_and_data(path, device)
    forecast_times = graph.split("test")[::4 * CONFIG["EVAL_STEP"]]

    print_section(f"MODEL: {path.name}")
    print_table(layer_table(model), title=f"{count_parameters(model):,} weights", decimals=1)

    print_section("HOW THE MODEL USES THE GRAPH")
    attention = average_attention(model, graph, forecast_times, device)
    listens_to = attention.loc[graph.target_city].sort_values(ascending=False)
    print(f"{graph.target_city} listens most to: "
          + ", ".join(f"{city} {100 * share:.0f}%" for city, share in listens_to.head(5).items()))
    print("High attention does not prove that a city helps. The influence below is the better test.")

    cities = city_influence(model, graph, forecast_times, device)
    variables = variable_influence(model, graph, forecast_times, device)
    print_table(cities.head(8), title=f"{graph.target_city} forecast, 1-12 h ahead: most useful cities", decimals=2)
    print_table(variables, title="All cities, 1-12 h ahead: most useful variables", decimals=2)

    print()
    graph_plots.plot_attention_heatmap(attention, folder)
    graph_plots.plot_influence(cities, "city", f"Which cities does the {graph.target_city} forecast need?",
                               "city_influence.png", folder)
    graph_plots.plot_influence(variables, "variable", "Which variables does the model need? (all cities)",
                               "variable_influence.png", folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=checkpoint_path())
    args = parser.parse_args()
    folder = CONFIG["FIGURE_DIR"] / "graph"

    report_structure(RainGraph(), folder)
    if args.checkpoint.exists():
        report_model(args.checkpoint, get_device(), folder)
    else:
        print(f"\n{args.checkpoint} not found: train a model first to see the attention and influence charts.")


if __name__ == "__main__":
    main()
