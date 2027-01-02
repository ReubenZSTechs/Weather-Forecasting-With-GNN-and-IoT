"""A readable overview of the layers of the model."""
import pandas as pd

from ml.src.models.gnn import RainGNN

LAYER_JOBS = {
    "gru_layer": "reads the last 48 hours of each city",
    "city_embedding": "what is special about each city",
    "graph_layer": "messages between the cities (attention)",
    "norm_layer": "keeps the city summaries on one scale",
    "lead_embedding": "which hour ahead is predicted",
    "mlp_layer": "summary + messages -> 4 rain classes",
}


def count_parameters(model: RainGNN) -> int:
    return sum(weights.numel() for weights in model.parameters())


def layer_table(model: RainGNN) -> pd.DataFrame:
    """One row per layer: its job and its number of weights."""
    total = count_parameters(model)

    rows = []
    for name, layer in model.named_children():
        if name not in LAYER_JOBS:      # dropout has no weights
            continue
        weights = sum(weight.numel() for weight in layer.parameters())
        rows.append({"layer": name, "job": LAYER_JOBS[name], "weights": weights, "share_%": 100 * weights / total})
    return pd.DataFrame(rows)
