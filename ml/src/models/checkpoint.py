"""Save a trained model together with everything needed to use it again."""
from pathlib import Path

import torch

from ml.src.config import CONFIG
from ml.src.models.gnn import RainGNN


def checkpoint_path(use_graph: bool = True, seed: int = CONFIG["SEED"]) -> Path:
    """Where a trained model is saved, for example results/gnn_seed42.pt"""
    return CONFIG["RESULT_DIR"] / f"{'gnn' if use_graph else 'nograph'}_seed{seed}.pt"


def save_checkpoint(path: Path, model: RainGNN, info: dict):
    """`info` needs at least: model_params, city_names, feature_names, mean, std."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**info, "use_graph": model.use_graph, "state_dict": model.state_dict()}, path)


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[RainGNN, dict]:
    """Rebuild the model from its saved settings, then load the weights."""
    # weights_only=False because the file also holds numpy arrays. Only open files you trust.
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    model = RainGNN(
        n_features=len(checkpoint["feature_names"]),
        n_cities=len(checkpoint["city_names"]),
        use_graph=checkpoint["use_graph"],
        **checkpoint["model_params"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint
