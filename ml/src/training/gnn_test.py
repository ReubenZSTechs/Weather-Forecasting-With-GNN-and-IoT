"""
Test a trained rain GNN on the test period (VAL_END in config.py onward).

    python -m ml.src.training.gnn_test
    python -m ml.src.training.gnn_test --checkpoint results/gnn_seed1.pt --city Bogor

Prints these tables, saves them next to the checkpoint, and draws them in results/figures/<run>/test_<city>/:
  1. skill       : is the model better than the usual rain chance for that month and hour?
  2. city_skill  : in which cities does the forecast work?
  3. confusion   : which classes does the model mix up?
  4. alerts      : when the app warns about rain, how often is it right, and what does it miss?
  5. calibration : when the model says 70%, does it rain about 70% of the time?
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ml.src.config import CONFIG
from ml.src.models.checkpoint import checkpoint_path, load_checkpoint
from ml.src.models.gnn import RainGNN
from ml.src.plots import test_plots
from ml.src.training.gnn_train import get_device
from ml.src.training.metrics import (
    alert_table,
    calibration_table,
    city_skill_table,
    climatology,
    compute_metrics,
    confusion_table,
    hourly_skill_table,
    predict_probabilities,
    skill_table,
)
from ml.src.util.console import print_section, print_settings, print_table
from ml.src.util.graph import RainGraph

EXAMPLE_DAYS = 14


def load_model_and_data(path: Path, device: str) -> tuple[RainGNN, RainGraph, dict]:
    """Load a checkpoint, and the data scaled exactly as it was during training."""
    if not path.exists():
        raise SystemExit(f"{path} not found. Train a model first.")

    model, checkpoint = load_checkpoint(path, device=device)
    graph = RainGraph()

    if graph.city_names != checkpoint["city_names"] or graph.feature_names != checkpoint["feature_names"]:
        raise SystemExit("The downloaded data has other cities or variables than this model was trained on. "
                         "Check DATA_SOURCE in config.py, or train a new model.")

    graph.use_scaling(checkpoint["mean"], checkpoint["std"])
    return model, graph, checkpoint


def example_forecast(graph: RainGraph, test_times: np.ndarray, probabilities: np.ndarray,
                     usual: np.ndarray) -> pd.DataFrame:
    """
    The start of the test period for the target city. A new forecast starts every EVAL_STEP hours,
    so the first EVAL_STEP hours of each forecast together make one line without gaps.
    """
    step, city = CONFIG["EVAL_STEP"], graph.target_index
    n_forecasts = EXAMPLE_DAYS * 24 // step
    hours = (test_times[:n_forecasts, None] + np.arange(1, step + 1)).ravel()

    # The rain input is scaled log(1 + mm), so calculate back to mm
    column = graph.feature_names.index("precipitation")
    rain_log_scale = graph.inputs[hours, city, column].numpy() * graph.std[city, column] + graph.mean[city, column]

    return pd.DataFrame({
        "time": graph.times[hours],
        "rain_chance": 1 - probabilities[:n_forecasts, city, :step, 0].ravel(),
        "usual_chance": 1 - usual[:n_forecasts, city, :step, 0].ravel(),
        "rain_mm": np.expm1(rain_log_scale),
    })


def draw_charts(graph: RainGraph, tables: dict[str, pd.DataFrame], probabilities: np.ndarray, usual: np.ndarray,
                labels: np.ndarray, test_times: np.ndarray, folder: Path):
    """One chart per question."""
    city = graph.target_city
    test_plots.plot_skill_by_hour(hourly_skill_table(graph, probabilities, usual, labels), city, folder)
    test_plots.plot_skill_heatmap(tables["city_skill"], folder)
    test_plots.plot_confusion_matrix(tables["confusion"].set_index("really"), folder)
    test_plots.plot_alerts(tables["alerts"], city, folder)
    test_plots.plot_precision_recall(probabilities, labels, folder)
    test_plots.plot_calibration(tables["calibration"], folder)
    test_plots.plot_example_forecast(example_forecast(graph, test_times, probabilities, usual), city, folder)


def testing(model: RainGNN, graph: RainGraph, cutoffs: dict, device: str, folder: Path) -> dict[str, pd.DataFrame]:
    """Final evaluation of the model. Draws the charts and returns the tables."""
    # 1. Predictions, the usual rain chance to compare with, and the truth
    test_times = graph.split("test")[::CONFIG["EVAL_STEP"]]
    probabilities = predict_probabilities(model, graph, test_times, device, description="testing")
    usual = climatology(graph, graph.split("train"), test_times)
    labels = graph.true_classes(test_times)

    print_settings({
        "test period": f"{graph.times[test_times[0]]:%Y-%m-%d} to {graph.times[test_times[-1]]:%Y-%m-%d}",
        "forecasts": f"{len(test_times):,} (one every {CONFIG['EVAL_STEP']} hours)",
        "hours judged": f"{labels.size:,} (forecasts x cities x 48 hours)",
    })

    # 2. Scores over everything, next to the scores of the usual rain chance
    overall = pd.DataFrame([
        {"forecast": "model", **compute_metrics(probabilities, labels)},
        {"forecast": "usual rain chance", **compute_metrics(usual, labels)},
    ])

    # 3. One table per question
    tables = {
        "overall": overall,
        "skill": skill_table(graph, probabilities, usual, labels),
        "city_skill": city_skill_table(graph, probabilities, usual, labels),
        "confusion": confusion_table(probabilities, labels).rename_axis("really").reset_index(),
        "alerts": alert_table(graph, cutoffs, probabilities, labels),
        "calibration": calibration_table(probabilities, labels),
    }

    draw_charts(graph, tables, probabilities, usual, labels, test_times, folder)
    return tables


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=checkpoint_path())
    parser.add_argument("--city", default=CONFIG["TARGET_CITY"])
    return parser.parse_args()


def main():
    args = parse_arguments()
    device = get_device()
    run_name, city_name = args.checkpoint.stem, args.city.replace(" ", "_")

    model, graph, checkpoint = load_model_and_data(args.checkpoint, device)
    graph.set_target(args.city)

    print_section(f"TESTING {run_name}")
    tables = testing(model, graph, cutoffs=checkpoint["warning_cutoffs"], device=device,
                     folder=CONFIG["FIGURE_DIR"] / run_name / f"test_{city_name}")

    titles = {
        "overall": "Overall, all cities and hours (accuracy looks high because most hours are dry)",
        "skill": "Skill (rain_skill: 0 = no better than the usual chance, 1 = perfect)",
        "city_skill": "Rain skill per city and hours ahead",
        "confusion": "Confusion matrix in hours (columns = most likely class)",
        "alerts": f"Rain warnings for {args.city}",
        "calibration": "Calibration, all cities (the two middle columns should match)",
    }
    print_section("RESULTS")
    for name, table in tables.items():
        table.to_csv(args.checkpoint.with_name(f"{run_name}_{city_name}_{name}.csv"), index=False)
        print_table(table, title=titles[name])
    print(f"\n{len(tables)} tables saved in {args.checkpoint.parent}/")


if __name__ == "__main__":
    main()
