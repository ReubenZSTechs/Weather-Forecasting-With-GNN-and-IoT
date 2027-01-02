"""The whole path from tuning to testing, on three cities with 90 days of invented weather."""
import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from ml.src.analysis import data_report, graph_report
from ml.src.config import CONFIG
from ml.src.models.checkpoint import checkpoint_path
from ml.src.training import gnn_test, gnn_train, gnn_tune
from ml.src.training.metrics import average_attention, confusion_table, rain_skill, variable_influence
from ml.src.util.graph import RainGraph
from tests.conftest import CITY_NAMES, make_weather

SMALL_PARAMS = {"dim": [8], "heads": [1, 2], "lead_dim": [4], "lr": [0.001, 0.01], "max_epochs": [2], "patience": [2]}


def run(monkeypatch, script, *arguments: str):
    monkeypatch.setattr(sys, "argv", [script.__name__, *arguments])
    script.main()


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A temporary project folder, so the real data and results are never touched."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)                        # faster for a model this small
    monkeypatch.setattr(gnn_tune, "SEARCH_SPACE", SMALL_PARAMS)
    for name, value in {
        "CITY_DIR": tmp_path / "cities", "RESULT_DIR": tmp_path / "results",
        "FIGURE_DIR": tmp_path / "results" / "figures", "TRAIN_END": "2024-03-01", "VAL_END": "2024-03-16",
    }.items():
        monkeypatch.setitem(CONFIG, name, value)

    times, weather = make_weather(n_hours=90 * 24, end=pd.Timestamp("2024-03-30 23:00"))
    rain = np.random.default_rng(1).choice([0, 0, 0, 1, 3, 8], size=(len(times), 3))
    weather["precipitation"] = rain.astype("float32")

    city_dir = tmp_path / "cities" / CONFIG["DATA_SOURCE"]
    city_dir.mkdir(parents=True)
    for number, city in enumerate(CITY_NAMES):
        table = pd.DataFrame({name: values[:, number] for name, values in weather.items()}, index=times)
        table.to_parquet(city_dir / f"{city}.parquet")
    return tmp_path


def test_tune_train_and_test_write_their_tables_and_charts(project, monkeypatch, capsys):
    results, figures = project / "results", project / "results" / "figures"

    run(monkeypatch, gnn_tune, "--trials", "2", "--samples", "64")
    assert len(pd.read_csv(results / "tuning.csv")) == 2
    assert set(json.loads((results / "best_params.json").read_text())) == set(SMALL_PARAMS)
    assert "NEW BEST" in capsys.readouterr().out
    assert len(list((figures / "tuning").glob("*.png"))) == 3

    run(monkeypatch, gnn_train, "--params", str(results / "best_params.json"), "--samples", "64")
    run_name = checkpoint_path().stem
    history = pd.read_csv(results / f"{run_name}_history.csv")
    assert list(history["epoch"]) == [1, 2]
    assert history[["train_loss", "val_loss", "grad_norm"]].gt(0).all(axis=None)
    assert len(list((figures / run_name / "training").glob("*.png"))) == 2

    run(monkeypatch, gnn_test)                      # finds the model of the current SEED by itself
    assert len(list((figures / run_name / "test_Jakarta").glob("*.png"))) == 7

    run(monkeypatch, data_report)
    run(monkeypatch, graph_report)
    assert len(list((figures / "data").glob("*.png"))) == 5
    assert len(list((figures / "graph").glob("*.png"))) == 7


def test_training_works_without_a_result_folder(project, monkeypatch):
    run(monkeypatch, gnn_train, "--samples", "64", "--max-epochs", "1", "--no-graph")
    assert checkpoint_path(use_graph=False).exists()


def test_continuing_a_finished_search_trains_nothing(project, monkeypatch):
    run(monkeypatch, gnn_tune, "--trials", "2", "--samples", "64")
    winner = (project / "results" / "best_params.json").read_text()

    monkeypatch.setattr(gnn_tune, "run_trial", lambda *arguments: pytest.fail("trained again"))
    run(monkeypatch, gnn_tune, "--trials", "2", "--samples", "64")
    assert (project / "results" / "best_params.json").read_text() == winner


def test_attention_and_variable_influence(project, checkpoint_path):
    model, graph, _ = gnn_test.load_model_and_data(checkpoint_path, device="cpu")
    forecast_times = graph.split("test")[::8]

    attention = average_attention(model, graph, forecast_times, device="cpu")
    assert attention.sum(axis=1).to_numpy() == pytest.approx(np.ones(3))
    assert attention.loc["Jakarta", "Jakarta"] == 0
    assert set(variable_influence(model, graph, forecast_times, device="cpu")["variable"]) == set(graph.feature_names)


def test_shuffling_a_variable_changes_only_that_variable(project):
    graph = RainGraph()
    forecast_times = graph.split("test")[:50]
    normal, _ = graph.make_batch(forecast_times, device="cpu")
    shuffled, _ = graph.make_batch(forecast_times, device="cpu", shuffled_variable=1)
    is_same = (normal["weather"] == shuffled["weather"]).flatten(0, 2).all(dim=0)
    assert is_same.tolist() == [True, False] + [True] * 8


def test_skill_and_confusion_of_a_perfect_forecast():
    labels = np.array([[[0, 1, 2, 3]]])
    perfect = np.eye(4)[labels]
    usual = np.full_like(perfect, 0.25)
    assert rain_skill(perfect, usual, labels, axis=(0, 1, 2)) == 1
    assert rain_skill(usual, usual, labels, axis=(0, 1, 2)) == 0
    assert (confusion_table(perfect, labels).to_numpy() == np.eye(4)).all()
