"""CLI integration test: data preparation and training end to end."""

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from src.main import app

runner = CliRunner()


def write_synthetic_raw_csv(path: Path) -> None:
    """Write an artificial raw CSV (10 shoes, 2 kinds of hands) in Kaggle format."""
    rows = [
        {
            "shoe_id": shoe,
            "cards_remaining": 400 - hand * 5,
            "dealer_up": 6 if hand % 2 == 0 else 10,
            "initial_hand": "[10, 10]" if hand % 2 == 0 else "[2, 3]",
            "actions_taken": "[['S']]" if hand % 2 == 0 else "[['H', 'S']]",
            "run_count": 0,
            "true_count": 0,
            "win": 1.0 if hand % 2 == 0 else -1.0,
        }
        for shoe in range(10)
        for hand in range(6)
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_cli_data_then_train(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``data`` writes the three splits, ``train`` saves a model and an MLflow run."""
    monkeypatch.chdir(tmp_path)  # keep MLflow and model files inside tmp_path
    raw_csv = tmp_path / "raw.csv"
    write_synthetic_raw_csv(raw_csv)
    processed = tmp_path / "processed"

    result = runner.invoke(
        app,
        [
            "data",
            "--raw-path",
            str(raw_csv),
            "--output-dir",
            str(processed),
            "--shoe-step",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    for name in ("train", "val", "test"):
        assert (processed / f"{name}.parquet").exists()

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    result = runner.invoke(
        app,
        [
            "train",
            "--model",
            "dummy",
            "--data-dir",
            str(processed),
            "--tracking-uri",
            tracking_uri,
            "--output-dir",
            str(tmp_path / "models"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "models" / "model.joblib").exists()
