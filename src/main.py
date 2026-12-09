"""Command line interface of the blackjack MLOps pipeline.

Usage from the project root:
    python -m src.main --help
    python -m src.main data
    python -m src.main train --model lightgbm
"""

from pathlib import Path

import typer

from src.data import process_data
from src.train import TrainConfig, train_model

app = typer.Typer(help="Blackjack MLOps pipeline: data processing and training.")


@app.callback()
def cli() -> None:
    """Blackjack MLOps pipeline."""


@app.command()
def data(
    raw_path: Path = typer.Option(
        Path("data/raw/blackjack_simulator.csv"), help="Raw Kaggle CSV."
    ),
    output_dir: Path = typer.Option(
        Path("data/processed"), help="Directory for train/val/test Parquet files."
    ),
    shoe_step: int = typer.Option(50, help="Keep every n-th shoe (50 = 2%)."),
    val_size: float = typer.Option(0.15, help="Fraction of shoes for validation."),
    test_size: float = typer.Option(0.15, help="Fraction of shoes for testing."),
    seed: int = typer.Option(42, help="Random seed of the split."),
) -> None:
    """Sample, clean and split the raw data into Parquet files."""
    process_data(raw_path, output_dir, shoe_step, val_size, test_size, seed)


@app.command()
def train(
    model: str = typer.Option("lightgbm", help="dummy | logreg | lightgbm"),
    feature_set: str = typer.Option("engineered", help="raw | engineered"),
    n_estimators: int = typer.Option(200, help="LightGBM boosting rounds."),
    learning_rate: float = typer.Option(0.1, help="LightGBM learning rate."),
    num_leaves: int = typer.Option(31, help="LightGBM leaves per tree."),
    c: float = typer.Option(1.0, help="Logistic regression inverse regularisation."),
    class_weight: str | None = typer.Option(None, help="Omit or 'balanced'."),
    seed: int = typer.Option(42, help="Random seed."),
    data_dir: Path = typer.Option(Path("data/processed"), help="Processed data."),
    tracking_uri: str = typer.Option(
        "http://127.0.0.1:5000", help="MLflow tracking server URI."
    ),
    experiment_name: str = typer.Option(
        "blackjack_first_action", help="MLflow experiment name."
    ),
    run_name: str | None = typer.Option(None, help="MLflow run name."),
    output_dir: Path = typer.Option(Path("models"), help="Where to save the model."),
    evaluate_test: bool = typer.Option(
        False, help="Also evaluate on the test set (final model only)."
    ),
) -> None:
    """Train a model and track the run in MLflow."""
    config = TrainConfig(
        model_type=model,
        feature_set=feature_set,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        c=c,
        class_weight=class_weight,
        seed=seed,
    )
    train_model(
        config,
        data_dir,
        tracking_uri,
        experiment_name,
        run_name,
        output_dir,
        evaluate_test,
    )


if __name__ == "__main__":
    app()
