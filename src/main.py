"""Command line interface of the blackjack MLOps pipeline.

Usage from the project root:
    python -m src.main --help
    python -m src.main data
"""

from pathlib import Path

import typer

from src.data import process_data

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


if __name__ == "__main__":
    app()