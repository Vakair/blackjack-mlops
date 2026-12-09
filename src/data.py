"""Data processing pipeline: shoe sampling, feature extraction and splitting.

Run from the project root:
    python -m src.main data
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import get_logger
from src.validation import validate_processed

logger = get_logger("data_pipeline")

# Only the columns known before the player's first decision, plus the target
# source (actions_taken) and the result (win, kept for evaluation only).
RAW_COLUMNS = [
    "shoe_id",
    "cards_remaining",
    "dealer_up",
    "initial_hand",
    "actions_taken",
    "run_count",
    "true_count",
    "win",
]
OUTPUT_COLUMNS = [
    "shoe_id",
    "dealer_up",
    "card1",
    "card2",
    "player_total",
    "is_soft",
    "is_pair",
    "true_count",
    "run_count",
    "cards_remaining",
    "first_action",
    "win",
]
SPLIT_NAMES = ("train", "val", "test")


def sample_shoes(
    raw_path: Path, shoe_step: int, chunk_size: int = 1_000_000
) -> pd.DataFrame:
    """Keep every ``shoe_step``-th shoe of the raw CSV, reading it in chunks.

    Whole shoes are kept, so no shoe is cut in half, and the same
    ``shoe_step`` always gives the same sample.

    Args:
        raw_path: Path to the raw Kaggle CSV.
        shoe_step: Keep shoes whose ``shoe_id`` is divisible by this number.
        chunk_size: Number of rows read into memory at once.

    Returns:
        All rows of the selected shoes.
    """
    logger.info(f"Sampling every {shoe_step}. shoe from {raw_path}")
    reader = pd.read_csv(raw_path, usecols=RAW_COLUMNS, chunksize=chunk_size)
    kept = [chunk[chunk["shoe_id"] % shoe_step == 0] for chunk in reader]
    sample = pd.concat(kept, ignore_index=True)
    logger.info(
        f"Sampled {len(sample):,} rows from {sample['shoe_id'].nunique():,} shoes"
    )
    return sample


def extract_first_action(actions_taken: pd.Series) -> pd.Series:
    """Return the first real decision (H/S/D/P/R) of each round.

    Insurance decisions (I/N) are skipped by the regex, and rounds without
    any decision (``"[[]]"``) become NaN.

    Args:
        actions_taken: Raw action strings like ``"[['N', 'H', 'S']]"``.

    Returns:
        The first decision letter of each round.
    """
    return actions_taken.str.extract(r"([HSDPR])", expand=False)


def add_hand_features(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the initial hand string and derive simple hand features.

    Args:
        df: Rows with an ``initial_hand`` column like ``"[10, 6]"``.

    Returns:
        A copy of ``df`` with card1, card2, player_total, is_soft and is_pair.

    Raises:
        ValueError: If an initial hand does not contain exactly two cards.
    """
    df = df.copy()
    cards = df["initial_hand"].str.strip("[]").str.split(", ", expand=True)
    if cards.shape[1] != 2:
        raise ValueError(f"Expected 2 initial cards, got {cards.shape[1]}")
    cards = cards.astype(int)
    df["card1"], df["card2"] = cards[0], cards[1]
    # Aces are stored as 11, so A+A sums to 22, but one ace counts as 1
    df["player_total"] = (cards[0] + cards[1]).replace(22, 12)
    df["is_soft"] = (cards[0] == 11) | (cards[1] == 11)
    df["is_pair"] = cards[0] == cards[1]
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model features and the target, and drop rounds without a decision.

    Removed rounds: dealer blackjack (no decision at all) and player
    blackjack (automatic stand, not a real decision).

    Args:
        df: Sampled raw rows.

    Returns:
        Clean rows with the columns listed in ``OUTPUT_COLUMNS``.
    """
    df = add_hand_features(df)
    df["first_action"] = extract_first_action(df["actions_taken"])
    is_player_blackjack = df["player_total"] == 21
    is_decision = df["first_action"].notna() & ~is_player_blackjack
    logger.info(f"Removed {(~is_decision).sum():,} rounds without a real decision")
    return df.loc[is_decision, OUTPUT_COLUMNS].reset_index(drop=True)


def split_by_shoe(
    df: pd.DataFrame, val_size: float, test_size: float, seed: int
) -> dict[str, pd.DataFrame]:
    """Split rows into train/val/test so that every shoe is in exactly one part.

    Hands of the same shoe share the running count, so splitting row by row
    would leak information between the parts.

    Args:
        df: Clean rows with a ``shoe_id`` column.
        val_size: Fraction of shoes in the validation set.
        test_size: Fraction of shoes in the test set.
        seed: Random seed for shuffling the shoes.

    Returns:
        Mapping from split name to its rows.
    """
    shoes = np.sort(df["shoe_id"].unique())
    np.random.default_rng(seed).shuffle(shoes)
    n_test = int(len(shoes) * test_size)
    n_val = int(len(shoes) * val_size)
    test_shoes = shoes[:n_test]
    val_shoes = shoes[n_test : n_test + n_val]
    part = np.where(
        df["shoe_id"].isin(test_shoes),
        "test",
        np.where(df["shoe_id"].isin(val_shoes), "val", "train"),
    )
    splits = {name: df[part == name].reset_index(drop=True) for name in SPLIT_NAMES}
    sizes = {name: len(split) for name, split in splits.items()}
    logger.info(f"Split sizes (rows): {sizes}")
    return splits


def process_data(
    raw_path: Path,
    output_dir: Path,
    shoe_step: int,
    val_size: float,
    test_size: float,
    seed: int,
) -> None:
    """Run the full data pipeline and write train/val/test Parquet files.

    Args:
        raw_path: Path to the raw Kaggle CSV.
        output_dir: Directory for the processed Parquet files.
        shoe_step: Keep every n-th shoe.
        val_size: Fraction of shoes in the validation set.
        test_size: Fraction of shoes in the test set.
        seed: Random seed for the split.
    """
    sample = sample_shoes(raw_path, shoe_step)
    features = validate_processed(build_features(sample))
    splits = split_by_shoe(features, val_size, test_size, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        path = output_dir / f"{name}.parquet"
        split.to_parquet(path, index=False)
        logger.info(f"Saved {path}")
