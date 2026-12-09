"""Unit tests of the data processing functions."""

import pandas as pd
import pytest

from src.data import (
    add_hand_features,
    build_features,
    extract_first_action,
    split_by_shoe,
)


def make_raw_rows() -> pd.DataFrame:
    """Build raw-format rows covering the special cases of the dataset."""
    return pd.DataFrame(
        {
            "shoe_id": [1, 1, 2, 2, 3, 4],
            "cards_remaining": [400, 395, 390, 385, 380, 375],
            "dealer_up": [6, 10, 5, 11, 4, 7],
            "initial_hand": [
                "[10, 11]",
                "[8, 8]",
                "[10, 6]",
                "[5, 6]",
                "[9, 9]",
                "[10, 5]",
            ],
            "actions_taken": [
                "[['S']]",  # player blackjack: not a real decision
                "[['P', 'S'], ['S']]",
                "[['N', 'S']]",  # insurance declined first
                "[[]]",  # dealer blackjack: no decision at all
                "[['P'], ['S']]",
                "[['H', 'S']]",
            ],
            "run_count": [0, 1, -1, 0, 2, -2],
            "true_count": [0, 0, 0, 0, 1, -1],
            "win": [1.5, 1.0, 1.0, -1.0, 2.0, -1.0],
        }
    )


def test_extract_first_action_skips_insurance_and_empty_rounds() -> None:
    """The first real decision is returned; insurance is skipped, [[]] is NaN."""
    actions = pd.Series(["[['N', 'H', 'S']]", "[['D']]", "[['P', 'S'], ['S']]", "[[]]"])
    result = extract_first_action(actions)
    assert result.iloc[:3].tolist() == ["H", "D", "P"]
    assert pd.isna(result.iloc[3])


def test_add_hand_features_handles_aces_and_pairs() -> None:
    """Two aces count as soft 12, not 22; soft and pair flags are correct."""
    df = pd.DataFrame({"initial_hand": ["[11, 11]", "[10, 6]", "[11, 8]"]})
    out = add_hand_features(df)
    assert out["player_total"].tolist() == [12, 16, 19]
    assert out["is_soft"].tolist() == [True, False, True]
    assert out["is_pair"].tolist() == [True, False, False]


def test_add_hand_features_rejects_three_card_hand() -> None:
    """An initial hand must have exactly two cards."""
    df = pd.DataFrame({"initial_hand": ["[10, 6, 2]"]})
    with pytest.raises(ValueError, match="Expected 2 initial cards"):
        add_hand_features(df)


def test_build_features_removes_rounds_without_decision() -> None:
    """Player and dealer blackjack rounds are dropped, the rest is kept."""
    clean = build_features(make_raw_rows())
    assert len(clean) == 4
    assert 21 not in clean["player_total"].to_numpy()
    assert clean["first_action"].tolist() == ["P", "S", "P", "H"]


def test_split_by_shoe_has_no_shoe_overlap_and_is_deterministic() -> None:
    """Every shoe lands in exactly one split, and the same seed gives the same split."""
    df = pd.DataFrame({"shoe_id": [i // 3 for i in range(60)], "value": range(60)})
    first = split_by_shoe(df, val_size=0.2, test_size=0.2, seed=42)
    second = split_by_shoe(df, val_size=0.2, test_size=0.2, seed=42)
    shoes = {name: set(part["shoe_id"]) for name, part in first.items()}
    assert shoes["train"].isdisjoint(shoes["val"])
    assert shoes["train"].isdisjoint(shoes["test"])
    assert shoes["val"].isdisjoint(shoes["test"])
    assert sum(len(part) for part in first.values()) == len(df)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])
