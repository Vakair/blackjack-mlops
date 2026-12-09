"""Pandera schema tests on valid and invalid processed data."""

import pandas as pd
import pandera.errors as pa_errors
import pytest

from src.validation import validate_processed


def make_valid_rows() -> pd.DataFrame:
    """Build two processed rows that satisfy the schema."""
    return pd.DataFrame(
        {
            "shoe_id": [10, 11],
            "dealer_up": [6, 10],
            "card1": [10, 5],
            "card2": [6, 5],
            "player_total": [16, 10],
            "is_soft": [False, False],
            "is_pair": [False, True],
            "true_count": [1, -1],
            "run_count": [4, -3],
            "cards_remaining": [312, 260],
            "first_action": ["S", "D"],
            "win": [1.0, 2.0],
        }
    )


def test_valid_rows_pass() -> None:
    """Correct rows pass the validation unchanged in length."""
    assert len(validate_processed(make_valid_rows())) == 2


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("player_total", 21),  # a player blackjack slipped through the filter
        ("dealer_up", 15),  # impossible card value
        ("first_action", "X"),  # unknown action
        ("cards_remaining", 0),  # empty shoe
        ("win", 20.0),  # impossible payout
    ],
)
def test_invalid_values_are_rejected(column: str, bad_value: object) -> None:
    """Any out-of-range or unknown value stops the pipeline."""
    df = make_valid_rows()
    df.loc[0, column] = bad_value
    with pytest.raises(pa_errors.SchemaErrors):
        validate_processed(df)


def test_unexpected_column_is_rejected() -> None:
    """The strict schema rejects leakage columns such as dealer_final."""
    df = make_valid_rows().assign(dealer_final="[10, 8]")
    with pytest.raises(pa_errors.SchemaErrors):
        validate_processed(df)
