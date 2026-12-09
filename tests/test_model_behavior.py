"""Behaviour tests of the final model against basic strategy rules.

MFT: minimum functionality (textbook decisions), INV: invariance (irrelevant
changes must not change the decision), DIR: directional expectation.
"""

import pandas as pd
import pytest
from sklearn.base import ClassifierMixin

from src.data import add_hand_features


def predict_action(
    model: ClassifierMixin,
    card1: int,
    card2: int,
    dealer_up: int,
    true_count: int = 0,
    run_count: int = 0,
    cards_remaining: int = 300,
) -> str:
    """Predict the first action for one situation, building the model's features."""
    hand = pd.DataFrame(
        {
            "initial_hand": [f"[{card1}, {card2}]"],
            "dealer_up": [dealer_up],
            "true_count": [true_count],
            "run_count": [run_count],
            "cards_remaining": [cards_remaining],
        }
    )
    features = add_hand_features(hand)[list(model.feature_names_in_)].astype(int)
    return str(model.predict(features)[0])


@pytest.mark.parametrize(
    ("card1", "card2", "dealer_up", "expected"),
    [
        (10, 6, 10, "R"),  # hard 16 vs 10: surrender
        (4, 7, 2, "D"),  # 11 vs 2: double
        (3, 3, 6, "P"),  # pair of 3s vs 6: split
        (11, 11, 6, "P"),  # aces: always split
        (9, 8, 10, "S"),  # hard 17: stand
        (2, 3, 10, "H"),  # hard 5: hit
    ],
)
def test_mft_textbook_decisions(
    final_model: ClassifierMixin, card1: int, card2: int, dealer_up: int, expected: str
) -> None:
    """The model makes the textbook basic strategy decision."""
    assert predict_action(final_model, card1, card2, dealer_up) == expected


@pytest.mark.parametrize(
    ("card1", "card2", "dealer_up"), [(10, 6, 10), (4, 7, 2), (11, 7, 3)]
)
def test_inv_card_order_does_not_matter(
    final_model: ClassifierMixin, card1: int, card2: int, dealer_up: int
) -> None:
    """Swapping the two initial cards does not change the decision."""
    assert predict_action(final_model, card1, card2, dealer_up) == predict_action(
        final_model, card2, card1, dealer_up
    )


def test_inv_count_does_not_change_basic_strategy(final_model: ClassifierMixin) -> None:
    """Basic strategy ignores the count, so the model should ignore it too."""
    for card1, card2, dealer_up in [(10, 6, 10), (4, 7, 2), (10, 2, 4)]:
        actions = {
            predict_action(
                final_model, card1, card2, dealer_up, true_count, 2 * true_count
            )
            for true_count in (-3, 0, 3)
        }
        assert len(actions) == 1


def test_dir_higher_hard_total_never_returns_to_hitting(
    final_model: ClassifierMixin,
) -> None:
    """Against a dealer 10, once the model stops hitting, higher totals never hit."""
    actions = [predict_action(final_model, 10, second, 10) for second in range(2, 8)]
    first_non_hit = next(i for i, action in enumerate(actions) if action != "H")
    assert "H" not in actions[first_non_hit:], actions
