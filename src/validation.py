"""Pandera schema and validation gate for the processed blackjack data."""

import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

from src.utils import get_logger

logger = get_logger("data_validation")

ACTIONS = ["H", "S", "D", "P", "R"]


class ProcessedHandSchema(pa.DataFrameModel):
    """Schema of one processed hand: features, target and evaluation-only result."""

    shoe_id: Series[int] = pa.Field(ge=0)
    dealer_up: Series[int] = pa.Field(ge=2, le=11)
    card1: Series[int] = pa.Field(ge=2, le=11)
    card2: Series[int] = pa.Field(ge=2, le=11)
    # 4 = 2+2, 20 = 10+10 or A+9; 21 (player blackjack) must be filtered out
    player_total: Series[int] = pa.Field(ge=4, le=20)
    is_soft: Series[bool]
    is_pair: Series[bool]
    true_count: Series[int]
    run_count: Series[int]
    cards_remaining: Series[int] = pa.Field(ge=1, le=416)
    first_action: Series[str] = pa.Field(isin=ACTIONS)
    # Evaluation only: up to 4 split hands, each doubled, gives at most +-8
    win: Series[float] = pa.Field(ge=-8, le=8)

    class Config:
        """Reject unexpected columns and cast compatible types."""

        strict = True
        coerce = True


def validate_processed(df: pd.DataFrame) -> pd.DataFrame:
    """Validate processed hands and stop the pipeline on any schema violation.

    Args:
        df: Processed hands.

    Returns:
        The validated (and type-coerced) DataFrame.

    Raises:
        pandera.errors.SchemaErrors: If any row violates the schema.
    """
    logger.info("Running Pandera validation on processed data")
    try:
        validated = ProcessedHandSchema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        logger.error(f"Data validation failed:\n{err.failure_cases}")
        raise
    logger.info("Data validation passed")
    return validated
