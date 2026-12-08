"""Shared utilities for the blackjack MLOps project."""

import logging
import sys


def get_logger(name: str = "blackjack_mlops") -> logging.Logger:
    """Configure and return a structured logger.

    Args:
        name: Logger namespace identifier.

    Returns:
        Logger with a single stdout handler and a timestamped format.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:  # avoid duplicate handlers on repeated calls
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
