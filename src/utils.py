"""Shared utilities: logging, seeding, parameters and experiment lineage."""

import logging
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml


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


def set_seed(seed: int) -> None:
    """Fix the random state of Python and NumPy for reproducible runs.

    Args:
        seed: The seed value.
    """
    random.seed(seed)
    np.random.seed(seed)


def load_params(path: Path = Path("params.yaml")) -> dict[str, Any]:
    """Load the pipeline parameters shared with DVC.

    Args:
        path: Path to the YAML parameter file.

    Returns:
        The parsed parameters, or an empty dict if the file is missing.
    """
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def get_git_commit_sha() -> str:
    """Return the current Git commit SHA, or ``"uncommitted"`` outside Git."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "uncommitted"


def get_dvc_data_hash(
    dvc_lock_path: Path = Path("dvc.lock"), stage: str = "prepare"
) -> str:
    """Return the hash of a DVC stage output, recorded in ``dvc.lock``.

    Args:
        dvc_lock_path: Path to the DVC lock file.
        stage: Name of the pipeline stage.

    Returns:
        The md5 hash of the stage's first output, or ``"unknown"``.
    """
    try:
        with dvc_lock_path.open(encoding="utf-8") as file:
            lock = yaml.safe_load(file)
        return lock["stages"][stage]["outs"][0]["md5"]
    except (OSError, KeyError, IndexError, TypeError):
        return "unknown"
