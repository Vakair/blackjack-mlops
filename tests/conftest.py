"""Shared pytest fixtures."""

from pathlib import Path

import joblib
import pytest
from sklearn.base import ClassifierMixin

FINAL_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "final_model.joblib"


@pytest.fixture(scope="session")
def final_model() -> ClassifierMixin:
    """Load the final trained model, or skip the model tests if it is missing.

    The model is not stored in Git, so these tests are skipped in CI and run
    locally after ``python -m src.main train ... --evaluate-test``.
    """
    if not FINAL_MODEL_PATH.exists():
        pytest.skip(f"No final model at {FINAL_MODEL_PATH}")
    return joblib.load(FINAL_MODEL_PATH)
