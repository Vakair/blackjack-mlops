"""Model training with MLflow experiment tracking.

Run from the project root while an MLflow server is running:
    python -m src.main train --model lightgbm
"""

import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.utils import (
    get_dvc_data_hash,
    get_git_commit_sha,
    get_logger,
    load_params,
    set_seed,
)
from src.validation import ACTIONS

logger = get_logger("train_pipeline")

TARGET = "first_action"
RAW_FEATURES = [
    "card1",
    "card2",
    "dealer_up",
    "true_count",
    "run_count",
    "cards_remaining",
]
FEATURE_SETS = {
    # Only what is printed on the cards: the model must work out totals itself
    "raw": RAW_FEATURES,
    # Plus the hand features a human player thinks in
    "engineered": [*RAW_FEATURES, "player_total", "is_soft", "is_pair"],
}


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and settings of one training run.

    Attributes:
        model_type: One of ``"dummy"``, ``"logreg"`` or ``"lightgbm"``.
        feature_set: Key of ``FEATURE_SETS``.
        n_estimators: Number of boosting rounds (LightGBM).
        learning_rate: Boosting learning rate (LightGBM).
        num_leaves: Maximum leaves per tree, i.e. tree complexity (LightGBM).
        c: Inverse regularisation strength (logistic regression).
        class_weight: ``None`` or ``"balanced"`` to up-weight rare actions.
        seed: Random seed.
    """

    model_type: str = "lightgbm"
    feature_set: str = "engineered"
    n_estimators: int = 200
    learning_rate: float = 0.1
    num_leaves: int = 31
    c: float = 1.0
    class_weight: str | None = None
    seed: int = 42


def load_split(
    data_dir: Path, name: str, features: list[str]
) -> tuple[pd.DataFrame, pd.Series]:
    """Load one processed split as a feature matrix and a target vector.

    Args:
        data_dir: Directory of the processed Parquet files.
        name: Split name (``"train"``, ``"val"`` or ``"test"``).
        features: Feature columns to keep.

    Returns:
        Features (booleans cast to 0/1) and the first action labels.
    """
    df = pd.read_parquet(data_dir / f"{name}.parquet")
    return df[features].astype(int), df[TARGET].astype(str)


def build_model(config: TrainConfig) -> ClassifierMixin:
    """Create an untrained classifier from the run configuration.

    Args:
        config: Run configuration.

    Returns:
        A scikit-learn compatible classifier.

    Raises:
        ValueError: If the model type is unknown.
    """
    if config.model_type == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if config.model_type == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=config.c,
                class_weight=config.class_weight,
                max_iter=1000,
                random_state=config.seed,
            ),
        )
    if config.model_type == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=config.n_estimators,
            learning_rate=config.learning_rate,
            num_leaves=config.num_leaves,
            class_weight=config.class_weight,
            random_state=config.seed,
            verbose=-1,
        )
    raise ValueError(f"Unknown model type: {config.model_type}")


def compute_metrics(
    y_true: pd.Series, y_pred: pd.Series, prefix: str
) -> dict[str, float]:
    """Compute accuracy, F1 scores and per-action recall.

    Args:
        y_true: True actions.
        y_pred: Predicted actions.
        prefix: Metric name prefix, e.g. ``"val"``.

    Returns:
        Metric name to value mapping.
    """
    metrics = {
        f"{prefix}_accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}_macro_f1": f1_score(
            y_true, y_pred, labels=ACTIONS, average="macro", zero_division=0
        ),
        f"{prefix}_weighted_f1": f1_score(
            y_true, y_pred, labels=ACTIONS, average="weighted", zero_division=0
        ),
    }
    recalls = recall_score(
        y_true, y_pred, labels=ACTIONS, average=None, zero_division=0
    )
    for action, recall in zip(ACTIONS, recalls):
        metrics[f"{prefix}_recall_{action}"] = float(recall)
    return metrics


def confusion_matrix_figure(y_true: pd.Series, y_pred: pd.Series, title: str) -> Figure:
    """Draw a row-normalised confusion matrix (diagonal = per-action recall).

    Args:
        y_true: True actions.
        y_pred: Predicted actions.
        title: Figure title.

    Returns:
        The confusion matrix figure.
    """
    fig = Figure(figsize=(6, 6))
    ax = fig.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=ACTIONS,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(title)
    return fig


def log_learning_curve(model: ClassifierMixin) -> None:
    """Log LightGBM's per-iteration train/val loss as MLflow step metrics.

    Args:
        model: A fitted classifier; ignored if it is not LightGBM.
    """
    if not isinstance(model, lgb.LGBMClassifier):
        return
    for split, curves in model.evals_result_.items():
        for metric, values in curves.items():
            for step, value in enumerate(values):
                mlflow.log_metric(f"{split}_{metric}", value, step=step)


def error_analysis(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    val_pred: pd.Series,
    top_n: int = 20,
) -> pd.DataFrame:
    """Summarise the most frequent misclassified situations on the validation set.

    A situation is the two initial cards (order ignored) and the dealer's up
    card. The number of training examples per situation helps to tell apart
    rare situations (too little data or capacity) from contradictory labels.

    Args:
        x_train: Training features.
        x_val: Validation features.
        y_val: True validation actions.
        val_pred: Predicted validation actions.
        top_n: Number of situations to return.

    Returns:
        Situations with true/predicted action, error count and training count.
    """
    keys = ["low_card", "high_card", "dealer_up"]

    def to_situation(x: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "low_card": x[["card1", "card2"]].min(axis=1),
                "high_card": x[["card1", "card2"]].max(axis=1),
                "dealer_up": x["dealer_up"],
            }
        )

    val = to_situation(x_val).assign(true=y_val.to_numpy(), pred=val_pred)
    errors = val[val["true"] != val["pred"]]
    summary = errors.value_counts().rename("errors").reset_index()
    train_counts = to_situation(x_train).value_counts().rename("train_examples")
    summary = summary.merge(train_counts.reset_index(), on=keys, how="left")
    return summary.head(top_n)


def evaluate_on_test(
    model: ClassifierMixin, data_dir: Path, features: list[str]
) -> dict[str, float]:
    """Evaluate the final model once on the held-out test set.

    Besides the ML metrics it computes the business view: the model can only be
    judged in money where it chose the same action as basic strategy, because
    the outcome of any other action is not in the data.

    Args:
        model: The fitted final model.
        data_dir: Directory of the processed Parquet files.
        features: Feature columns the model was trained on.

    Returns:
        Test metric name to value mapping (also logged to MLflow).
    """
    test = pd.read_parquet(data_dir / "test.parquet")
    y_test = test[TARGET].astype(str)
    test_pred = model.predict(test[features].astype(int))
    metrics = compute_metrics(y_test, test_pred, "test")
    agrees = test_pred == y_test
    metrics["test_avg_win_basic_strategy"] = float(test["win"].mean())
    metrics["test_avg_win_where_model_agrees"] = float(test.loc[agrees, "win"].mean())
    metrics["test_share_outcome_unknown"] = float((~agrees).mean())
    mlflow.log_metrics(metrics)
    mlflow.log_figure(
        confusion_matrix_figure(y_test, test_pred, "Test (row-normalised)"),
        "confusion_matrix_test.png",
    )
    return metrics


def train_model(
    config: TrainConfig,
    data_dir: Path,
    tracking_uri: str,
    experiment_name: str,
    run_name: str | None,
    output_dir: Path,
    evaluate_test: bool = False,
) -> None:
    """Train one model and log parameters, metrics and artifacts to MLflow.

    Args:
        config: Run configuration (logged as MLflow parameters).
        data_dir: Directory of the processed Parquet files.
        tracking_uri: MLflow tracking server URI.
        experiment_name: MLflow experiment name.
        run_name: Optional MLflow run name.
        output_dir: Directory where the fitted model is saved.
        evaluate_test: Also evaluate on the test set. Use it only once, for the
            final model, so that model selection never sees the test data.
    """
    set_seed(config.seed)
    features = FEATURE_SETS[config.feature_set]
    x_train, y_train = load_split(data_dir, "train", features)
    x_val, y_val = load_split(data_dir, "val", features)
    model = build_model(config)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name):
        # Lineage: which code and which data version produced this run
        mlflow.set_tags(
            {"git.commit": get_git_commit_sha(), "dvc.data_hash": get_dvc_data_hash()}
        )
        mlflow.log_params(asdict(config))
        data_params = load_params().get("data", {})
        mlflow.log_params({f"data.{key}": value for key, value in data_params.items()})

        logger.info(f"Training {config.model_type} on {len(x_train):,} rows")
        fit_kwargs = {}
        if isinstance(model, lgb.LGBMClassifier):
            fit_kwargs = {
                "eval_set": [(x_train, y_train), (x_val, y_val)],
                "eval_names": ["train", "val"],
            }
        with warnings.catch_warnings():
            # LightGBM 4.7 deprecates eval_set, but its replacement
            # (eval_X/eval_y) cannot handle string labels yet, so we keep it.
            warnings.filterwarnings("ignore", message=".*'eval_set' is deprecated")
            model.fit(x_train, y_train, **fit_kwargs)
        log_learning_curve(model)

        val_pred = model.predict(x_val)
        mlflow.log_metrics(compute_metrics(y_train, model.predict(x_train), "train"))
        val_metrics = compute_metrics(y_val, val_pred, "val")
        mlflow.log_metrics(val_metrics)
        mlflow.log_figure(
            confusion_matrix_figure(y_val, val_pred, "Validation (row-normalised)"),
            "confusion_matrix_val.png",
        )
        report = classification_report(y_val, val_pred, labels=ACTIONS, zero_division=0)
        mlflow.log_text(report, "classification_report_val.txt")
        errors = error_analysis(x_train, x_val, y_val, val_pred)
        mlflow.log_text(errors.to_string(index=False), "error_analysis_val.txt")
        if not errors.empty:
            logger.info(f"Most frequent validation errors:\n{errors.head(5)}")

        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "model.joblib"
        joblib.dump(model, model_path)
        mlflow.log_artifact(str(model_path), artifact_path="model")
        logger.info(
            f"val accuracy={val_metrics['val_accuracy']:.4f}, "
            f"val macro F1={val_metrics['val_macro_f1']:.4f}"
        )
        if evaluate_test:
            mlflow.set_tag("final_model", "true")
            # Kept separately so that later experiments cannot overwrite it;
            # the model behaviour tests check this file.
            joblib.dump(model, output_dir / "final_model.joblib")
            test_metrics = evaluate_on_test(model, data_dir, features)
            logger.info(
                f"TEST accuracy={test_metrics['test_accuracy']:.4f}, "
                f"macro F1={test_metrics['test_macro_f1']:.4f}, "
                f"avg win={test_metrics['test_avg_win_where_model_agrees']:.4f}"
            )
