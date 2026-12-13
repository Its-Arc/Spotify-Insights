"""
Random Forest genre classification with leakage-safe evaluation.

Key guarantees
--------------
* Target: the dataset's ``track_genre`` label (not a universal taxonomy).
* One row per ``track_id``; IDs with conflicting genres are excluded by
  :func:`load_kaggle_data.build_classification_dataset`.
* Stratified train/test split first, no transformer fitted on the test split.
  Random Forest needs no scaling, so no preprocessing is applied at all.
* All reported metrics are computed on the held-out test split.
* ``predict_proba`` outputs are uncalibrated model scores, not probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from load_kaggle_data import AUDIO_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.2

#: Classifier inputs: the nine audio features plus two track metadata fields.
#: Both metadata fields were selected by cross-validated macro F1 (see the
#: README); clustering and recommendation still use ``AUDIO_FEATURES`` only.
CLASSIFIER_FEATURES: list[str] = [*AUDIO_FEATURES, "popularity", "duration_ms"]

#: Bumped when the model configuration changes, so cached trained models are
#: invalidated through their cache key.
MODEL_VERSION = "random-forest-genre-v2"

#: Single source of truth for classifier hyper-parameters. Chosen by a
#: randomized search over stratified cross-validation scored on macro F1, then
#: re-checked on a larger sample; it shrinks each tree (bounded depth, larger
#: leaves and split threshold) to reduce the original model's overfitting.
MODEL_CONFIG: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": 25,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "max_features": "log2",
    "class_weight": None,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

FEATURE_IMPORTANCE_NOTE = (
    "Impurity-based Random Forest feature importance is a model-specific "
    "association, not proof that a feature causes a genre."
)


class InsufficientDataError(ValueError):
    """Raised when the classification dataset cannot support training."""


@dataclass
class GenreModelResult:
    """Trained classifier, held-out metrics and evaluation artefacts."""

    model: RandomForestClassifier
    classes: np.ndarray
    feature_names: list[str]
    metrics: dict[str, float]
    per_class: pd.DataFrame
    confusion: pd.DataFrame
    feature_importance: pd.DataFrame
    y_test: np.ndarray
    y_pred: np.ndarray
    train_ids: np.ndarray
    test_ids: np.ndarray
    n_train: int
    n_test: int
    n_classes: int
    test_size: float
    random_state: int
    baseline_accuracy: float


# ── Data preparation ─────────────────────────────────────────────────────────


def prepare_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a classification-ready frame and return the modelling columns."""
    required = [*CLASSIFIER_FEATURES, "track_genre", "track_id"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise InsufficientDataError(
            "Classification data is missing column(s): " + ", ".join(missing)
        )
    if df.empty:
        raise InsufficientDataError("Classification data is empty.")
    if df["track_id"].duplicated().any():
        duplicates = int(df["track_id"].duplicated().sum())
        raise InsufficientDataError(
            f"Classification data contains {duplicates} duplicate track_id row(s); "
            "collapse them before training."
        )

    frame = df.loc[:, [*CLASSIFIER_FEATURES, "track_genre", "track_id"]].copy()
    matrix = frame.loc[:, CLASSIFIER_FEATURES].to_numpy(dtype="float64")
    if not np.isfinite(matrix).all():
        raise InsufficientDataError(
            "Classification data contains non-finite audio feature values."
        )

    class_counts = frame["track_genre"].value_counts()
    too_small = class_counts[class_counts < 2]
    if not too_small.empty:
        raise InsufficientDataError(
            "These genre classes have fewer than two tracks and cannot be split: "
            + ", ".join(f"{genre} ({count})" for genre, count in too_small.items())
        )
    if len(class_counts) < 2:
        raise InsufficientDataError("At least two genre classes are required.")
    return frame


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split with a verified no-leakage guarantee."""
    frame = prepare_training_frame(df)
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1.")

    train_df, test_df = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_state,
        stratify=frame["track_genre"],
        shuffle=True,
    )

    overlap = set(train_df["track_id"]).intersection(set(test_df["track_id"]))
    if overlap:  # pragma: no cover - defensive, split is disjoint by construction
        raise RuntimeError(
            f"{len(overlap)} track_id value(s) leaked across train/test splits."
        )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ── Training and evaluation ──────────────────────────────────────────────────


def train_genre_classifier(
    df: pd.DataFrame,
    *,
    config: Mapping[str, Any] | None = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> GenreModelResult:
    """Train Random Forest + baseline on a split and evaluate on the holdout."""
    train_df, test_df = split_dataset(df, test_size=test_size, random_state=random_state)

    x_train = train_df.loc[:, CLASSIFIER_FEATURES].to_numpy(dtype="float64")
    y_train = train_df["track_genre"].to_numpy()
    x_test = test_df.loc[:, CLASSIFIER_FEATURES].to_numpy(dtype="float64")
    y_test = test_df["track_genre"].to_numpy()

    params = dict(MODEL_CONFIG)
    if config:
        params.update(dict(config))
    params.setdefault("random_state", random_state)

    model = RandomForestClassifier(**params).fit(x_train, y_train)
    y_pred = model.predict(x_test)

    classes = np.asarray(model.classes_)
    top_3 = classes[np.argsort(model.predict_proba(x_test), axis=1)[:, ::-1][:, :3]]
    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    macro_precision = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_test, y_pred, average="macro", zero_division=0))

    baseline = DummyClassifier(strategy="most_frequent", random_state=random_state)
    baseline.fit(x_train, y_train)
    baseline_accuracy = float(accuracy_score(y_test, baseline.predict(x_test)))

    metrics = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "baseline_accuracy": baseline_accuracy,
        "top3_accuracy": float((top_3 == y_test[:, None]).any(axis=1).mean()),
        # Secondary diagnostic only; never the headline result.
        "train_accuracy": float(model.score(x_train, y_train)),
        "n_train": float(len(train_df)),
        "n_test": float(len(test_df)),
        "n_classes": float(len(classes)),
    }

    per_class = _per_class_table(y_test, y_pred, classes)
    confusion = _confusion_table(y_test, y_pred, classes)
    importance = feature_importances(model)

    return GenreModelResult(
        model=model,
        classes=classes,
        feature_names=list(CLASSIFIER_FEATURES),
        metrics=metrics,
        per_class=per_class,
        confusion=confusion,
        feature_importance=importance,
        y_test=y_test,
        y_pred=y_pred,
        train_ids=train_df["track_id"].to_numpy(),
        test_ids=test_df["track_id"].to_numpy(),
        n_train=int(len(train_df)),
        n_test=int(len(test_df)),
        n_classes=int(len(classes)),
        test_size=float(test_size),
        random_state=int(random_state),
        baseline_accuracy=baseline_accuracy,
    )


def _per_class_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[str],
) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(classes),
        zero_division=0,
    )
    table = pd.DataFrame(
        {
            "genre": list(classes),
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support.astype(int),
        }
    )
    return table.sort_values(["support", "genre"], ascending=[False, True]).reset_index(drop=True)


def _confusion_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[str],
) -> pd.DataFrame:
    matrix = confusion_matrix(y_true, y_pred, labels=list(classes))
    return pd.DataFrame(matrix, index=list(classes), columns=list(classes))


def feature_importances(model: RandomForestClassifier) -> pd.DataFrame:
    """Feature importance table sorted descending (model-specific association)."""
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        raise ValueError("The supplied model does not expose feature_importances_.")
    if len(importances) != len(CLASSIFIER_FEATURES):
        raise ValueError("Model feature count does not match CLASSIFIER_FEATURES.")
    table = pd.DataFrame(
        {"feature": CLASSIFIER_FEATURES, "importance": np.asarray(importances, dtype=float)}
    )
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def confusion_subset(
    confusion: pd.DataFrame,
    labels: Sequence[str],
    normalize: bool = True,
) -> pd.DataFrame:
    """Slice the confusion matrix to ``labels`` (rows = actual, cols = predicted)."""
    labels = [label for label in labels if label in confusion.index]
    if not labels:
        raise ValueError("None of the requested labels exist in the confusion matrix.")
    subset = confusion.loc[labels, labels]
    if not normalize:
        return subset
    row_totals = subset.sum(axis=1).replace(0, np.nan)
    return subset.div(row_totals, axis=0).fillna(0.0)


def default_confusion_labels(
    per_class: pd.DataFrame,
    n: int = 10,
) -> list[str]:
    """Most-supported genres, used as the readable default confusion subset."""
    return per_class.head(n)["genre"].tolist()


# ── Interactive prediction ───────────────────────────────────────────────────


def prepare_feature_row(
    features: Mapping[str, float] | Sequence[float] | pd.Series,
) -> np.ndarray:
    """Build a 2D row in the canonical ``CLASSIFIER_FEATURES`` order."""
    if isinstance(features, Mapping):
        missing = [feature for feature in CLASSIFIER_FEATURES if feature not in features]
        if missing:
            raise ValueError(
                "Prediction input is missing feature(s): " + ", ".join(missing)
            )
        values = [features[feature] for feature in CLASSIFIER_FEATURES]
    elif isinstance(features, pd.Series):
        missing = [
            feature for feature in CLASSIFIER_FEATURES if feature not in features.index
        ]
        if missing:
            raise ValueError(
                "Prediction input is missing feature(s): " + ", ".join(missing)
            )
        values = [features[feature] for feature in CLASSIFIER_FEATURES]
    elif isinstance(features, Sequence) and not isinstance(features, (str, bytes)):
        values = list(features)
        if len(values) != len(CLASSIFIER_FEATURES):
            raise ValueError(
                f"Prediction input must contain {len(CLASSIFIER_FEATURES)} values, "
                f"got {len(values)}."
            )
    else:
        raise TypeError("features must be a mapping, pandas Series or sequence.")

    row = np.asarray(values, dtype="float64").reshape(1, -1)
    if not np.isfinite(row).all():
        raise ValueError("Prediction input contains non-finite values.")
    return row


def predict_top_genres(
    features: Mapping[str, float] | Sequence[float],
    model: RandomForestClassifier,
    top_k: int = 3,
) -> pd.DataFrame:
    """Return the top-k predicted genres with uncalibrated model scores.

    The row is assembled in the exact ``CLASSIFIER_FEATURES`` training order, so
    callers may pass a dict in any insertion order.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    row = prepare_feature_row(features)

    scores = model.predict_proba(row)[0]
    classes = np.asarray(model.classes_)
    order = np.argsort(scores)[::-1][: min(top_k, len(classes))]

    return pd.DataFrame(
        {
            "genre": classes[order],
            "model_score": scores[order].astype(float),
        }
    ).reset_index(drop=True)


__all__ = [
    "CLASSIFIER_FEATURES",
    "FEATURE_IMPORTANCE_NOTE",
    "GenreModelResult",
    "InsufficientDataError",
    "MODEL_CONFIG",
    "MODEL_VERSION",
    "RANDOM_STATE",
    "TEST_SIZE",
    "confusion_subset",
    "default_confusion_labels",
    "feature_importances",
    "predict_top_genres",
    "prepare_feature_row",
    "prepare_training_frame",
    "split_dataset",
    "train_genre_classifier",
]
