"""Tests for the Random Forest genre classifier and its evaluation outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.classification import (
    CLASSIFIER_FEATURES,
    InsufficientDataError,
    confusion_subset,
    default_confusion_labels,
    feature_importances,
    predict_top_genres,
    prepare_feature_row,
    prepare_training_frame,
    split_dataset,
    train_genre_classifier,
)

FAST_CONFIG = {"n_estimators": 40}


@pytest.fixture(scope="module")
def trained(classification_bundle):
    classification_df, summary = classification_bundle
    result = train_genre_classifier(classification_df, config=FAST_CONFIG)
    return result, classification_df, summary


def test_classification_data_has_unique_ids(classification_bundle) -> None:
    classification_df, _ = classification_bundle
    assert classification_df["track_id"].is_unique
    assert classification_df["track_genre"].notna().all()


def test_split_has_no_id_leakage(classification_bundle) -> None:
    classification_df, _ = classification_bundle
    train_df, test_df = split_dataset(classification_df)

    assert set(train_df["track_id"]).isdisjoint(set(test_df["track_id"]))
    assert len(train_df) + len(test_df) == len(classification_df)
    assert train_df["track_genre"].nunique() == classification_df["track_genre"].nunique()


def test_prepare_training_frame_rejects_duplicate_ids(classification_bundle) -> None:
    classification_df, _ = classification_bundle
    duplicated = pd.concat([classification_df, classification_df.head(1)], ignore_index=True)
    with pytest.raises(InsufficientDataError, match="duplicate"):
        prepare_training_frame(duplicated)


def test_model_trains_and_reports_holdout_metrics(trained) -> None:
    result, classification_df, _ = trained

    assert result.n_train + result.n_test == len(classification_df)
    assert set(result.classes) == set(classification_df["track_genre"])
    assert result.n_classes == classification_df["track_genre"].nunique()

    expected_keys = {
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "baseline_accuracy",
    }
    assert expected_keys <= set(result.metrics)
    for key in expected_keys:
        assert 0.0 <= result.metrics[key] <= 1.0

    assert result.metrics["accuracy"] > result.metrics["baseline_accuracy"]


def test_train_and_test_ids_are_stored_without_overlap(trained) -> None:
    result, _, _ = trained
    assert set(result.train_ids).isdisjoint(set(result.test_ids))


def test_per_class_table_is_complete(trained) -> None:
    result, _, _ = trained
    table = result.per_class

    assert set(table.columns) == {"genre", "precision", "recall", "f1_score", "support"}
    assert len(table) == result.n_classes
    assert table["support"].sum() == result.n_test
    assert table["precision"].between(0.0, 1.0).all()


def test_confusion_matrix_shape_and_order(trained) -> None:
    result, _, _ = trained
    matrix = result.confusion

    assert matrix.shape == (result.n_classes, result.n_classes)
    assert list(matrix.index) == list(result.classes)
    assert list(matrix.columns) == list(result.classes)
    assert matrix.to_numpy().sum() == result.n_test


def test_confusion_subset_is_row_normalised(trained) -> None:
    result, _, _ = trained
    labels = default_confusion_labels(result.per_class, n=2)

    normalised = confusion_subset(result.confusion, labels, normalize=True)
    assert list(normalised.index) == labels
    assert list(normalised.columns) == labels
    assert np.allclose(normalised.sum(axis=1).to_numpy(), 1.0)

    raw = confusion_subset(result.confusion, labels, normalize=False)
    assert raw.to_numpy().dtype.kind in "iu"


def test_feature_importance_sorted_and_complete(trained) -> None:
    result, _, _ = trained
    importance = result.feature_importance

    assert list(importance["feature"]) == list(CLASSIFIER_FEATURES) or set(
        importance["feature"]
    ) == set(CLASSIFIER_FEATURES)
    assert len(importance) == len(CLASSIFIER_FEATURES)
    assert importance["importance"].diff().dropna().le(1e-12).all()
    assert importance["importance"].sum() == pytest.approx(1.0)
    assert feature_importances(result.model).equals(importance)


def test_prediction_returns_top_three(trained) -> None:
    result, classification_df, _ = trained
    medians = {
        feature: float(classification_df[feature].median()) for feature in CLASSIFIER_FEATURES
    }

    predictions = predict_top_genres(medians, result.model, top_k=3)

    assert list(predictions.columns) == ["genre", "model_score"]
    assert len(predictions) == min(3, result.n_classes)
    assert set(predictions["genre"]).issubset(set(result.classes))
    assert predictions["model_score"].between(0.0, 1.0).all()
    assert predictions["model_score"].diff().dropna().le(1e-12).all()


def test_prediction_feature_order_is_enforced(trained) -> None:
    result, _, _ = trained
    values = {feature: (index + 1) / 20 for index, feature in enumerate(CLASSIFIER_FEATURES)}
    shuffled = dict(reversed(list(values.items())))

    ordered_row = prepare_feature_row(values)
    shuffled_row = prepare_feature_row(shuffled)

    assert np.allclose(ordered_row, shuffled_row)
    assert np.allclose(ordered_row[0], [values[feature] for feature in CLASSIFIER_FEATURES])

    ordered_predictions = predict_top_genres(values, result.model)
    shuffled_predictions = predict_top_genres(shuffled, result.model)
    pd.testing.assert_frame_equal(ordered_predictions, shuffled_predictions)


def test_prediction_validation(trained) -> None:
    result, _, _ = trained

    with pytest.raises(ValueError, match="missing feature"):
        predict_top_genres({"energy": 0.5}, result.model)

    incomplete = {feature: 0.5 for feature in CLASSIFIER_FEATURES[:-1]}
    with pytest.raises(ValueError):
        prepare_feature_row(incomplete)

    with pytest.raises(ValueError):
        prepare_feature_row([0.5] * (len(CLASSIFIER_FEATURES) - 1))

    invalid = {feature: 0.5 for feature in CLASSIFIER_FEATURES}
    invalid["tempo"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        prepare_feature_row(invalid)


def test_prediction_rejects_non_positive_top_k(trained) -> None:
    result, classification_df, _ = trained
    medians = {feature: float(classification_df[feature].median()) for feature in CLASSIFIER_FEATURES}
    with pytest.raises(ValueError):
        predict_top_genres(medians, result.model, top_k=0)
