"""Tests for K-Means clustering, PCA projection and heuristic mood labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from load_kaggle_data import AUDIO_FEATURES
from ml.clustering import (
    assign_mood_labels,
    build_mood_analysis,
    compute_inertias,
    compute_silhouette_sample,
    get_cluster_profile,
    get_original_centers,
    get_pca_coords,
    prepare_feature_matrix,
    sample_cluster_tracks,
    train_kmeans,
)


def test_feature_matrix_order_is_canonical(contrast_df: pd.DataFrame) -> None:
    matrix = prepare_feature_matrix(contrast_df)
    shuffled = prepare_feature_matrix(contrast_df.loc[:, AUDIO_FEATURES[::-1]])

    assert matrix.shape == (len(contrast_df), len(AUDIO_FEATURES))
    assert np.allclose(matrix, shuffled)
    assert np.allclose(matrix[0], contrast_df.iloc[0][AUDIO_FEATURES].to_numpy(float))


def test_feature_matrix_rejects_missing_columns(contrast_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="tempo"):
        prepare_feature_matrix(contrast_df.drop(columns=["tempo"]))


@pytest.mark.parametrize("n_clusters", [1, 0, -3])
def test_invalid_cluster_counts_rejected(n_clusters: int, contrast_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        train_kmeans(contrast_df, n_clusters=n_clusters)


def test_cluster_count_must_be_below_row_count(contrast_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        train_kmeans(contrast_df, n_clusters=len(contrast_df))


def test_training_is_deterministic(contrast_df: pd.DataFrame) -> None:
    first = train_kmeans(contrast_df, n_clusters=2)
    second = train_kmeans(contrast_df, n_clusters=2)

    assert np.array_equal(first.labels, second.labels)
    assert first.inertia == pytest.approx(second.inertia)


def test_label_output_matches_input_length(contrast_df: pd.DataFrame) -> None:
    result = train_kmeans(contrast_df, n_clusters=2)

    assert len(result.labels) == len(contrast_df)
    assert set(np.unique(result.labels)) == set(range(result.n_clusters))
    assert result.n_tracks == len(contrast_df)
    assert result.feature_names == AUDIO_FEATURES


def test_centres_are_inverse_scaled_before_mood_rules(contrast_df: pd.DataFrame) -> None:
    result = train_kmeans(contrast_df, n_clusters=2)

    expected = result.scaler.inverse_transform(result.model.cluster_centers_)
    assert np.allclose(result.original_centers.to_numpy(), expected)
    assert result.original_centers["energy"].between(0.0, 1.0).all()
    assert np.allclose(get_original_centers(result.model, result.scaler),
                       result.original_centers)

    # Standardised centres would be far outside the raw 0-1 feature range.
    assert not np.allclose(result.model.cluster_centers_, result.original_centers.to_numpy())


def test_mood_labels_use_original_scale(flat_energy_df: pd.DataFrame) -> None:
    """A standardised-centre implementation would mislabel these clusters.

    All three raw energy centroids are below the 0.65 rule threshold, so every
    cluster is 'Balanced'. Their standardised centres are far outside 0-1 and
    would be labelled 'Intense' if compared with raw thresholds directly.
    """
    result = train_kmeans(flat_energy_df, n_clusters=3)

    assert all(label.startswith("Balanced") for label in result.mood_labels.values())
    assert len(set(result.mood_labels.values())) == 3  # differentiated labels

    standardised = pd.DataFrame(result.model.cluster_centers_, columns=AUDIO_FEATURES)
    naive_labels = assign_mood_labels(standardised)
    assert set(naive_labels.values()) != set(result.mood_labels.values())


def test_mood_labels_describe_separated_clusters(contrast_df: pd.DataFrame) -> None:
    result = train_kmeans(contrast_df, n_clusters=2)
    high_cluster = int(result.original_centers["energy"].idxmax())
    low_cluster = int(result.original_centers["energy"].idxmin())

    assert result.mood_labels[high_cluster].startswith("Party")
    assert result.mood_labels[low_cluster].startswith("Melancholic")
    for label in result.mood_labels.values():
        assert label.strip()


def test_mood_labels_require_raw_columns() -> None:
    with pytest.raises(ValueError):
        assign_mood_labels(pd.DataFrame({"energy": [0.9], "danceability": [0.9]}))


def test_pca_outputs_are_valid(unique_tracks: pd.DataFrame) -> None:
    result = train_kmeans(unique_tracks, n_clusters=3)
    pca = get_pca_coords(
        unique_tracks, result.scaler, result.model, sample_size=60
    )

    assert len(pca.coords) == 60
    assert {"PC1", "PC2", "cluster", "track_id", "track_name"} <= set(pca.coords.columns)
    assert len(pca.explained_variance_ratio) == 2
    assert all(0.0 <= value <= 1.0 for value in pca.explained_variance_ratio)
    assert sum(pca.explained_variance_ratio) <= 1.0
    assert pca.n_tracks_total == len(unique_tracks)
    assert set(pca.coords["cluster"]).issubset(set(range(result.n_clusters)))
    assert pca.coords["PC1"].notna().all() and pca.coords["PC2"].notna().all()


def test_cluster_profile_counts_cover_full_dataset(unique_tracks: pd.DataFrame) -> None:
    result = train_kmeans(unique_tracks, n_clusters=4)
    profile = get_cluster_profile(unique_tracks, result.labels, result.mood_labels)

    required = {"cluster", "count", "share", "mood", "top_genres", *AUDIO_FEATURES}
    assert required <= set(profile.columns)
    assert profile["count"].sum() == len(unique_tracks)
    assert profile["share"].sum() == pytest.approx(1.0)
    assert profile["energy"].between(0.0, 1.0).all()
    assert result.mood_labels[int(profile.iloc[0]["cluster"])] == profile.iloc[0]["mood"]


def test_cluster_profile_rejects_length_mismatch(unique_tracks: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        get_cluster_profile(unique_tracks, np.zeros(len(unique_tracks) - 1, dtype=int))


def test_sample_tracks_respects_per_cluster_limit(unique_tracks: pd.DataFrame) -> None:
    result = train_kmeans(unique_tracks, n_clusters=3)
    sampled = sample_cluster_tracks(unique_tracks, result.labels, per_cluster=5)

    assert sampled.groupby("cluster").size().le(5).all()
    assert {"track_name", "artists", "track_genre", "cluster"} <= set(sampled.columns)


def test_elbow_inertias_are_ordered(unique_tracks: pd.DataFrame) -> None:
    table = compute_inertias(unique_tracks, k_values=range(2, 6), sample_size=80)

    assert list(table["k"]) == [2, 3, 4, 5]
    assert table["inertia"].diff().dropna().le(0).all()
    assert table["sample_size"].eq(80).all()


def test_silhouette_is_sample_based(unique_tracks: pd.DataFrame) -> None:
    result = train_kmeans(unique_tracks, n_clusters=3)
    score, sample_n = compute_silhouette_sample(
        unique_tracks, result.scaler, result.model, sample_size=100
    )

    assert sample_n == min(100, len(unique_tracks))
    assert score is None or -1.0 <= score <= 1.0


def test_build_mood_analysis_bundle(unique_tracks: pd.DataFrame) -> None:
    analysis = build_mood_analysis(
        unique_tracks,
        n_clusters=3,
        pca_sample_size=50,
        silhouette_sample_size=80,
    )

    assert analysis.n_clusters == 3
    assert analysis.n_tracks == len(unique_tracks)
    assert len(analysis.labels) == len(unique_tracks)
    assert analysis.profile["count"].sum() == len(unique_tracks)
    assert analysis.pca.sample_size == 50
    assert set(analysis.mood_labels) == set(range(3))
    assert not analysis.sample_tracks.empty
