"""Tests for cosine nearest-neighbour recommendations and display scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.recommendation import (
    RECOMMENDATION_COLUMNS,
    UnknownTrackError,
    average_display_profile,
    build_recommender,
    catalog_labels,
    display_feature_bounds,
    get_track,
    normalize_for_display,
    recommend_similar,
    search_catalog,
)


@pytest.fixture(scope="module")
def recommender(unique_tracks: pd.DataFrame):
    return build_recommender(unique_tracks)


def test_recommender_fits_unique_catalog(recommender, unique_tracks: pd.DataFrame) -> None:
    assert recommender.n_tracks == len(unique_tracks)
    assert recommender.n_features == 9
    assert recommender.catalog["track_id"].is_unique
    assert recommender.matrix.shape == (len(unique_tracks), 9)


def test_recommender_rejects_duplicate_track_ids(unique_tracks: pd.DataFrame) -> None:
    duplicated = pd.concat([unique_tracks, unique_tracks.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="one row per track_id"):
        build_recommender(duplicated)


def test_recommendation_excludes_selected_track(recommender) -> None:
    track_id = recommender.catalog.iloc[0]["track_id"]
    results = recommend_similar(recommender, track_id, n_recommendations=10)

    assert track_id not in set(results["track_id"])
    assert len(results) == 10


def test_recommendation_has_no_duplicate_ids(recommender) -> None:
    track_id = recommender.catalog.iloc[5]["track_id"]
    results = recommend_similar(recommender, track_id, n_recommendations=15)

    assert results["track_id"].is_unique


def test_recommendations_are_sorted_by_distance(recommender) -> None:
    track_id = recommender.catalog.iloc[7]["track_id"]
    results = recommend_similar(recommender, track_id, n_recommendations=10)

    distances = results["cosine_distance"].to_numpy()
    assert np.all(np.diff(distances) >= -1e-12)
    assert np.allclose(results["cosine_similarity"], 1.0 - results["cosine_distance"])


def test_result_schema(recommender) -> None:
    track_id = recommender.catalog.iloc[2]["track_id"]
    results = recommend_similar(recommender, track_id, n_recommendations=5)

    for column in RECOMMENDATION_COLUMNS:
        assert column in results.columns


def test_same_title_tracks_remain_distinguishable(recommender) -> None:
    first = get_track(recommender, "id_title_a")
    second = get_track(recommender, "id_title_b")

    assert first["track_name"] == second["track_name"] == "Shared Title"
    assert first["track_id"] != second["track_id"]
    labels = catalog_labels(recommender.catalog)
    assert labels[first.name] != labels[second.name]

    results = recommend_similar(recommender, first["track_id"], n_recommendations=5)
    assert first["track_id"] not in set(results["track_id"])


def test_unknown_track_id_is_handled(recommender) -> None:
    with pytest.raises(UnknownTrackError):
        recommend_similar(recommender, "does-not-exist", n_recommendations=5)
    with pytest.raises(UnknownTrackError):
        get_track(recommender, "does-not-exist")


def test_recommendation_rejects_invalid_n(recommender) -> None:
    track_id = recommender.catalog.iloc[0]["track_id"]
    with pytest.raises(ValueError):
        recommend_similar(recommender, track_id, n_recommendations=0)


def test_search_matches_titles_and_artists(recommender) -> None:
    by_title = search_catalog(recommender.catalog, "Shared Title")
    by_artist = search_catalog(recommender.catalog, "Artist A")

    assert len(by_title) == 2
    assert by_artist["track_id"].tolist() == ["id_title_a"]
    assert search_catalog(recommender.catalog, "").empty
    assert search_catalog(recommender.catalog, "no such track").empty


def test_display_bounds_cover_catalog(recommender) -> None:
    bounds = display_feature_bounds(recommender.catalog)

    for feature, (low, high) in bounds.items():
        assert low < high
        assert recommender.catalog[feature].min() >= low
        assert recommender.catalog[feature].max() <= high


def test_display_normalisation_stays_in_unit_interval(recommender) -> None:
    bounds = display_feature_bounds(recommender.catalog)
    row = recommender.catalog.iloc[0]

    normalized = normalize_for_display(row, bounds)
    assert set(normalized) == set(bounds)
    assert all(0.0 <= value <= 1.0 for value in normalized.values())

    # Loudness above 0 dB and fast tempo must still clamp to the display range.
    extreme = row.copy()
    extreme["loudness"] = 4.9
    extreme["tempo"] = 245.0
    extreme_normalized = normalize_for_display(extreme, bounds)
    assert 0.0 <= extreme_normalized["loudness"] <= 1.0
    assert 0.0 <= extreme_normalized["tempo"] <= 1.0

    quiet = row.copy()
    quiet["loudness"] = -80.0
    assert normalize_for_display(quiet, bounds)["loudness"] == 0.0


def test_average_display_profile(recommender) -> None:
    bounds = display_feature_bounds(recommender.catalog)
    rows = recommender.catalog.head(5)

    averaged = average_display_profile(rows, bounds)
    assert all(0.0 <= value <= 1.0 for value in averaged.values())

    with pytest.raises(ValueError):
        average_display_profile(rows.head(0), bounds)
