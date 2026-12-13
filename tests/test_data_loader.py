"""Tests for dataset loading, cleaning and task-specific dataset policies."""

from __future__ import annotations

import os

import pandas as pd
import pytest

from load_kaggle_data import (
    AUDIO_FEATURES,
    BOUNDED_AUDIO_FEATURES,
    KEEP_COLUMNS,
    DatasetFileNotFoundError,
    DatasetValidationError,
    build_classification_dataset,
    build_unique_tracks,
    clean_dataset,
    dataset_signature,
    resolve_dataset_path,
)


def test_required_column_validation(raw_df: pd.DataFrame) -> None:
    broken = raw_df.drop(columns=["tempo"])
    with pytest.raises(DatasetValidationError) as exc_info:
        clean_dataset(broken)
    assert "tempo" in str(exc_info.value)


def test_extra_source_columns_are_ignored(cleaned_df: pd.DataFrame) -> None:
    assert list(cleaned_df.columns) == KEEP_COLUMNS
    for column in ("Unnamed: 0", "key", "mode", "time_signature"):
        assert column not in cleaned_df.columns


def test_exact_duplicates_removed(cleaned_df: pd.DataFrame, quality: dict) -> None:
    assert quality["duplicate_rows_removed"] >= 2
    assert not cleaned_df.duplicated().any()


def test_whitespace_is_stripped(cleaned_df: pd.DataFrame) -> None:
    for column in ("track_name", "artists", "track_genre"):
        series = cleaned_df[column]
        assert not series.str.startswith(" ").any()
        assert not series.str.endswith(" ").any()


def test_invalid_rows_are_removed(cleaned_df: pd.DataFrame, quality: dict) -> None:
    assert cleaned_df["popularity"].between(0, 100).all()
    assert (cleaned_df["duration_ms"] > 0).all()
    for feature in BOUNDED_AUDIO_FEATURES:
        assert cleaned_df[feature].between(0.0, 1.0).all()
    assert quality["invalid_rows_removed"] >= 3
    assert quality["invalid_breakdown"]["popularity_out_of_range"] >= 1
    assert quality["invalid_breakdown"]["non_positive_duration"] >= 1
    assert quality["invalid_breakdown"]["bounded_feature_out_of_range"] >= 1
    assert quality["invalid_breakdown"]["non_finite_features"] >= 1


def test_missing_required_fields_do_not_survive(cleaned_df: pd.DataFrame, quality: dict) -> None:
    ids = set(cleaned_df["track_id"])
    assert "id_missing_name" not in ids
    assert cleaned_df["track_id"].notna().all()
    assert cleaned_df["track_name"].notna().all()
    assert quality["missing_required_removed"] >= 2


def test_optional_metadata_falls_back(cleaned_df: pd.DataFrame) -> None:
    row = cleaned_df.loc[cleaned_df["track_id"] == "id_optional_meta"].iloc[0]
    assert row["album_name"] == "Unknown album"
    assert bool(row["explicit"]) is False


def test_track_id_is_preserved_as_string(cleaned_df: pd.DataFrame) -> None:
    assert pd.api.types.is_string_dtype(cleaned_df["track_id"]) or all(
        isinstance(value, str) for value in cleaned_df["track_id"].head(20)
    )
    assert all(isinstance(value, str) for value in cleaned_df["track_id"].unique()[:20])


def test_audit_counts_match_manual_computation(cleaned_df: pd.DataFrame, quality: dict) -> None:
    genres_per_id = cleaned_df.groupby("track_id")["track_genre"].nunique()
    id_counts = cleaned_df["track_id"].value_counts()

    assert quality["cleaned_rows"] == len(cleaned_df)
    assert quality["unique_track_ids"] == cleaned_df["track_id"].nunique()
    assert quality["conflicting_id_count"] == int((genres_per_id > 1).sum())
    assert quality["duplicate_id_count"] == int((id_counts > 1).sum())
    assert quality["genre_count"] == cleaned_df["track_genre"].nunique()
    assert sum(quality["rows_per_genre"].values()) == len(cleaned_df)


def test_unique_track_policy_keeps_highest_popularity(
    unique_tracks: pd.DataFrame,
) -> None:
    assert unique_tracks["track_id"].is_unique
    row = unique_tracks.loc[unique_tracks["track_id"] == "id_dup_same"].iloc[0]
    assert row["popularity"] == 95
    assert row["track_name"] == "Dup Same High"


def test_classification_excludes_conflicting_ids(classification_bundle) -> None:
    classification_df, summary = classification_bundle

    assert classification_df["track_id"].is_unique
    assert "id_conflict" not in set(classification_df["track_id"])
    assert summary["conflicting_ids_excluded"] >= 1
    assert summary["conflicting_rows_excluded"] >= 2
    assert summary["class_count"] == classification_df["track_genre"].nunique()
    assert summary["classification_rows"] == len(classification_df)


def test_rare_classes_are_excluded_and_reported(cleaned_df: pd.DataFrame) -> None:
    base = cleaned_df.copy()
    rare_rows = base.iloc[10:13].copy()
    rare_rows["track_id"] = ["rare_1", "rare_2", "rare_3"]
    rare_rows["track_genre"] = "rare-genre"
    combined = pd.concat([base, rare_rows], ignore_index=True)

    classification_df, summary = build_classification_dataset(combined, min_class_samples=10)

    assert "rare-genre" not in set(classification_df["track_genre"])
    assert summary["excluded_classes"].get("rare-genre") == 3
    assert summary["excluded_class_count"] == 1


def test_missing_file_error_is_actionable(tmp_path) -> None:
    missing = tmp_path / "spotify_tracks.csv"
    with pytest.raises(DatasetFileNotFoundError) as exc_info:
        resolve_dataset_path(missing)

    message = str(exc_info.value)
    assert "spotify_tracks.csv" in message
    assert "kaggle.com" in message.lower()
    assert "original four dashboard pages" in message


def test_signature_changes_with_file_metadata(csv_path) -> None:
    first = dataset_signature(csv_path)
    stat = csv_path.stat()
    os.utime(csv_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    second = dataset_signature(csv_path)

    assert str(csv_path.resolve()) in first
    assert first != second


def test_clean_dataset_does_not_mutate_input(raw_df: pd.DataFrame) -> None:
    snapshot = raw_df.copy(deep=True)
    clean_dataset(raw_df)
    pd.testing.assert_frame_equal(raw_df, snapshot)


def test_feature_contract_matches_metadata(raw_df: pd.DataFrame) -> None:
    # Metadata must never be treated as an audio feature.
    for column in ("track_id", "artists", "album_name", "track_name", "popularity",
                   "duration_ms", "track_genre"):
        assert column not in AUDIO_FEATURES
