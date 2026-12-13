"""Shared deterministic fixtures for the ML test suite.

The fixtures deliberately contain the data problems the loader must handle:
exact duplicates, whitespace, missing optional metadata, missing required
fields, invalid ranges, repeated track IDs (consistent and conflicting genres)
and same-title tracks with different IDs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from load_kaggle_data import (
    AUDIO_FEATURES,
    build_classification_dataset,
    build_unique_tracks,
    clean_dataset,
)

GENRE_PROFILES: dict[str, dict[str, float]] = {
    "pop": {
        "energy": 0.82,
        "danceability": 0.80,
        "valence": 0.78,
        "acousticness": 0.12,
        "instrumentalness": 0.02,
        "speechiness": 0.06,
        "liveness": 0.15,
        "tempo": 118.0,
        "loudness": -5.0,
    },
    "rock": {
        "energy": 0.92,
        "danceability": 0.40,
        "valence": 0.35,
        "acousticness": 0.08,
        "instrumentalness": 0.05,
        "speechiness": 0.05,
        "liveness": 0.20,
        "tempo": 140.0,
        "loudness": -4.0,
    },
    "jazz": {
        "energy": 0.30,
        "danceability": 0.52,
        "valence": 0.62,
        "acousticness": 0.72,
        "instrumentalness": 0.35,
        "speechiness": 0.04,
        "liveness": 0.25,
        "tempo": 95.0,
        "loudness": -12.0,
    },
}


def _row_template(df: pd.DataFrame, index: int, **changes: object) -> dict[str, object]:
    row = df.iloc[index].to_dict()
    row.update(changes)
    return row


def make_raw_kaggle(n_per_genre: int = 40, seed: int = 7) -> pd.DataFrame:
    """Build a small Kaggle-shaped raw DataFrame with deliberate defects."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for genre_index, (genre, profile) in enumerate(GENRE_PROFILES.items()):
        for i in range(n_per_genre):
            row: dict[str, object] = {
                "Unnamed: 0": len(rows),
                "track_id": f"id_{genre}_{i:03d}",
                "artists": f"Artist {genre_index}-{i}",
                "album_name": f"Album {genre_index}",
                "track_name": f"Song {genre} {i:03d}",
                "popularity": int(rng.integers(0, 100)),
                "duration_ms": int(rng.integers(60_000, 320_000)),
                "explicit": bool(rng.integers(0, 2)),
                "key": int(rng.integers(0, 12)),
                "mode": 1,
                "time_signature": 4,
                "track_genre": genre,
            }
            for feature, center in profile.items():
                if feature in {"tempo", "loudness"}:
                    row[feature] = float(center + rng.normal(0, 3.0))
                else:
                    row[feature] = float(np.clip(center + rng.normal(0, 0.08), 0.0, 1.0))
            rows.append(row)

    df = pd.DataFrame(rows)

    # Whitespace that must be stripped.
    df.loc[0, "track_name"] = f"  {df.loc[0, 'track_name']}  "
    df.loc[1, "artists"] = f"  {df.loc[1, 'artists']}  "
    df.loc[2, "track_genre"] = f"  {df.loc[2, 'track_genre']}  "

    extras: list[dict[str, object]] = []

    # Optional metadata that is allowed to be missing.
    extras.append(
        _row_template(
            df,
            3,
            track_id="id_optional_meta",
            track_name="Optional Meta",
            album_name=np.nan,
            explicit=np.nan,
        )
    )
    # Missing required fields.
    extras.append(_row_template(df, 4, track_id="id_missing_name", track_name=np.nan))
    extras.append(_row_template(df, 5, track_id=np.nan, track_name="Missing Id"))
    # Invalid numeric values.
    extras.append(_row_template(df, 6, track_id="id_bad_popularity", popularity=150))
    extras.append(_row_template(df, 7, track_id="id_bad_duration", duration_ms=0))
    extras.append(_row_template(df, 8, track_id="id_bad_bounded", danceability=1.4))
    extras.append(_row_template(df, 9, track_id="id_nan_feature", tempo=np.nan))
    extras.append(
        _row_template(df, 9, track_id="id_inf_feature", track_name="Inf Feature", tempo=np.inf)
    )
    # Same track_id, same genre, different popularity: keep the popular row.
    extras.append(
        _row_template(
            df,
            10,
            track_id="id_dup_same",
            track_name="Dup Same Low",
            popularity=10,
            track_genre="pop",
        )
    )
    extras.append(
        _row_template(
            df,
            10,
            track_id="id_dup_same",
            track_name="Dup Same High",
            popularity=95,
            track_genre="pop",
        )
    )
    # Same track_id, conflicting genre: excluded from classification.
    extras.append(
        _row_template(
            df, 11, track_id="id_conflict", track_name="Conflict Pop", track_genre="pop",
            popularity=60,
        )
    )
    extras.append(
        _row_template(
            df, 11, track_id="id_conflict", track_name="Conflict Rock", track_genre="rock",
            popularity=20,
        )
    )
    # Same title, different IDs.
    extras.append(
        _row_template(
            df, 12, track_id="id_title_a", track_name="Shared Title", artists="Artist A"
        )
    )
    extras.append(
        _row_template(
            df, 12, track_id="id_title_b", track_name="Shared Title", artists="Artist B"
        )
    )

    df = pd.concat([df, pd.DataFrame(extras)], ignore_index=True)
    # Exact duplicate rows (must be removed).
    df = pd.concat([df, df.iloc[[15, 16]]], ignore_index=True)
    return df


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return make_raw_kaggle()


@pytest.fixture(scope="session")
def cleaned_bundle(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    return clean_dataset(raw_df)


@pytest.fixture(scope="session")
def cleaned_df(cleaned_bundle) -> pd.DataFrame:
    return cleaned_bundle[0]


@pytest.fixture(scope="session")
def quality(cleaned_bundle) -> dict:
    return cleaned_bundle[1]


@pytest.fixture(scope="session")
def unique_tracks(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    return build_unique_tracks(cleaned_df)


@pytest.fixture(scope="session")
def classification_bundle(cleaned_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    return build_classification_dataset(cleaned_df, min_class_samples=5)


@pytest.fixture
def csv_path(tmp_path, raw_df: pd.DataFrame):
    path = tmp_path / "spotify_tracks.csv"
    raw_df.to_csv(path, index=False)
    return path


def make_contrast_frame(n: int = 40, seed: int = 11) -> pd.DataFrame:
    """Two clearly separated moods for label-rule tests."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for i in range(n):
        rows.append(
            {
                "track_id": f"party_{i}",
                "track_name": f"Party {i}",
                "artists": "Party Artist",
                "album_name": "Party Album",
                "track_genre": "pop",
                "popularity": 50,
                "duration_ms": 200_000,
                "explicit": False,
                **{
                    "danceability": float(np.clip(0.88 + rng.normal(0, 0.03), 0, 1)),
                    "energy": float(np.clip(0.90 + rng.normal(0, 0.03), 0, 1)),
                    "loudness": -4.0,
                    "speechiness": 0.05,
                    "acousticness": 0.05,
                    "instrumentalness": 0.01,
                    "liveness": 0.12,
                    "valence": float(np.clip(0.86 + rng.normal(0, 0.03), 0, 1)),
                    "tempo": 124.0,
                },
            }
        )
    for i in range(n):
        rows.append(
            {
                "track_id": f"blue_{i}",
                "track_name": f"Blue {i}",
                "artists": "Blue Artist",
                "album_name": "Blue Album",
                "track_genre": "ambient",
                "popularity": 40,
                "duration_ms": 240_000,
                "explicit": False,
                **{
                    "danceability": float(np.clip(0.30 + rng.normal(0, 0.03), 0, 1)),
                    "energy": float(np.clip(0.15 + rng.normal(0, 0.03), 0, 1)),
                    "loudness": -18.0,
                    "speechiness": 0.03,
                    "acousticness": 0.85,
                    "instrumentalness": 0.60,
                    "liveness": 0.10,
                    "valence": float(np.clip(0.12 + rng.normal(0, 0.03), 0, 1)),
                    "tempo": 78.0,
                },
            }
        )
    return pd.DataFrame(rows)


def make_flat_energy_frame(n: int = 40, seed: int = 13) -> pd.DataFrame:
    """Three clusters whose raw energies are all below the 0.65 rule threshold.

    Their *standardised* centres are far outside 0–1, so a naive implementation
    that applies raw thresholds to standardised centres would mislabel them.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for group, energy in enumerate((0.15, 0.35, 0.55)):
        for i in range(n):
            rows.append(
                {
                    "track_id": f"flat_{group}_{i}",
                    "track_name": f"Flat {group}-{i}",
                    "artists": f"Flat Artist {group}",
                    "album_name": "Flat Album",
                    "track_genre": "spoken-word",
                    "popularity": 30,
                    "duration_ms": 180_000,
                    "explicit": False,
                    **{
                        "danceability": float(np.clip(0.50 + rng.normal(0, 0.02), 0, 1)),
                        "energy": float(np.clip(energy + rng.normal(0, 0.01), 0, 1)),
                        "loudness": -10.0 - 10 * energy,
                        "speechiness": 0.05,
                        "acousticness": 0.30,
                        "instrumentalness": 0.10,
                        "liveness": 0.15,
                        "valence": float(np.clip(0.50 + rng.normal(0, 0.02), 0, 1)),
                        "tempo": 100.0,
                    },
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def contrast_df() -> pd.DataFrame:
    return make_contrast_frame()


@pytest.fixture(scope="session")
def flat_energy_df() -> pd.DataFrame:
    return make_flat_energy_frame()


@pytest.fixture(scope="session")
def feature_list() -> list[str]:
    return list(AUDIO_FEATURES)
