"""
Content-based track recommendations via cosine-distance nearest neighbours.

Architecture
------------
``NearestNeighbors(metric="cosine", algorithm="brute")`` is fitted **once** on
the standardised audio-feature matrix of the unique-track catalog. A query
computes only the neighbours it needs, so no ``n x n`` pairwise similarity
matrix is ever materialised (89k+ tracks would otherwise be prohibitively
large).

Cosine proximity in standardised audio-feature space is not proof of
subjective similarity and is not a personalised preference score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from load_kaggle_data import (
    AUDIO_FEATURES,
    BOUNDED_AUDIO_FEATURES,
    DISPLAY_FEATURE_BOUNDS,
)

RANDOM_STATE = 42
DEFAULT_NEIGHBOURS = 10
MODEL_N_JOBS = -1

#: Bumped when the recommender configuration changes, so cached indices are
#: invalidated through their cache key.
MODEL_VERSION = "cosine-knn-v1"

RECOMMENDATION_COLUMNS: list[str] = [
    "track_id",
    "track_name",
    "artists",
    "album_name",
    "track_genre",
    "popularity",
    "cosine_distance",
    "cosine_similarity",
]

METHOD_NOTE = (
    "Recommendations are content-based: the nine audio features are standardised "
    "and compared with cosine distance. Proximity does not prove that two songs "
    "sound alike to every listener, and it is not a personalised preference "
    "score. Popularity and genre are shown as context only — they are not "
    "recommendation inputs."
)


class UnknownTrackError(ValueError):
    """Raised when a requested track_id is absent from the catalog."""


@dataclass
class Recommender:
    """Fitted scaler + nearest-neighbour index over the unique-track catalog."""

    scaler: StandardScaler
    neighbors: NearestNeighbors
    catalog: pd.DataFrame
    matrix: np.ndarray
    feature_names: list[str]

    @property
    def n_tracks(self) -> int:
        return len(self.catalog)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)


# ── Model construction ───────────────────────────────────────────────────────


def build_recommender(catalog: pd.DataFrame) -> Recommender:
    """Fit the scaler and cosine neighbour index on the unique-track catalog.

    ``catalog`` must already be collapsed to one row per ``track_id``.
    """
    missing = [feature for feature in AUDIO_FEATURES if feature not in catalog.columns]
    if missing:
        raise ValueError(
            "Recommender catalog is missing audio feature(s): " + ", ".join(missing)
        )
    if catalog.empty:
        raise ValueError("Recommender catalog is empty.")
    if catalog["track_id"].duplicated().any():
        raise ValueError(
            "Recommender catalog must contain at most one row per track_id."
        )

    matrix = catalog.loc[:, AUDIO_FEATURES].to_numpy(dtype="float64")
    if not np.isfinite(matrix).all():
        raise ValueError("Recommender catalog contains non-finite audio features.")

    scaler = StandardScaler().fit(matrix)
    scaled = scaler.transform(matrix)

    neighbors = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_jobs=MODEL_N_JOBS,
    ).fit(scaled)

    return Recommender(
        scaler=scaler,
        neighbors=neighbors,
        catalog=catalog.reset_index(drop=True),
        matrix=scaled,
        feature_names=list(AUDIO_FEATURES),
    )


def catalog_labels(catalog: pd.DataFrame) -> pd.Series:
    """Friendly ``Track — Artist (Genre)`` labels, aligned with the catalog index.

    Vectorised so an 89k-row catalogue does not pay a per-row ``apply`` cost.
    """
    return (
        catalog["track_name"].astype(str)
        + " — "
        + catalog["artists"].astype(str)
        + " ("
        + catalog["track_genre"].astype(str)
        + ")"
    )


def track_display_label(row: pd.Series | Mapping[str, object]) -> str:
    """Human-readable label; ``track_id`` remains the internal identity."""
    name = str(row.get("track_name", "Unknown track"))
    artist = str(row.get("artists", "Unknown artist"))
    genre = str(row.get("track_genre", "unknown"))
    return f"{name} — {artist} ({genre})"


def search_catalog(
    catalog: pd.DataFrame,
    query: str,
    max_results: int = 50,
) -> pd.DataFrame:
    """Case-insensitive substring search over track names and artists."""
    query = (query or "").strip()
    if not query:
        return catalog.head(0).copy()

    mask = catalog["track_name"].str.contains(query, case=False, na=False, regex=False)
    mask = mask | catalog["artists"].str.contains(query, case=False, na=False, regex=False)
    matches = catalog.loc[mask]
    return matches.head(max_results).copy()


# ── Querying ─────────────────────────────────────────────────────────────────


def recommend_similar(
    recommender: Recommender,
    track_id: str,
    n_recommendations: int = DEFAULT_NEIGHBOURS,
) -> pd.DataFrame:
    """Return the ``n`` nearest tracks by cosine distance.

    The selected track itself and any duplicate IDs are excluded; results are
    sorted by ascending cosine distance.
    """
    if n_recommendations <= 0:
        raise ValueError("n_recommendations must be positive.")

    track_id = str(track_id)
    positions = np.flatnonzero(recommender.catalog["track_id"].to_numpy() == track_id)
    if positions.size == 0:
        raise UnknownTrackError(
            f"Track id '{track_id}' is not in the recommendation catalog."
        )

    position = int(positions[0])
    query = recommender.matrix[position : position + 1]
    k = min(int(n_recommendations) + 1, len(recommender.catalog))

    distances, indices = recommender.neighbors.kneighbors(query, n_neighbors=k)
    neighbor_rows = recommender.catalog.iloc[indices[0]].copy()

    neighbor_rows["cosine_distance"] = np.asarray(distances[0], dtype=float)
    neighbor_rows["cosine_similarity"] = 1.0 - neighbor_rows["cosine_distance"]

    # Drop the query track (by identity) and guard against duplicate IDs.
    neighbor_rows = neighbor_rows.loc[neighbor_rows["track_id"] != track_id]
    neighbor_rows = neighbor_rows.drop_duplicates(subset=["track_id"], keep="first")
    neighbor_rows = neighbor_rows.sort_values(
        "cosine_distance", ascending=True, kind="mergesort"
    )

    result = neighbor_rows.loc[:, [c for c in RECOMMENDATION_COLUMNS if c in neighbor_rows]]
    return result.head(int(n_recommendations)).reset_index(drop=True)


def get_track(recommender: Recommender, track_id: str) -> pd.Series:
    """Look up a single catalog row by ``track_id`` (raises if unknown)."""
    matches = recommender.catalog.loc[
        recommender.catalog["track_id"] == str(track_id)
    ]
    if matches.empty:
        raise UnknownTrackError(f"Track id '{track_id}' is not in the catalog.")
    return matches.iloc[0]


# ── Radar-chart display normalisation (separate from StandardScaler) ────────


def display_feature_bounds(catalog: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Documented 0–1 display intervals, widened to cover the actual catalog.

    Bounded features stay 0–1. Loudness uses a dB interval around
    (-60, +5) and tempo a BPM interval around (0, 250); both are widened if the
    data contains values outside the documented range (e.g. loudness above
    0 dB), so normalised values can never exceed 1.
    """
    bounds: dict[str, tuple[float, float]] = {}
    for feature in AUDIO_FEATURES:
        if feature in BOUNDED_AUDIO_FEATURES:
            bounds[feature] = (0.0, 1.0)
            continue
        low, high = DISPLAY_FEATURE_BOUNDS[feature]
        if feature in catalog.columns and len(catalog):
            low = min(low, float(catalog[feature].min()))
            high = max(high, float(catalog[feature].max()))
        bounds[feature] = (low, high)
    return bounds


def normalize_for_display(
    values: Mapping[str, float] | pd.Series,
    bounds: Mapping[str, tuple[float, float]],
) -> dict[str, float]:
    """Map raw audio features to 0–1 for radar charts only."""
    normalized: dict[str, float] = {}
    for feature in AUDIO_FEATURES:
        raw = float(values[feature])
        low, high = bounds[feature]
        if high <= low:  # pragma: no cover - defensive
            normalized[feature] = 0.0
        else:
            normalized[feature] = float(np.clip((raw - low) / (high - low), 0.0, 1.0))
    return normalized


def average_display_profile(
    rows: pd.DataFrame,
    bounds: Mapping[str, tuple[float, float]],
) -> dict[str, float]:
    """Average raw features of several tracks, then normalise for display."""
    if rows.empty:
        raise ValueError("Cannot average an empty set of tracks.")
    means = rows.loc[:, AUDIO_FEATURES].mean(numeric_only=True)
    return normalize_for_display(means, bounds)


__all__ = [
    "DEFAULT_NEIGHBOURS",
    "METHOD_NOTE",
    "MODEL_VERSION",
    "RECOMMENDATION_COLUMNS",
    "Recommender",
    "UnknownTrackError",
    "average_display_profile",
    "build_recommender",
    "catalog_labels",
    "display_feature_bounds",
    "get_track",
    "normalize_for_display",
    "recommend_similar",
    "search_catalog",
    "track_display_label",
]
