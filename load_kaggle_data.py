"""
Kaggle Spotify Tracks dataset loader and validator.

This module is the single source of truth for the **ML workspace** dataset:
the public "Spotify Tracks Dataset" by Maharshi Pandya (Kaggle). It is
completely independent from the synthetic listening-history dataset used by
the original four dashboard pages (`spotify_data.parquet`).

The module is safe to import at application start-up: no CSV is read until a
loader function is called, so a missing dataset never breaks the original
pages.

Public API
----------
``load_kaggle_dataset``
    Cached read + clean, returns ``(dataframe, quality_summary, signature)``.
``clean_dataset``
    Pure function: validate/clean a raw DataFrame and return a quality summary.
``build_unique_tracks``
    One row per ``track_id`` (clustering + recommendation policy).
``build_classification_dataset``
    One row per ``track_id`` with conflicting genre labels removed.
``dataset_signature`` / ``resolve_dataset_path``
    Lightweight file identity used for cache invalidation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import streamlit as st

# ── Dataset identity / attribution ────────────────────────────────────────────

KAGGLE_DATASET_URL = (
    "https://www.kaggle.com/datasets/maharshipandya/spotify-tracks-dataset"
)
DATASET_ATTRIBUTION = (
    "Spotify Tracks Dataset by Maharshi Pandya (Kaggle), accessed November 2026. "
    "Kaggle lists the database under the Open Database License (ODbL) 1.0 "
    "with contents © the original authors."
)

DATASET_FILENAME = "spotify_tracks.csv"
# The attached copy of the same dataset may arrive with this display name.
ALTERNATE_DATASET_FILENAMES = ("spotify dataset.csv",)
DATASET_ENV_VAR = "SPOTIFY_TRACKS_CSV"

PROJECT_ROOT = Path(__file__).resolve().parent

# Bumped whenever the cleaning policy or feature contract changes; pages use it
# as an extra cache-key salt on top of the file signature.
PIPELINE_VERSION = "kaggle-tracks-v1.0"

# ── Column contract ───────────────────────────────────────────────────────────

AUDIO_FEATURES: list[str] = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

BOUNDED_AUDIO_FEATURES: list[str] = [
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
]

# Documented display intervals used only by radar charts (never by models).
# They are widened automatically if the catalog contains values outside them.
DISPLAY_FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "danceability": (0.0, 1.0),
    "energy": (0.0, 1.0),
    "loudness": (-60.0, 5.0),
    "speechiness": (0.0, 1.0),
    "acousticness": (0.0, 1.0),
    "instrumentalness": (0.0, 1.0),
    "liveness": (0.0, 1.0),
    "valence": (0.0, 1.0),
    "tempo": (0.0, 250.0),
}

REQUIRED_COLUMNS: list[str] = [
    "track_id",
    "track_name",
    "artists",
    "popularity",
    "duration_ms",
    *AUDIO_FEATURES,
    "track_genre",
]

OPTIONAL_COLUMNS: list[str] = ["album_name", "explicit"]

KEEP_COLUMNS: list[str] = [
    "track_id",
    "track_name",
    "artists",
    "album_name",
    "track_genre",
    "popularity",
    "duration_ms",
    "explicit",
    *AUDIO_FEATURES,
]

STRING_COLUMNS: list[str] = ["track_id", "track_name", "artists", "album_name", "track_genre"]
ESSENTIAL_COLUMNS: list[str] = [*REQUIRED_COLUMNS]

# Song rows below this count are excluded from the classification dataset so a
# stratified train/test split remains meaningful. Reported in the UI.
MIN_CLASS_SAMPLES = 10

# Deterministic duplicate-ID selection rule, documented for clustering and
# recommendation (see build_unique_tracks).
UNIQUE_TRACK_SELECTION_RULE = (
    "For repeated track_id rows: keep the highest-popularity row, breaking ties "
    "with the original file order (stable sort)."
)


# ── Exceptions ────────────────────────────────────────────────────────────────


class DatasetError(Exception):
    """Base class for dataset problems that the UI can present to the user."""


class DatasetFileNotFoundError(DatasetError, FileNotFoundError):
    """Raised when the Kaggle CSV cannot be located."""


class DatasetValidationError(DatasetError, ValueError):
    """Raised when the CSV exists but does not satisfy the expected schema."""


# ── Path resolution / signature ───────────────────────────────────────────────


def dataset_candidates(path: str | os.PathLike[str] | None = None) -> list[Path]:
    """Return the candidate dataset paths in resolution order."""
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path).expanduser())
    env_path = os.environ.get(DATASET_ENV_VAR)
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.extend(
        PROJECT_ROOT / name for name in (DATASET_FILENAME, *ALTERNATE_DATASET_FILENAMES)
    )
    return candidates


def missing_dataset_message(path: str | os.PathLike[str] | None = None) -> str:
    """Actionable message shown when the Kaggle CSV is unavailable."""
    candidates = dataset_candidates(path)
    expected = "\n".join(f"  • {p}" for p in candidates)
    return (
        "The Kaggle 'Spotify Tracks Dataset' could not be found.\n\n"
        "Expected file (first match wins):\n"
        f"{expected}\n\n"
        f"Download it from {KAGGLE_DATASET_URL} and place the CSV at "
        f"'{PROJECT_ROOT / DATASET_FILENAME}', or set the "
        f"{DATASET_ENV_VAR} environment variable to its absolute path.\n\n"
        "The original four dashboard pages do not need this file and keep working."
    )


def resolve_dataset_path(
    path: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve the Kaggle CSV path.

    An explicitly supplied ``path`` is authoritative: if it does not exist the
    function raises instead of silently falling back to another copy.

    Raises
    ------
    DatasetFileNotFoundError
        If the requested/candidate path does not exist.
    """
    if path is not None:
        explicit = Path(path).expanduser()
        if explicit.is_file():
            return explicit.resolve()
        raise DatasetFileNotFoundError(missing_dataset_message(path))

    for candidate in dataset_candidates():
        if candidate.is_file():
            return candidate.resolve()
    raise DatasetFileNotFoundError(missing_dataset_message())


def dataset_available(path: str | os.PathLike[str] | None = None) -> bool:
    """Return True when a candidate dataset file exists (no read performed)."""
    try:
        resolve_dataset_path(path)
    except DatasetFileNotFoundError:
        return False
    return True


def dataset_signature(path: str | os.PathLike[str] | None = None) -> str:
    """Lightweight dataset fingerprint: resolved path + size + mtime.

    Used as a Streamlit cache key so caches invalidate when the CSV changes
    without re-hashing the whole file on every rerun.
    """
    resolved = resolve_dataset_path(path)
    stat = resolved.stat()
    return f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}"


# ── Reading and cleaning ──────────────────────────────────────────────────────


def load_raw_dataset(
    path: str | os.PathLike[str] | None = None,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Read the Kaggle CSV without modifying it on disk."""
    resolved = resolve_dataset_path(path)
    options: dict[str, Any] = {"low_memory": False}
    options.update(read_csv_kwargs)
    try:
        raw = pd.read_csv(resolved, **options)
    except pd.errors.EmptyDataError as exc:  # pragma: no cover - defensive
        raise DatasetValidationError(
            f"The dataset file '{resolved}' is empty. Re-download it from "
            f"{KAGGLE_DATASET_URL}."
        ) from exc
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise DatasetValidationError(
            f"Could not parse '{resolved}' as a CSV file: {exc}. "
            "Re-download the dataset and verify the file is intact."
        ) from exc
    return raw


def _coerce_explicit(series: pd.Series) -> pd.Series:
    """Normalise boolean-like `explicit` values, defaulting unknown to False."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean").fillna(False).astype(bool)
    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "t": True,
        "false": False,
        "0": False,
        "no": False,
        "f": False,
    }
    cleaned = series.astype("string").str.strip().str.lower().map(mapping)
    return cleaned.fillna(False).astype(bool)


def clean_dataset(
    raw: pd.DataFrame,
    *,
    bounded_tolerance: float = 1e-3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and clean a raw Kaggle DataFrame.

    The function never mutates its input and never writes to disk.

    Returns
    -------
    (cleaned_df, quality_summary)
        ``quality_summary`` contains the audit counts required by the PRD.
    """
    if not isinstance(raw, pd.DataFrame):  # pragma: no cover - defensive
        raise DatasetValidationError("Expected a pandas DataFrame for the Kaggle data.")

    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise DatasetValidationError(
            "The Kaggle CSV is missing required column(s): "
            + ", ".join(sorted(missing))
            + f". Re-download the dataset from {KAGGLE_DATASET_URL}."
        )

    summary: dict[str, Any] = {
        "source_path": None,
        "source_columns": [str(c) for c in raw.columns],
        "raw_rows": int(len(raw)),
        "bounded_tolerance": float(bounded_tolerance),
    }

    df = raw.copy()

    # Optional metadata is allowed to be absent or null.
    if "album_name" not in df.columns:
        df["album_name"] = pd.NA
    if "explicit" not in df.columns:
        df["explicit"] = False

    # Ignore unrelated source columns (Unnamed: 0, key, mode, time_signature...).
    df = df.loc[:, KEEP_COLUMNS].copy()

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    summary["duplicate_rows_removed"] = int(before - len(df))

    # Strip string metadata; treat blank strings as missing.
    for column in STRING_COLUMNS:
        stripped = df[column].astype("string").str.strip()
        df[column] = stripped.mask(stripped == "")

    # Coerce numeric expectations; invalid text becomes NaN and is handled below.
    for column in ["popularity", "duration_ms", *AUDIO_FEATURES]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["explicit"] = _coerce_explicit(df["explicit"])

    # Rows missing an essential field cannot be used for any task.
    missing_mask = df[ESSENTIAL_COLUMNS].isna().any(axis=1)
    summary["missing_required_removed"] = int(missing_mask.sum())
    df = df.loc[~missing_mask].copy()

    # Constraint checks. Invalid rows are removed (never silently clamped).
    audio = df[AUDIO_FEATURES].to_numpy(dtype="float64")
    finite_mask = np.isfinite(audio).all(axis=1)

    bounded_index = [AUDIO_FEATURES.index(feature) for feature in BOUNDED_AUDIO_FEATURES]
    bounded_values = audio[:, bounded_index]
    bounded_mask = (
        (bounded_values >= -bounded_tolerance)
        & (bounded_values <= 1.0 + bounded_tolerance)
    ).all(axis=1)

    popularity_mask = df["popularity"].between(0, 100).to_numpy()
    duration_mask = (df["duration_ms"] > 0).to_numpy()

    valid_mask = finite_mask & bounded_mask & popularity_mask & duration_mask
    summary["invalid_rows_removed"] = int((~valid_mask).sum())
    summary["invalid_breakdown"] = {
        "non_finite_features": int((~finite_mask).sum()),
        "bounded_feature_out_of_range": int((~bounded_mask).sum()),
        "popularity_out_of_range": int((~popularity_mask).sum()),
        "non_positive_duration": int((~duration_mask).sum()),
    }
    df = df.loc[valid_mask].copy()

    if df.empty:
        raise DatasetValidationError(
            "Every row was removed during validation, so there is nothing to "
            "model. Verify that the CSV is the Kaggle 'Spotify Tracks Dataset' "
            f"from {KAGGLE_DATASET_URL}."
        )

    # Fill optional metadata after the quality audit so it stays visible.
    summary["missing_album_rows"] = int(df["album_name"].isna().sum())
    df["album_name"] = df["album_name"].fillna("Unknown album")
    df["explicit"] = df["explicit"].fillna(False).astype(bool)

    df = df.reset_index(drop=True)
    for column in STRING_COLUMNS:
        df[column] = df[column].astype(str)
    df["popularity"] = df["popularity"].astype(int)
    df["duration_ms"] = df["duration_ms"].astype("int64")

    summary.update(build_data_audit(df))
    summary["dropped_rows_total"] = int(summary["raw_rows"] - len(df))
    return df, summary


def build_data_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Compute the dataset audit numbers required by the PRD (Section 3.6)."""
    if df.empty:
        raise DatasetValidationError("Cannot audit an empty dataset.")

    id_counts = df["track_id"].value_counts()
    genres_per_id = df.groupby("track_id")["track_genre"].nunique()
    conflicting_ids = genres_per_id[genres_per_id > 1]

    feature_summary: dict[str, dict[str, float | int]] = {}
    for feature in AUDIO_FEATURES:
        series = df[feature]
        feature_summary[feature] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mean": float(series.mean()),
            "missing": int(series.isna().sum()),
        }

    rows_per_genre = {
        str(genre): int(count) for genre, count in df["track_genre"].value_counts().items()
    }

    return {
        "cleaned_rows": int(len(df)),
        "unique_track_ids": int(df["track_id"].nunique()),
        "duplicate_id_count": int((id_counts > 1).sum()),
        "duplicate_id_rows": int(id_counts[id_counts > 1].sum()),
        "conflicting_id_count": int(len(conflicting_ids)),
        "conflicting_id_rows": int(df["track_id"].isin(conflicting_ids.index).sum()),
        "genre_count": int(df["track_genre"].nunique()),
        "rows_per_genre": rows_per_genre,
        "feature_summary": feature_summary,
    }


# ── Task-specific datasets ────────────────────────────────────────────────────


def build_unique_tracks(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicates to one row per ``track_id``.

    Selection rule: highest popularity first, then stable original file order.
    """
    if df.empty:
        raise DatasetValidationError("No tracks are available to collapse.")

    ordered = df.sort_values(
        ["track_id", "popularity"],
        ascending=[True, False],
        kind="mergesort",
    )
    unique = ordered.drop_duplicates(subset=["track_id"], keep="first")
    return unique.reset_index(drop=True)


def build_unique_track_summary(
    df: pd.DataFrame, unique: pd.DataFrame
) -> dict[str, int]:
    """Describe how many rows the unique-track policy collapsed."""
    return {
        "rows_before_collapse": int(len(df)),
        "unique_tracks": int(len(unique)),
        "collapsed_rows": int(len(df) - len(unique)),
        "conflicting_genre_ids": int(
            df.groupby("track_id")["track_genre"].nunique().gt(1).sum()
        ),
    }


def build_classification_dataset(
    df: pd.DataFrame,
    *,
    min_class_samples: int = MIN_CLASS_SAMPLES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the leakage-safe classification dataset.

    * one row per ``track_id``;
    * IDs whose rows disagree on ``track_genre`` are excluded entirely
      (label ambiguity, potential leakage);
    * classes with fewer than ``min_class_samples`` rows are excluded and
      reported, so a stratified split stays meaningful.
    """
    if df.empty:
        raise DatasetValidationError("No tracks are available for classification.")

    genres_per_id = df.groupby("track_id")["track_genre"].nunique()
    conflicting_ids = genres_per_id[genres_per_id > 1].index
    conflicting_rows = int(df["track_id"].isin(conflicting_ids).sum())

    usable = df.loc[~df["track_id"].isin(conflicting_ids)].copy()
    unique_all = build_unique_tracks(usable)

    class_counts = unique_all["track_genre"].value_counts()
    rare_classes = class_counts[class_counts < max(2, int(min_class_samples))]
    excluded_classes = {str(k): int(v) for k, v in rare_classes.items()}

    if excluded_classes:
        unique = unique_all.loc[
            ~unique_all["track_genre"].isin(rare_classes.index)
        ].reset_index(drop=True)
    else:
        unique = unique_all.reset_index(drop=True)

    if unique.empty:
        raise DatasetValidationError(
            "No genre class has enough tracks to train a classifier. "
            f"Lower min_class_samples (currently {min_class_samples}) or use "
            "a larger dataset."
        )

    summary: dict[str, Any] = {
        "source_rows": int(len(df)),
        "conflicting_ids_excluded": int(len(conflicting_ids)),
        "conflicting_rows_excluded": conflicting_rows,
        "rows_after_conflict_exclusion": int(len(usable)),
        "rows_after_unique": int(len(unique_all)),
        "classification_rows": int(len(unique)),
        "class_count": int(unique["track_genre"].nunique()),
        "excluded_class_count": int(len(excluded_classes)),
        "excluded_classes": excluded_classes,
        "min_class_samples": int(min_class_samples),
        "unique_track_selection": UNIQUE_TRACK_SELECTION_RULE,
    }
    return unique, summary


# ── Cached Streamlit entry point ──────────────────────────────────────────────


@st.cache_data(show_spinner=False, max_entries=3)
def _load_and_clean_cached(signature: str, path_str: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cached read+clean keyed by the file signature (see dataset_signature)."""
    del signature  # cache key only; keeps the signature explicit in call sites
    raw = load_raw_dataset(path_str)
    return clean_dataset(raw)


def load_kaggle_dataset(
    path: str | os.PathLike[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Load the cleaned Kaggle dataset with Streamlit caching.

    Returns
    -------
    (cleaned_df, quality_summary, dataset_signature)

    Raises
    ------
    DatasetFileNotFoundError, DatasetValidationError
        Both carry user-facing, actionable messages.
    """
    resolved = resolve_dataset_path(path)
    signature = dataset_signature(resolved)
    df, summary = _load_and_clean_cached(signature, str(resolved))
    summary = dict(summary)
    summary["source_path"] = str(resolved)
    # Cache entries are treated as immutable by Streamlit; hand out a copy so
    # presentation columns added in pages can never mutate cached data.
    return df.copy(), summary, signature


__all__ = [
    "AUDIO_FEATURES",
    "BOUNDED_AUDIO_FEATURES",
    "DATASET_ATTRIBUTION",
    "DATASET_ENV_VAR",
    "DATASET_FILENAME",
    "DISPLAY_FEATURE_BOUNDS",
    "DatasetError",
    "DatasetFileNotFoundError",
    "DatasetValidationError",
    "KAGGLE_DATASET_URL",
    "KEEP_COLUMNS",
    "MIN_CLASS_SAMPLES",
    "PIPELINE_VERSION",
    "REQUIRED_COLUMNS",
    "UNIQUE_TRACK_SELECTION_RULE",
    "build_classification_dataset",
    "build_data_audit",
    "build_unique_track_summary",
    "build_unique_tracks",
    "clean_dataset",
    "dataset_available",
    "dataset_signature",
    "load_kaggle_dataset",
    "load_raw_dataset",
    "missing_dataset_message",
    "resolve_dataset_path",
]
