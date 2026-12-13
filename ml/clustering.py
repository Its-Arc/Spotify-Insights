"""
K-Means mood clustering with PCA visualisation and heuristic mood labels.

Design notes
------------
* K-Means is fitted on **standardised** audio features (``StandardScaler``).
* Cluster centres are therefore in standardised space. Before any mood rule
  compares a centre with raw thresholds (e.g. energy >= 0.65) the centres are
  inverse-transformed with ``scaler.inverse_transform`` — see
  :func:`get_original_centers`.
* PCA is used only to project tracks to two dimensions for the scatter plot.
  It never feeds the clustering model.
* Mood labels are hand-authored heuristics over cluster averages. They are not
  Spotify labels, emotion detection, or psychological measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from load_kaggle_data import AUDIO_FEATURES

RANDOM_STATE = 42
KMEANS_N_INIT = 10
ELBOW_K_RANGE: tuple[int, ...] = tuple(range(2, 11))
ELBOW_SAMPLE_SIZE = 15_000
PCA_SAMPLE_SIZE = 12_000
SILHOUETTE_SAMPLE_SIZE = 3_000
MIN_CLUSTERS = 2
MAX_CLUSTERS = 6
DEFAULT_CLUSTERS = 4

#: Bumped when the clustering/PCA configuration changes, so cached model
#: objects (keyed by this string) are invalidated.
MODEL_VERSION = "kmeans-pca-v1"

#: Raw-unit thresholds used by the heuristic mood rules (documented, tunable).
MOOD_THRESHOLDS: dict[str, float] = {
    "high_energy": 0.65,
    "danceable": 0.60,
    "low_valence": 0.40,
    "positive_valence": 0.55,
}

#: Features displayed in the cluster profile chart (raw units).
PROFILE_FEATURES: list[str] = [
    "energy",
    "danceability",
    "valence",
    "acousticness",
    "instrumentalness",
]

MOOD_METHOD_NOTE = (
    "K-Means groups tracks by the nine selected audio features. Cluster names are "
    "hand-written heuristics derived from original-scale cluster averages "
    "(energy, danceability, valence). They are not Spotify genres, emotion "
    "detection, or a measure of how a listener feels."
)


# ── Result containers ─────────────────────────────────────────────────────────


@dataclass
class KMeansResult:
    """A fitted K-Means model plus everything needed to explain it."""

    model: KMeans
    scaler: StandardScaler
    labels: np.ndarray
    original_centers: pd.DataFrame
    mood_labels: dict[int, str]
    n_clusters: int
    n_tracks: int
    inertia: float
    feature_names: list[str]


@dataclass
class PCAResult:
    """Two-dimensional PCA projection of a deterministic sample."""

    coords: pd.DataFrame
    explained_variance_ratio: list[float]
    sample_size: int
    n_tracks_total: int


@dataclass
class MoodAnalysis:
    """Everything the Mood Clusters page renders for one ``K``."""

    n_clusters: int
    n_tracks: int
    model: KMeans
    scaler: StandardScaler
    labels: np.ndarray
    original_centers: pd.DataFrame
    mood_labels: dict[int, str]
    profile: pd.DataFrame
    pca: PCAResult
    silhouette: float | None
    silhouette_sample_size: int
    sample_tracks: pd.DataFrame
    inertia: float


# ── Helpers ───────────────────────────────────────────────────────────────────


def prepare_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return the audio-feature matrix in the canonical ``AUDIO_FEATURES`` order."""
    missing = [feature for feature in AUDIO_FEATURES if feature not in df.columns]
    if missing:
        raise ValueError(
            "Cluster input is missing audio feature column(s): " + ", ".join(missing)
        )
    matrix = df.loc[:, AUDIO_FEATURES].to_numpy(dtype="float64")
    if matrix.size == 0:
        raise ValueError("Cluster input contains no rows.")
    if not np.isfinite(matrix).all():
        raise ValueError("Cluster input contains non-finite audio feature values.")
    return matrix


def validate_n_clusters(n_clusters: int, n_samples: int) -> int:
    """Validate a requested cluster count against the available rows."""
    if not isinstance(n_clusters, (int, np.integer)):
        raise TypeError("n_clusters must be an integer.")
    n_clusters = int(n_clusters)
    if n_clusters < MIN_CLUSTERS:
        raise ValueError(f"n_clusters must be at least {MIN_CLUSTERS}.")
    if n_samples < MIN_CLUSTERS:
        raise ValueError("Not enough tracks to form clusters.")
    if n_clusters >= n_samples:
        raise ValueError(
            f"n_clusters ({n_clusters}) must be smaller than the number of tracks "
            f"({n_samples})."
        )
    return n_clusters


def sample_tracks(
    df: pd.DataFrame,
    sample_size: int,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Deterministic ``DataFrame.sample`` capped at ``sample_size`` rows."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")
    n = min(int(sample_size), len(df))
    return df.sample(n=n, random_state=random_state).reset_index(drop=True)


def get_original_centers(model: KMeans, scaler: StandardScaler) -> pd.DataFrame:
    """Inverse-transform cluster centres back to original audio-feature units."""
    if len(model.cluster_centers_) == 0:
        raise ValueError("The K-Means model has no cluster centres.")
    raw = scaler.inverse_transform(model.cluster_centers_)
    centers = pd.DataFrame(raw, columns=AUDIO_FEATURES)
    centers.index = pd.RangeIndex(len(centers), name="cluster")
    return centers


# ── K-Means ───────────────────────────────────────────────────────────────────


def compute_inertias(
    df: pd.DataFrame,
    k_values: Sequence[int] = ELBOW_K_RANGE,
    sample_size: int = ELBOW_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
    n_init: int = KMEANS_N_INIT,
) -> pd.DataFrame:
    """Inertia for each K on a deterministic sample (elbow diagnostic).

    Returns a DataFrame with ``k``, ``inertia`` and ``sample_size`` columns.
    The elbow is a diagnostic, not an automatic proof of the best K.
    """
    sample = sample_tracks(df, sample_size, random_state=random_state)
    matrix = prepare_feature_matrix(sample)
    scaled = StandardScaler().fit_transform(matrix)

    rows: list[dict[str, float | int]] = []
    for k in k_values:
        k = int(k)
        if k < MIN_CLUSTERS or k >= len(sample):
            continue
        model = KMeans(
            n_clusters=k,
            random_state=random_state,
            n_init=n_init,
        ).fit(scaled)
        rows.append(
            {"k": k, "inertia": float(model.inertia_), "sample_size": int(len(sample))}
        )
    if not rows:  # pragma: no cover - defensive
        raise ValueError("No valid K values were supplied for the elbow analysis.")
    return pd.DataFrame(rows)


def train_kmeans(
    df: pd.DataFrame,
    n_clusters: int = DEFAULT_CLUSTERS,
    random_state: int = RANDOM_STATE,
    n_init: int = KMEANS_N_INIT,
) -> KMeansResult:
    """Fit the final K-Means model on the full clustering dataset."""
    matrix = prepare_feature_matrix(df)
    n_clusters = validate_n_clusters(n_clusters, len(matrix))

    scaler = StandardScaler().fit(matrix)
    scaled = scaler.transform(matrix)
    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init,
    ).fit(scaled)

    centers = get_original_centers(model, scaler)
    labels = model.labels_.astype(int)

    return KMeansResult(
        model=model,
        scaler=scaler,
        labels=labels,
        original_centers=centers,
        mood_labels=assign_mood_labels(centers),
        n_clusters=n_clusters,
        n_tracks=int(len(matrix)),
        inertia=float(model.inertia_),
        feature_names=list(AUDIO_FEATURES),
    )


def predict_clusters(
    df: pd.DataFrame,
    scaler: StandardScaler,
    model: KMeans,
) -> np.ndarray:
    """Assign clusters to arbitrary rows using the fitted scaler and model."""
    matrix = prepare_feature_matrix(df)
    return model.predict(scaler.transform(matrix)).astype(int)


# ── Heuristic mood labelling (original-scale centres) ────────────────────────


def _classify_center(center: pd.Series) -> tuple[str, str]:
    """Map one *original-scale* centroid to (friendly name, description)."""
    energy = float(center["energy"])
    danceability = float(center["danceability"])
    valence = float(center["valence"])

    if energy >= MOOD_THRESHOLDS["high_energy"] and danceability >= MOOD_THRESHOLDS["danceable"]:
        return "Party", "High-energy / Danceable"
    if energy >= MOOD_THRESHOLDS["high_energy"]:
        return "Intense", "High-energy / Less-danceable"
    if valence < MOOD_THRESHOLDS["low_valence"]:
        return "Melancholic", "Low-energy / Low-valence"
    if valence >= MOOD_THRESHOLDS["positive_valence"]:
        return "Chill", "Calm / Positive"
    return "Balanced", "Balanced / Mixed"


def assign_mood_labels(centers: pd.DataFrame) -> dict[int, str]:
    """Assign stable, human-readable heuristic labels to cluster centres.

    ``centers`` must contain **original-scale** audio features (the output of
    :func:`get_original_centers`). Comparing standardised centres with raw
    thresholds would silently mislabel every cluster.
    """
    required = {"energy", "danceability", "valence"}
    missing = required.difference(centers.columns)
    if missing:
        raise ValueError(
            "Mood labels require original-scale centre columns: "
            + ", ".join(sorted(missing))
        )

    labels: dict[int, str] = {}
    friendly_by_cluster: dict[int, str] = {}
    for cluster_id, center in centers.iterrows():
        friendly, description = _classify_center(center)
        labels[int(cluster_id)] = f"{friendly} — {description}"
        friendly_by_cluster[int(cluster_id)] = friendly

    # Differentiate clusters that land on the same heuristic description so no
    # two clusters ever share an identical display label.
    groups: dict[str, list[int]] = {}
    for cluster_id, label in labels.items():
        groups.setdefault(label, []).append(cluster_id)

    for label, cluster_ids in groups.items():
        if len(cluster_ids) == 1:
            continue
        ranked = sorted(
            cluster_ids,
            key=lambda cid: (
                -float(centers.loc[cid, "valence"]),
                -float(centers.loc[cid, "energy"]),
                cid,
            ),
        )
        for rank, cluster_id in enumerate(ranked):
            if rank == 0:
                suffix = "brighter"
            elif rank == len(ranked) - 1:
                suffix = "darker"
            else:
                suffix = f"variant {rank + 1}"
            labels[cluster_id] = f"{label} · {suffix}"

    return labels


def describe_cluster(center: pd.Series) -> str:
    """One-line, original-unit description used on cluster cards."""
    return (
        f"energy {center['energy']:.2f} · danceability {center['danceability']:.2f} · "
        f"valence {center['valence']:.2f} · acousticness {center['acousticness']:.2f}"
    )


# ── PCA visualisation ────────────────────────────────────────────────────────


def get_pca_coords(
    df: pd.DataFrame,
    scaler: StandardScaler,
    model: KMeans,
    sample_size: int = PCA_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> PCAResult:
    """Project a deterministic sample to two PCA dimensions.

    The sample is transformed with the *same* scaler used for K-Means, but the
    resulting coordinates are only a 2D visualisation of the original
    nine-dimensional clustering.
    """
    sample = sample_tracks(df, sample_size, random_state=random_state)
    matrix = prepare_feature_matrix(sample)
    scaled = scaler.transform(matrix)

    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(scaled)
    clusters = model.predict(scaled).astype(int)

    metadata_columns = [
        column
        for column in ("track_id", "track_name", "artists", "track_genre")
        if column in sample.columns
    ]
    frame = sample.loc[:, metadata_columns].copy()
    frame["cluster"] = clusters
    frame["PC1"] = coords[:, 0]
    frame["PC2"] = coords[:, 1]

    return PCAResult(
        coords=frame,
        explained_variance_ratio=[float(v) for v in pca.explained_variance_ratio_],
        sample_size=int(len(frame)),
        n_tracks_total=int(len(df)),
    )


# ── Cluster profiles and samples ─────────────────────────────────────────────


def get_cluster_profile(
    df: pd.DataFrame,
    labels: np.ndarray,
    mood_labels: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Per-cluster counts, shares, mean audio features and top genres.

    Counts are based on the **full** clustering dataset, never a PCA sample.
    """
    if len(labels) != len(df):
        raise ValueError("labels length must match the clustering dataframe.")
    if df.empty:
        raise ValueError("Cannot profile an empty dataset.")

    work = df.copy()
    work["cluster"] = np.asarray(labels, dtype=int)

    aggregations = {feature: "mean" for feature in AUDIO_FEATURES}
    aggregations["track_id"] = "size"
    profile = work.groupby("cluster").agg(aggregations).reset_index()
    profile = profile.rename(columns={"track_id": "count"})

    profile["share"] = profile["count"] / profile["count"].sum()
    if mood_labels is not None:
        profile["mood"] = profile["cluster"].map(mood_labels)
    else:
        profile["mood"] = profile["cluster"].map(lambda c: f"Cluster {int(c) + 1}")

    top_genres = (
        work.groupby("cluster")["track_genre"]
        .apply(lambda s: ", ".join(s.value_counts().head(3).index))
        .rename("top_genres")
    )
    profile = profile.merge(top_genres, on="cluster", how="left")
    return profile.sort_values("cluster").reset_index(drop=True)


def sample_cluster_tracks(
    df: pd.DataFrame,
    labels: np.ndarray,
    per_cluster: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Deterministic random sample of up to ``per_cluster`` tracks per cluster."""
    if len(labels) != len(df):
        raise ValueError("labels length must match the clustering dataframe.")

    work = df.copy()
    work["cluster"] = np.asarray(labels, dtype=int)

    frames: list[pd.DataFrame] = []
    for _, group in work.groupby("cluster"):
        n = min(int(per_cluster), len(group))
        frames.append(group.sample(n=n, random_state=random_state))
    sampled = pd.concat(frames, ignore_index=True)
    return sampled.sort_values(["cluster", "track_name"]).reset_index(drop=True)


def compute_silhouette_sample(
    df: pd.DataFrame,
    scaler: StandardScaler,
    model: KMeans,
    sample_size: int = SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[float | None, int]:
    """Sample-based silhouette score for the selected K (None when undefined)."""
    sample = sample_tracks(df, sample_size, random_state=random_state)
    if len(sample) <= model.n_clusters:
        return None, int(len(sample))

    matrix = prepare_feature_matrix(sample)
    scaled = scaler.transform(matrix)
    labels = model.predict(scaled)
    if len(np.unique(labels)) < 2:
        return None, int(len(sample))

    score = float(silhouette_score(scaled, labels, metric="euclidean"))
    return score, int(len(sample))


# ── Aggregation used by the page ─────────────────────────────────────────────


def build_mood_analysis(
    df: pd.DataFrame,
    n_clusters: int = DEFAULT_CLUSTERS,
    *,
    pca_sample_size: int = PCA_SAMPLE_SIZE,
    silhouette_sample_size: int = SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> MoodAnalysis:
    """Fit K-Means and prepare every artefact the Mood Clusters page needs."""
    result = train_kmeans(df, n_clusters=n_clusters, random_state=random_state)

    profile = get_cluster_profile(df, result.labels, result.mood_labels)
    pca = get_pca_coords(
        df,
        result.scaler,
        result.model,
        sample_size=pca_sample_size,
        random_state=random_state,
    )
    sample_tracks_df = sample_cluster_tracks(
        df, result.labels, per_cluster=5, random_state=random_state
    )
    silhouette, silhouette_n = compute_silhouette_sample(
        df,
        result.scaler,
        result.model,
        sample_size=silhouette_sample_size,
        random_state=random_state,
    )

    return MoodAnalysis(
        n_clusters=result.n_clusters,
        n_tracks=result.n_tracks,
        model=result.model,
        scaler=result.scaler,
        labels=result.labels,
        original_centers=result.original_centers,
        mood_labels=result.mood_labels,
        profile=profile,
        pca=pca,
        silhouette=silhouette,
        silhouette_sample_size=silhouette_n,
        sample_tracks=sample_tracks_df,
        inertia=result.inertia,
    )


__all__ = [
    "DEFAULT_CLUSTERS",
    "ELBOW_K_RANGE",
    "ELBOW_SAMPLE_SIZE",
    "MAX_CLUSTERS",
    "MIN_CLUSTERS",
    "MODEL_VERSION",
    "MOOD_METHOD_NOTE",
    "MOOD_THRESHOLDS",
    "MoodAnalysis",
    "PCAResult",
    "PROFILE_FEATURES",
    "RANDOM_STATE",
    "assign_mood_labels",
    "build_mood_analysis",
    "compute_inertias",
    "compute_silhouette_sample",
    "describe_cluster",
    "get_cluster_profile",
    "get_original_centers",
    "get_pca_coords",
    "predict_clusters",
    "prepare_feature_matrix",
    "sample_cluster_tracks",
    "sample_tracks",
    "train_kmeans",
    "validate_n_clusters",
]
