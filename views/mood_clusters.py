"""
Mood Clusters page — K-Means grouping of tracks by audio-feature profile.
"""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chart_theme import BORDER, SPOTIFY_GREEN, TEXT_SECONDARY, axis_style, base_layout
from load_kaggle_data import (
    AUDIO_FEATURES,
    PIPELINE_VERSION,
    build_unique_track_summary,
    build_unique_tracks,
    load_kaggle_dataset,
)
from ml.clustering import (
    DEFAULT_CLUSTERS,
    ELBOW_SAMPLE_SIZE,
    MAX_CLUSTERS,
    MIN_CLUSTERS,
    MODEL_VERSION,
    PROFILE_FEATURES,
    MoodAnalysis,
    build_mood_analysis,
    compute_inertias,
    describe_cluster,
)
from views.ml_common import (
    insight_card,
    kpi_card,
    load_ml_dataset,
    render_page_header,
    section,
)

CLUSTER_COLORS = ["#1DB954", "#509BF5", "#B49BC8", "#F59B0D", "#E91429", "#4DD886"]
PROFILE_COLORS = ["#1DB954", "#1ed760", "#509BF5", "#B49BC8", "#F59B0D"]


# ── Cached, sig-keyed computations ───────────────────────────────────────────


@st.cache_data(show_spinner=False, max_entries=2)
def _elbow_table(
    signature: str, pipeline_version: str, model_version: str
) -> pd.DataFrame:
    """Elbow inertia table for the dataset behind ``signature``."""
    del signature, pipeline_version, model_version  # cache key only
    df, _, _ = load_kaggle_dataset()
    return compute_inertias(build_unique_tracks(df))


@st.cache_resource(show_spinner=False, max_entries=6)
def _mood_analysis(
    signature: str, pipeline_version: str, model_version: str, n_clusters: int
) -> MoodAnalysis:
    """Cached K-Means + PCA + profile bundle for one K."""
    del signature, pipeline_version, model_version  # cache key only
    df, _, _ = load_kaggle_dataset()
    return build_mood_analysis(build_unique_tracks(df), n_clusters=n_clusters)


# ── Chart builders ───────────────────────────────────────────────────────────


def _elbow_chart(elbow: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=elbow["k"],
            y=elbow["inertia"],
            mode="lines+markers",
            line=dict(color=SPOTIFY_GREEN, width=3),
            marker=dict(size=8, color=SPOTIFY_GREEN, line=dict(width=1, color="#0b0b0b")),
            hovertemplate="K = %{x}<br>Inertia: %{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(**base_layout(height=300))
    fig.update_xaxes(**axis_style("Number of clusters (K)"), dtick=1)
    fig.update_yaxes(**axis_style("Inertia (within-cluster sum of squares)"))
    return fig


def _pca_chart(analysis: MoodAnalysis) -> go.Figure:
    coords = analysis.pca.coords
    fig = go.Figure()
    for index, cluster_id in enumerate(sorted(analysis.mood_labels)):
        part = coords.loc[coords["cluster"] == cluster_id]
        fig.add_trace(
            go.Scattergl(
                x=part["PC1"],
                y=part["PC2"],
                mode="markers",
                name=analysis.mood_labels[cluster_id],
                marker=dict(
                    size=5,
                    color=CLUSTER_COLORS[index % len(CLUSTER_COLORS)],
                    opacity=0.62,
                    line=dict(width=0),
                ),
                customdata=list(
                    zip(part["track_name"], part["artists"], part["track_genre"])
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>%{customdata[1]}"
                    "<br>%{customdata[2]}<extra>%{fullData.name}</extra>"
                ),
            )
        )

    variance = analysis.pca.explained_variance_ratio
    fig.update_layout(**base_layout(height=520))
    fig.update_xaxes(**axis_style(f"PC1 ({variance[0] * 100:.1f}% variance)"))
    fig.update_yaxes(**axis_style(f"PC2 ({variance[1] * 100:.1f}% variance)"))
    return fig


def _profile_chart(profile: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for index, feature in enumerate(PROFILE_FEATURES):
        fig.add_trace(
            go.Bar(
                x=profile["mood"],
                y=profile[feature],
                name=feature.replace("_", " ").title(),
                marker=dict(color=PROFILE_COLORS[index % len(PROFILE_COLORS)], line=dict(width=0)),
                hovertemplate="<b>%{x}</b><br>Mean " + feature + ": %{y:.3f}<extra></extra>",
            )
        )
    fig.update_layout(**base_layout(height=360, barmode="group"))
    fig.update_xaxes(**axis_style("Mood cluster"))
    fig.update_xaxes(tickfont=dict(size=10, color=TEXT_SECONDARY))
    fig.update_yaxes(**axis_style("Mean value (0–1)"), range=[0, 1])
    return fig


# ── Page ─────────────────────────────────────────────────────────────────────


def render_mood_clusters() -> None:
    """Render the Mood Clusters page."""
    render_page_header(
        "🎨 Mood Clusters",
        "Discover hidden mood patterns in 114,000+ Spotify tracks using K-Means "
        "clustering on audio features.",
    )

    df, _quality, signature = load_ml_dataset()
    unique = build_unique_tracks(df)
    collapse = build_unique_track_summary(df, unique)

    cols = st.columns(4)
    with cols[0]:
        kpi_card("🎵", f"{len(unique):,}", "Unique Tracks")
    with cols[1]:
        kpi_card("🎚️", str(len(AUDIO_FEATURES)), "Audio Features")
    with cols[2]:
        kpi_card("🏷️", f"{unique['track_genre'].nunique():,}", "Genre Labels (metadata)")
    with cols[3]:
        kpi_card("🧹", f"{collapse['collapsed_rows']:,}", "Duplicate Rows Collapsed")

    # ── Elbow diagnostic ─────────────────────────────────────────────────────
    section("Finding a Useful K — Elbow Method")
    st.caption(
        f"K-Means inertia for K = {MIN_CLUSTERS}–10 on a deterministic sample of up to "
        f"{ELBOW_SAMPLE_SIZE:,} unique tracks. The elbow is a diagnostic to guide the "
        "choice of K, not an automatic answer."
    )
    with st.spinner("Computing the elbow curve…"):
        elbow = _elbow_table(signature, PIPELINE_VERSION, MODEL_VERSION)
    st.plotly_chart(_elbow_chart(elbow), width="stretch", config={"displayModeBar": False})

    # ── Cluster model ────────────────────────────────────────────────────────
    section("Cluster Model")
    k = st.slider(
        "Number of mood clusters",
        min_value=MIN_CLUSTERS,
        max_value=MAX_CLUSTERS,
        value=DEFAULT_CLUSTERS,
        step=1,
        key="mood_cluster_k",
        help="Changing K retrieves (or trains) the cached model for that K; the model is not refitted on unrelated widget changes.",
    )

    with st.spinner(f"Fitting K-Means with K = {k}…"):
        analysis = _mood_analysis(signature, PIPELINE_VERSION, MODEL_VERSION, k)

    summary_cols = st.columns(3)
    with summary_cols[0]:
        kpi_card("🎯", str(analysis.n_clusters), "Clusters Selected")
    with summary_cols[1]:
        kpi_card("🎵", f"{analysis.n_tracks:,}", "Tracks in Final Fit")
    with summary_cols[2]:
        if analysis.silhouette is None:
            kpi_card("📐", "n/a", "Silhouette (undefined)")
        else:
            kpi_card(
                "📐",
                f"{analysis.silhouette:.3f}",
                f"Silhouette (n={analysis.silhouette_sample_size:,})",
            )

    # ── PCA map ──────────────────────────────────────────────────────────────
    section("Track Mood Map — PCA Projection")
    st.plotly_chart(_pca_chart(analysis), width="stretch", config={"displayModeBar": False})
    st.caption(
        f"PCA is a 2-D projection for visualization of {analysis.pca.sample_size:,} sampled "
        "tracks. Clusters were learned in the original standardized nine-feature space; "
        "the PCA coordinates are not clustering inputs."
    )

    # ── Mood cards ───────────────────────────────────────────────────────────
    section("Mood Profiles")
    profile = analysis.profile
    card_columns = 3
    for start in range(0, len(profile), card_columns):
        chunk = profile.iloc[start : start + card_columns]
        chunk_cols = st.columns(len(chunk))
        for column, (_, row) in zip(chunk_cols, chunk.iterrows()):
            cluster_id = int(row["cluster"])
            with column:
                insight_card(
                    analysis.mood_labels[cluster_id],
                    f"<b>{int(row['count']):,} tracks</b> · {row['share'] * 100:.1f}% of the catalogue"
                    f"<br>{describe_cluster(row)}"
                    "<br><span style='color:#6a6a6a;'>Top genres (metadata): "
                    f"{html.escape(str(row['top_genres']))}</span>",
                )

    # ── Profile chart / table ────────────────────────────────────────────────
    section("Average Audio Profile by Mood")
    st.plotly_chart(_profile_chart(profile), width="stretch", config={"displayModeBar": False})
    st.caption(
        "Means use original 0–1 feature units over every track in the cluster "
        "(not only the PCA sample)."
    )

    with st.expander("View cluster profile table"):
        table = profile[
            [
                "mood",
                "count",
                "share",
                *PROFILE_FEATURES,
                "loudness",
                "tempo",
                "top_genres",
            ]
        ].copy()
        table["share"] = (table["share"] * 100).round(1).astype(str) + "%"
        table = table.rename(
            columns={
                "mood": "Mood",
                "count": "Tracks",
                "share": "Share",
                "top_genres": "Top genres",
            }
        )
        st.dataframe(table.round(3), width="stretch", hide_index=True)

    # ── Sample tracks ────────────────────────────────────────────────────────
    section("Sample Tracks per Mood")
    st.caption("Deterministic random sample of up to five tracks per cluster (seed 42).")
    counts = profile.set_index("cluster")["count"]
    for cluster_id in sorted(analysis.mood_labels):
        rows = analysis.sample_tracks.loc[analysis.sample_tracks["cluster"] == cluster_id]
        label = analysis.mood_labels[cluster_id]
        with st.expander(
            f"{label} · {int(counts.get(cluster_id, 0)):,} tracks — showing {len(rows)}"
        ):
            if rows.empty:  # pragma: no cover - defensive
                st.write("No sample tracks available for this cluster.")
                continue
            lines = [
                f"<b>{html.escape(str(row['track_name']))}</b> — "
                f"{html.escape(str(row['artists']))} · "
                f"<span style='color:{TEXT_SECONDARY};'>{html.escape(str(row['track_genre']))}</span>"
                for _, row in rows.iterrows()
            ]
            st.markdown("<br>".join(lines), unsafe_allow_html=True)


__all__ = ["render_mood_clusters"]
