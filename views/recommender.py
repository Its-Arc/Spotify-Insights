"""
Track Recommender page — content-based cosine nearest-neighbour search.
"""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chart_theme import BORDER, SPOTIFY_GREEN, TEXT_SECONDARY, base_layout
from load_kaggle_data import (
    AUDIO_FEATURES,
    PIPELINE_VERSION,
    build_unique_tracks,
    load_kaggle_dataset,
)
from ml.recommendation import (
    DEFAULT_NEIGHBOURS,
    MODEL_VERSION,
    Recommender,
    average_display_profile,
    build_recommender,
    catalog_labels,
    display_feature_bounds,
    get_track,
    normalize_for_display,
    recommend_similar,
    search_catalog,
)
from views.ml_common import (
    format_duration,
    insight_card,
    kpi_card,
    load_ml_dataset,
    render_page_header,
    section,
)

COMPARISON_COLOR = "#509BF5"
SELECTED_COLOR = "#1DB954"


# ── Cached artefacts ─────────────────────────────────────────────────────────


@st.cache_data(show_spinner=False, max_entries=2)
def _catalog(signature: str, pipeline_version: str) -> pd.DataFrame:
    """Unique-track catalogue for the dataset behind ``signature``."""
    del signature, pipeline_version  # cache key only
    df, _, _ = load_kaggle_dataset()
    return build_unique_tracks(df)


@st.cache_data(show_spinner=False, max_entries=2)
def _catalog_labels(signature: str, pipeline_version: str) -> pd.Series:
    """Display labels indexed by ``track_id`` for the selectbox."""
    catalog = _catalog(signature, pipeline_version)
    labels = catalog_labels(catalog)
    return pd.Series(labels.to_numpy(), index=catalog["track_id"].to_numpy())


@st.cache_resource(show_spinner=False, max_entries=2)
def _recommender(
    signature: str, pipeline_version: str, model_version: str
) -> Recommender:
    """Fitted scaler + cosine neighbour index (cached per dataset/model version)."""
    del model_version  # cache key only
    return build_recommender(_catalog(signature, pipeline_version))


@st.cache_data(show_spinner=False, max_entries=128)
def _neighbours(
    signature: str,
    pipeline_version: str,
    model_version: str,
    track_id: str,
    n_recommendations: int,
) -> pd.DataFrame:
    """Neighbours for one track; cached so widget changes never re-query."""
    return recommend_similar(
        _recommender(signature, pipeline_version, model_version),
        track_id,
        n_recommendations,
    )


# ── Charts ───────────────────────────────────────────────────────────────────


def _radar_chart(
    profiles: list[tuple[str, dict[str, float], str, str]],
    height: int = 430,
) -> go.Figure:
    """Radar chart for one or more normalised audio-feature profiles."""
    labels = [feature.replace("_", " ").title() for feature in AUDIO_FEATURES]
    closed_labels = labels + [labels[0]]

    fig = go.Figure()
    for name, profile, line_color, fill_color in profiles:
        values = [profile[feature] for feature in AUDIO_FEATURES]
        fig.add_trace(
            go.Scatterpolar(
                r=values + [values[0]],
                theta=closed_labels,
                mode="lines+markers",
                name=name,
                line=dict(color=line_color, width=2),
                marker=dict(size=5, color=line_color),
                fill="toself",
                fillcolor=fill_color,
                hovertemplate="<b>%{theta}</b><br>Normalised display value: %{r:.2f}"
                "<extra>" + html.escape(name) + "</extra>",
            )
        )

    fig.update_layout(
        **base_layout(height=height, showlegend=len(profiles) > 1),
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                range=[0, 1],
                gridcolor=BORDER,
                linecolor=BORDER,
                tickfont=dict(size=9, color=TEXT_SECONDARY),
                tickvals=[0, 0.25, 0.5, 0.75, 1],
            ),
            angularaxis=dict(
                gridcolor=BORDER,
                linecolor=BORDER,
                tickfont=dict(size=10, color=TEXT_SECONDARY),
            ),
        ),
    )
    # base_layout already defines a legend, so override it separately.
    if len(profiles) > 1:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.18,
                x=0,
                bgcolor="rgba(0,0,0,0)",
                font=dict(color=TEXT_SECONDARY, size=11),
            )
        )
    return fig


def _track_rows_html(recommendations: pd.DataFrame) -> str:
    rows = []
    for rank, (_, row) in enumerate(recommendations.iterrows(), start=1):
        rows.append(
            "<div class='track-row'>"
            f"<div class='track-rank'>#{rank}</div>"
            "<div class='track-info'>"
            f"<div class='track-name'>{html.escape(str(row['track_name']))}</div>"
            f"<div class='track-artist'>{html.escape(str(row['artists']))} &nbsp;·&nbsp;"
            f"<span style='color:{SPOTIFY_GREEN};'>{html.escape(str(row['track_genre']))}</span></div>"
            "</div>"
            "<div style='margin-left:auto;text-align:right;'>"
            f"<div style='font-size:13px;color:#fff;font-weight:600;'>cosine distance {row['cosine_distance']:.4f}</div>"
            f"<div style='font-size:11px;color:#B3B3B3;'>similarity {row['cosine_similarity']:.3f}"
            f" &nbsp;·&nbsp; popularity {int(row['popularity'])}</div>"
            "</div></div>"
        )
    return (
        "<div style='background:#181818;border-radius:12px;padding:8px;border:1px solid #333;'>"
        + "".join(rows)
        + "</div>"
    )


# ── Page ─────────────────────────────────────────────────────────────────────


def render_recommender() -> None:
    """Render the Track Recommender page."""
    render_page_header(
        "🔮 Track Recommender",
        "Find tracks with similar audio-feature profiles using cosine-distance "
        "nearest-neighbour search. This is content-based similarity, not a "
        "personalised preference model.",
    )

    _df, _quality, signature = load_ml_dataset()
    catalog = _catalog(signature, PIPELINE_VERSION)

    context = st.columns(4)
    with context[0]:
        kpi_card("🎵", f"{len(catalog):,}", "Catalog Tracks")
    with context[1]:
        kpi_card("🎚️", str(len(AUDIO_FEATURES)), "Audio Features")
    with context[2]:
        kpi_card("📐", "Cosine", "Distance Metric")
    with context[3]:
        kpi_card("⚡", "Not built", "All-Pairs Matrix")

    with st.spinner("Preparing the cosine neighbour index…"):
        recommender = _recommender(signature, PIPELINE_VERSION, MODEL_VERSION)

    bounds = display_feature_bounds(catalog)

    # ── Track search ─────────────────────────────────────────────────────────
    section("Find a Track")
    query = st.text_input(
        "Search the catalogue",
        value="",
        placeholder="e.g. 'Bad Guy' or 'Billie Eilish'",
        key="rec_search_query",
    )

    query = query.strip()
    if query:
        matches = search_catalog(catalog, query, max_results=50)
        if matches.empty:
            st.warning(
                f"No tracks matched “{query}”. Try a shorter name or a different artist."
            )
            return
        st.caption(f"{len(matches)} match(es). Pick one from the list.")
    else:
        matches = catalog.sort_values(
            ["popularity", "track_id"], ascending=[False, True]
        ).head(25)
        st.caption(
            "No search yet — showing 25 of the most popular catalogue tracks as a "
            "starting point. Search to reach the rest of the catalogue."
        )

    labels = _catalog_labels(signature, PIPELINE_VERSION)
    options = matches["track_id"].tolist()
    selected_id = st.selectbox(
        "Select a track",
        options=options,
        format_func=lambda track_id: str(labels.get(track_id, track_id)),
        key="rec_selected_track",
        help="Labels show track — artist (genre); the value is the Spotify track_id.",
    )
    if not selected_id:
        return

    try:
        selected = get_track(recommender, selected_id)
    except ValueError as exc:  # pragma: no cover - defensive
        st.error(str(exc))
        return

    # ── Selected track card ──────────────────────────────────────────────────
    section("Selected Track")
    insight_card(
        f"{selected['track_name']} — {selected['artists']}",
        f"Album: {html.escape(str(selected['album_name']))} &nbsp;·&nbsp; "
        f"Genre: <span style='color:{SPOTIFY_GREEN};'>{html.escape(str(selected['track_genre']))}</span>"
        f"<br>Popularity: {int(selected['popularity'])} / 100 &nbsp;·&nbsp; "
        f"Duration: {format_duration(selected['duration_ms'])} &nbsp;·&nbsp; "
        f"Track ID: <span style='color:#6a6a6a;'>{html.escape(str(selected['track_id']))}</span>",
    )

    # ── Recommendations ──────────────────────────────────────────────────────
    section(f"Top {DEFAULT_NEIGHBOURS} Nearest Tracks")
    with st.spinner("Querying the neighbour index…"):
        recommendations = _neighbours(
            signature,
            PIPELINE_VERSION,
            MODEL_VERSION,
            str(selected_id),
            DEFAULT_NEIGHBOURS,
        )

    if recommendations.empty:  # pragma: no cover - defensive
        st.info("No neighbours could be retrieved for this track.")
        return

    st.markdown(_track_rows_html(recommendations), unsafe_allow_html=True)
    st.caption(
        "Ordered by ascending cosine distance in standardised feature space. "
        "Similarity is shown numerically (1 − distance) rather than as a "
        "“percent match” badge."
    )

    with st.expander("View recommendation table"):
        table = recommendations.rename(
            columns={
                "track_id": "Track ID",
                "track_name": "Track",
                "artists": "Artist",
                "album_name": "Album",
                "track_genre": "Genre",
                "popularity": "Popularity",
                "cosine_distance": "Cosine distance",
                "cosine_similarity": "Cosine similarity",
            }
        )
        st.dataframe(table, width="stretch", hide_index=True)

    # ── Radar comparisons ────────────────────────────────────────────────────
    section("Audio Profile Comparison")
    selected_profile = normalize_for_display(selected, bounds)
    top_five = recommendations.head(5)
    comparison_profile = average_display_profile(
        catalog.loc[catalog["track_id"].isin(top_five["track_id"])], bounds
    )

    left, right = st.columns(2)
    with left:
        st.markdown("##### Audio Feature Profile")
        st.plotly_chart(
            _radar_chart(
                [
                    (
                        "Selected track",
                        selected_profile,
                        SELECTED_COLOR,
                        "rgba(29, 185, 84, 0.22)",
                    )
                ]
            ),
            width="stretch",
            config={"displayModeBar": False},
        )
    with right:
        st.markdown("##### Selected Track vs Top 5 Recommendations")
        st.plotly_chart(
            _radar_chart(
                [
                    (
                        "Selected track",
                        selected_profile,
                        SELECTED_COLOR,
                        "rgba(29, 185, 84, 0.20)",
                    ),
                    (
                        "Average of top 5 neighbours",
                        comparison_profile,
                        COMPARISON_COLOR,
                        "rgba(80, 155, 245, 0.18)",
                    ),
                ]
            ),
            width="stretch",
            config={"displayModeBar": False},
        )


__all__ = ["render_recommender"]
