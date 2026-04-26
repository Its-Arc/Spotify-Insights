"""
Content Analysis Page – Top artists, tracks, genres, sub-genre breakdown.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from chart_theme import (
    base_layout, axis_style, SPOTIFY_GREEN, TEXT_SECONDARY,
    GENRE_COLORS, ACCENT_PALETTE,
)


def render_content_analysis(df: pd.DataFrame):
    st.markdown('<div class="section-header">🎸 Content Analysis</div>', unsafe_allow_html=True)

    if df.empty:
        st.warning("No data matches the current filters.")
        return

    # ── Top Artists bar ────────────────────────────────────────────────────────

    col_a1, col_a2 = st.columns([2, 1])
    with col_a1: st.markdown("#### Top Artists by Listening Time")
    with col_a2: 
        artist_chart = st.radio("Chart Style", ["Horizontal Bar", "Vertical Bar", "Scatter"], horizontal=True, label_visibility="collapsed", key="ca_art_type")

    n_top = st.slider("Show top N artists", 5, 20, 10, key="top_artists_n")

    top_artists = (
        df.groupby("artist_name")["minutes_played"]
        .sum()
        .nlargest(n_top)
        .reset_index()
        .sort_values("minutes_played")
    )
    
    fig = go.Figure()
    
    if artist_chart == "Horizontal Bar":
        fig.add_trace(go.Bar(
            x=top_artists["minutes_played"].round(1), y=top_artists["artist_name"],
            orientation="h", text=top_artists["minutes_played"].round(0).astype(int).astype(str) + " min",
            textposition="outside", textfont=dict(size=11, color=TEXT_SECONDARY),
            marker=dict(
                color=top_artists["minutes_played"], colorscale=[[0,"#0f7a36"],[0.5,"#1DB954"],[1,"#1ed760"]],
                line=dict(width=0),
            ),
            hovertemplate="<b>%{y}</b><br>%{x:.0f} min<extra></extra>",
        ))
        fig.update_layout(**base_layout(height=max(320, n_top * 34)))
        fig.update_xaxes(**axis_style("Minutes Played"))
        fig.update_yaxes(**axis_style("", show_grid=False))

    elif artist_chart == "Vertical Bar":
        # Need descending order for vertical bar
        top_artists_v = top_artists.sort_values("minutes_played", ascending=False)
        fig.add_trace(go.Bar(
            x=top_artists_v["artist_name"], y=top_artists_v["minutes_played"].round(1),
            orientation="v", text=top_artists_v["minutes_played"].round(0).astype(int).astype(str) + " min",
            textposition="outside", textfont=dict(size=11, color=TEXT_SECONDARY),
            marker=dict(
                color=top_artists_v["minutes_played"], colorscale=[[0,"#0f7a36"],[0.5,"#1DB954"],[1,"#1ed760"]],
                line=dict(width=0),
            ),
            hovertemplate="<b>%{x}</b><br>%{y:.0f} min<extra></extra>",
        ))
        fig.update_layout(**base_layout(height=400))
        fig.update_xaxes(**axis_style("", show_grid=False))
        fig.update_yaxes(**axis_style("Minutes Played"))

    else: # Scatter
        top_artists_v = top_artists.sort_values("minutes_played", ascending=False)
        fig.add_trace(go.Scatter(
            x=top_artists_v["artist_name"], y=top_artists_v["minutes_played"].round(1),
            mode="markers+lines",
            marker=dict(
                size=top_artists_v["minutes_played"] / top_artists_v["minutes_played"].max() * 30 + 10,
                color=top_artists_v["minutes_played"], colorscale=[[0,"#0f7a36"],[0.5,"#1DB954"],[1,"#1ed760"]],
                line=dict(width=2, color="#fff"),
            ),
            line=dict(color="rgba(29, 185, 84, 0.3)", width=2),
            hovertemplate="<b>%{x}</b><br>%{y:.0f} min<extra></extra>",
        ))
        fig.update_layout(**base_layout(height=400))
        fig.update_xaxes(**axis_style("", show_grid=False))
        fig.update_yaxes(**axis_style("Minutes Played"))

    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Genre Donut + Sub-genre sunburst ───────────────────────────────────────

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Genre Distribution")
        genre_data = df["genre"].value_counts()
        colors = [GENRE_COLORS.get(g, "#888") for g in genre_data.index]
        fig2 = go.Figure(go.Pie(
            labels=genre_data.index,
            values=genre_data.values,
            hole=0.55,
            marker=dict(colors=colors, line=dict(color="#121212", width=2)),
            textinfo="label+percent",
            textfont=dict(size=11),
            hovertemplate="<b>%{label}</b><br>%{value} plays (%{percent})<extra></extra>",
        ))
        fig2.update_layout(**base_layout(height=340, showlegend=False))
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    with col2:
        st.markdown("#### Sub-Genre Breakdown")
        sub = (
            df.groupby(["genre","sub_genre"])
            .size()
            .reset_index(name="plays")
            .sort_values("plays", ascending=False)
            .head(20)
        )
        sub_colors = [GENRE_COLORS.get(g, "#888") for g in sub["genre"]]
        fig3 = go.Figure(go.Bar(
            x=sub["plays"],
            y=sub["sub_genre"] + " (" + sub["genre"] + ")",
            orientation="h",
            marker=dict(color=sub_colors, line=dict(width=0)),
            hovertemplate="<b>%{y}</b><br>%{x} plays<extra></extra>",
        ))
        fig3.update_layout(**base_layout(height=340))
        fig3.update_xaxes(**axis_style("Plays"))
        fig3.update_yaxes(**axis_style("", show_grid=False))
        fig3.update_yaxes(tickfont=dict(size=10, color="#B3B3B3"))
        st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

    # ── Top Tracks table ───────────────────────────────────────────────────────

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### Top Tracks")

    n_tracks = st.slider("Show top N tracks", 5, 30, 15, key="top_tracks_n")

    top_tracks = (
        df.groupby(["track_name","artist_name","genre"])
        .agg(
            plays=("track_name","count"),
            minutes=("minutes_played","sum"),
            skipped=("skipped","mean"),
        )
        .reset_index()
        .nlargest(n_tracks, "plays")
        .reset_index(drop=True)
    )

    # Render styled table
    rows_html = ""
    for i, row in top_tracks.iterrows():
        skip_badge = f"<span style='color:#E91429;font-size:11px;'>{row['skipped']*100:.0f}% skipped</span>"
        genre_color = GENRE_COLORS.get(row["genre"], "#888")
        rows_html += f"<div class='track-row'><div class='track-rank'>&#35;{i+1}</div><div class='track-info'><div class='track-name'>{row['track_name']}</div><div class='track-artist'>{row['artist_name']} &nbsp;·&nbsp;<span style='color:{genre_color};'>{row['genre']}</span></div></div><div style='margin-left:auto;text-align:right;'><div style='font-size:13px;color:#fff;font-weight:600;'>{int(row['plays'])} plays</div><div style='font-size:11px;color:#B3B3B3;'>{row['minutes']:.0f} min &nbsp;{skip_badge}</div></div></div>"

    st.markdown(f"<div style='background:#181818;border-radius:12px;padding:8px;border:1px solid #333;'>{rows_html}</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Popularity distribution ────────────────────────────────────────────────

    st.markdown("#### Track Popularity Distribution")
    fig4 = go.Figure(go.Histogram(
        x=df["popularity"],
        nbinsx=25,
        marker=dict(color=SPOTIFY_GREEN, opacity=0.8, line=dict(width=0)),
        hovertemplate="Popularity: %{x}<br>Tracks: %{y}<extra></extra>",
    ))
    fig4.add_vline(
        x=df["popularity"].mean(), line_dash="dot", line_color="#1ed760",
        annotation_text=f"Avg: {df['popularity'].mean():.0f}",
        annotation_font_color="#1ed760",
    )
    fig4.update_layout(**base_layout(height=240))
    fig4.update_xaxes(**axis_style("Popularity Score (0–100)"))
    fig4.update_yaxes(**axis_style("Track Count"))
    st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})

    # ── Release year histogram ─────────────────────────────────────────────────

    st.markdown("#### Music Era Preference")
    fig5 = go.Figure(go.Histogram(
        x=df["release_year"],
        nbinsx=35,
        marker=dict(color="#509BF5", opacity=0.8, line=dict(width=0)),
        hovertemplate="Year: %{x}<br>Plays: %{y}<extra></extra>",
    ))
    fig5.update_layout(**base_layout(height=240))
    fig5.update_xaxes(**axis_style("Release Year"))
    fig5.update_yaxes(**axis_style("Plays"))
    st.plotly_chart(fig5, use_container_width=True, config={"displayModeBar": False})
