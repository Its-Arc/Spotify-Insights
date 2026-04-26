"""
Overview Page – KPI Cards + quick summary charts.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from chart_theme import (
    base_layout, axis_style, SPOTIFY_GREEN, TEXT_SECONDARY,
    GENRE_COLORS, DEVICE_COLORS, ACCENT_PALETTE,
)


def _kpi(icon: str, value: str, label: str):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def render_overview(df: pd.DataFrame):
    st.markdown('<div class="section-header">🏠 Overview</div>', unsafe_allow_html=True)

    if df.empty:
        st.warning("No data matches the current filters.")
        return

    # ── KPIs ──────────────────────────────────────────────────────────────────

    total_hours  = df["minutes_played"].sum() / 60
    total_tracks = len(df)
    unique_artists = df["artist_name"].nunique()
    top_genre    = df["genre"].value_counts().idxmax()
    top_artist   = df["artist_name"].value_counts().idxmax()
    skip_rate    = df["skipped"].mean() * 100

    cols = st.columns(5)
    with cols[0]: _kpi("⏱️", f"{total_hours:,.0f}h", "Listening Time")
    with cols[1]: _kpi("🎵", f"{total_tracks:,}", "Tracks Played")
    with cols[2]: _kpi("🎤", str(unique_artists), "Unique Artists")
    with cols[3]: _kpi("🎸", top_genre, "Top Genre")
    with cols[4]: _kpi("⭐", top_artist.split()[-1], "Top Artist")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 2: Activity sparkline + Genre donut ────────────────────────────────

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("#### Weekly Listening Activity")
        activity_type = st.radio(
            "Chart Type", ["Area", "Line", "Bar"], 
            horizontal=True, label_visibility="collapsed", key="ov_act_type"
        )
        
        weekly = (
            df.groupby("week")["minutes_played"]
            .sum()
            .reset_index()
            .rename(columns={"week": "Week", "minutes_played": "Minutes"})
        )
        fig = go.Figure()
        
        if activity_type == "Area":
            fig.add_trace(go.Scatter(
                x=weekly["Week"], y=weekly["Minutes"],
                mode="lines+markers", line=dict(color=SPOTIFY_GREEN, width=2.5),
                marker=dict(size=5, color=SPOTIFY_GREEN),
                fill="tozeroy", fillcolor="rgba(29,185,84,0.15)",
                hovertemplate="%{x|%b %d, %Y}<br><b>%{y:.0f} min</b><extra></extra>",
            ))
        elif activity_type == "Line":
            fig.add_trace(go.Scatter(
                x=weekly["Week"], y=weekly["Minutes"],
                mode="lines+markers", line=dict(color=SPOTIFY_GREEN, width=3),
                marker=dict(size=6, color="#fff", line=dict(width=2, color=SPOTIFY_GREEN)),
                hovertemplate="%{x|%b %d, %Y}<br><b>%{y:.0f} min</b><extra></extra>",
            ))
        else: # Bar
            fig.add_trace(go.Bar(
                x=weekly["Week"], y=weekly["Minutes"],
                marker_color=SPOTIFY_GREEN,
                marker_line_width=0,
                hovertemplate="%{x|%b %d, %Y}<br><b>%{y:.0f} min</b><extra></extra>",
            ))
            
        fig.update_layout(**base_layout(height=280))
        fig.update_xaxes(**axis_style("Week"))
        fig.update_yaxes(**axis_style("Minutes Played"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with col_right:
        st.markdown("#### Genre Mix")
        genre_type = st.radio(
            "Chart Type", ["Donut", "Pie", "Treemap"], 
            horizontal=True, label_visibility="collapsed", key="ov_genre_type"
        )
        
        genre_counts = df["genre"].value_counts()
        colors = [GENRE_COLORS.get(g, "#888") for g in genre_counts.index]
        
        fig2 = go.Figure()
        
        if genre_type in ["Donut", "Pie"]:
            hole_size = 0.62 if genre_type == "Donut" else 0
            fig2.add_trace(go.Pie(
                labels=genre_counts.index,
                values=genre_counts.values,
                hole=hole_size,
                marker=dict(colors=colors, line=dict(color="#121212", width=2)),
                textinfo="percent",
                textfont=dict(size=11),
                hovertemplate="<b>%{label}</b><br>%{value} plays (%{percent})<extra></extra>",
            ))
            fig2.update_layout(
                **base_layout(
                    height=280,
                    legend=dict(
                        orientation="v", x=1.02, y=0.5,
                        bgcolor="rgba(0,0,0,0)",
                        font=dict(color=TEXT_SECONDARY, size=11),
                    ),
                    annotations=[dict(
                        text=f"<b>{total_tracks}</b><br><span style='font-size:10px;'>plays</span>",
                        x=0.5, y=0.5, xref="paper", yref="paper",
                        showarrow=False,
                        font=dict(size=16, color="#fff"),
                    )] if genre_type == "Donut" else []
                )
            )
        else: # Treemap
            fig2.add_trace(go.Treemap(
                labels=genre_counts.index,
                parents=["" for _ in genre_counts.index],
                values=genre_counts.values,
                textinfo="label+percent entry",
                marker=dict(colors=colors),
                hovertemplate="<b>%{label}</b><br>%{value} plays<extra></extra>"
            ))
            fig2.update_layout(**base_layout(height=280))
            
        st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})

    # ── Row 3: Top Artists quick bar + Device split ───────────────────────────

    col3, col4 = st.columns([3, 2])

    with col3:
        st.markdown("#### Top 8 Artists")
        top_artists = (
            df.groupby("artist_name")["minutes_played"]
            .sum()
            .nlargest(8)
            .reset_index()
            .sort_values("minutes_played")
        )
        fig3 = go.Figure(go.Bar(
            x=top_artists["minutes_played"],
            y=top_artists["artist_name"],
            orientation="h",
            marker=dict(
                color=top_artists["minutes_played"],
                colorscale=[[0, "#17a349"], [1, "#1DB954"]],
                line=dict(width=0),
            ),
            hovertemplate="<b>%{y}</b><br>%{x:.0f} min<extra></extra>",
        ))
        fig3.update_layout(**base_layout(height=300))
        fig3.update_xaxes(**axis_style("Minutes"))
        fig3.update_yaxes(**axis_style("", show_grid=False))
        st.plotly_chart(fig3, width="stretch", config={"displayModeBar": False})

    with col4:
        st.markdown("#### Device Breakdown")
        dev = df["device_type"].value_counts()
        fig4 = go.Figure(go.Bar(
            x=dev.index, y=dev.values,
            marker=dict(
                color=[DEVICE_COLORS.get(d, SPOTIFY_GREEN) for d in dev.index],
                line=dict(width=0),
            ),
            hovertemplate="<b>%{x}</b><br>%{y} plays<extra></extra>",
        ))
        fig4.update_layout(**base_layout(height=300))
        fig4.update_xaxes(**axis_style(""))
        fig4.update_yaxes(**axis_style("Plays"))
        st.plotly_chart(fig4, width="stretch", config={"displayModeBar": False})

    # ── Row 4: Behaviour quick metrics ────────────────────────────────────────

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### Quick Behaviour Metrics")
    b1, b2, b3, b4 = st.columns(4)
    repeat_rate = (
        df.duplicated(subset=["track_name", "artist_name"]).sum() / max(1, len(df)) * 100
    )
    avg_session = (
        df.groupby("session_id")["minutes_played"].sum().mean()
    )
    shuffle_rate = df["shuffle"].mean() * 100

    with b1: _kpi("⏭️", f"{skip_rate:.1f}%", "Skip Rate")
    with b2: _kpi("🔁", f"{repeat_rate:.1f}%", "Repeat Rate")
    with b3: _kpi("⏱️", f"{avg_session:.1f}m", "Avg Session")
    with b4: _kpi("🔀", f"{shuffle_rate:.1f}%", "Shuffle Rate")
