"""
Listening Behavior Page – Time-based analytics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from chart_theme import (
    base_layout, axis_style, SPOTIFY_GREEN, TEXT_SECONDARY, BORDER,
)

DAYS_ORDER = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]


def render_listening_behavior(df: pd.DataFrame):
    st.markdown('<div class="section-header">📈 Listening Behavior</div>', unsafe_allow_html=True)

    if df.empty:
        st.warning("No data matches the current filters.")
        return

    # ── Daily Activity Line Chart ──────────────────────────────────────────────

    st.markdown("#### Daily Listening Activity")

    granularity = st.radio(
        "Granularity", ["Daily", "Weekly", "Monthly"],
        horizontal=True, label_visibility="collapsed"
    )

    if granularity == "Daily":
        grp = df.groupby("date")["minutes_played"].sum().reset_index()
        grp.columns = ["Period", "Minutes"]
        grp["Period"] = pd.to_datetime(grp["Period"])
    elif granularity == "Weekly":
        grp = df.groupby("week")["minutes_played"].sum().reset_index()
        grp.columns = ["Period", "Minutes"]
    else:
        grp = df.groupby("month")["minutes_played"].sum().reset_index()
        grp.columns = ["Period", "Minutes"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=grp["Period"], y=grp["Minutes"].round(1),
        mode="lines", name="Minutes",
        line=dict(color=SPOTIFY_GREEN, width=2),
        fill="tozeroy", fillcolor="rgba(29,185,84,0.12)",
        hovertemplate="%{x|%b %d, %Y}<br><b>%{y:.0f} min</b><extra></extra>",
    ))
    # 7-day rolling average (only for daily)
    if granularity == "Daily" and len(grp) > 7:
        grp["MA7"] = grp["Minutes"].rolling(7, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=grp["Period"], y=grp["MA7"].round(1),
            mode="lines", name="7-day avg",
            line=dict(color="#1ed760", width=1.5, dash="dot"),
            hovertemplate="%{x|%b %d}<br>7d avg: <b>%{y:.0f} min</b><extra></extra>",
        ))
    fig.update_layout(**base_layout(height=320))
    fig.update_xaxes(**axis_style(""))
    fig.update_yaxes(**axis_style("Minutes"))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Hour-of-day + Day-of-week row ──────────────────────────────────────────

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Hour-of-Day Distribution")
        hour_data = (
            df.groupby("hour")["minutes_played"].sum().reindex(range(24), fill_value=0)
        )
        fig2 = go.Figure(go.Bar(
            x=hour_data.index,
            y=hour_data.values.round(1),
            marker=dict(
                color=hour_data.values,
                colorscale=[[0,"#0f7a36"],[0.5,"#1DB954"],[1,"#1ed760"]],
                line=dict(width=0),
            ),
            hovertemplate="<b>%{x}:00</b><br>%{y:.0f} min<extra></extra>",
        ))
        fig2.update_layout(**base_layout(height=280))
        fig2.update_xaxes(**axis_style("Hour of Day"), tickvals=list(range(0,24,3)),
                          ticktext=[f"{h:02d}:00" for h in range(0,24,3)])
        fig2.update_yaxes(**axis_style("Minutes"))
        st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})

    with col2:
        st.markdown("#### Day-of-Week Trends")
        dow_data = (
            df.groupby("day_of_week")["minutes_played"]
            .sum()
            .reindex(DAYS_ORDER, fill_value=0)
        )
        colors = [SPOTIFY_GREEN if d in ["Saturday","Sunday"] else "#17a349" for d in dow_data.index]
        fig3 = go.Figure(go.Bar(
            x=dow_data.index, y=dow_data.values.round(1),
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate="<b>%{x}</b><br>%{y:.0f} min<extra></extra>",
        ))
        fig3.update_layout(**base_layout(height=280))
        fig3.update_xaxes(**axis_style(""))
        fig3.update_yaxes(**axis_style("Minutes"))
        st.plotly_chart(fig3, width="stretch", config={"displayModeBar": False})

    # ── Heatmap: Day × Hour ────────────────────────────────────────────────────

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### Listening Heatmap (Day × Hour)")

    pivot = (
        df.groupby(["day_of_week","hour"])["minutes_played"]
        .sum()
        .unstack(fill_value=0)
        .reindex(DAYS_ORDER, fill_value=0)
    )
    # Ensure all 24 hours present
    for h in range(24):
        if h not in pivot.columns:
            pivot[h] = 0
    pivot = pivot[sorted(pivot.columns)]

    fig4 = go.Figure(go.Heatmap(
        z=pivot.values,
        x=[f"{h:02d}:00" for h in pivot.columns],
        y=pivot.index,
        colorscale=[
            [0.0, "#0a0a0a"],
            [0.25,"#0f7a36"],
            [0.6, "#1DB954"],
            [1.0, "#1ed760"],
        ],
        hoverongaps=False,
        hovertemplate="<b>%{y} %{x}</b><br>%{z:.0f} min<extra></extra>",
        showscale=True,
        colorbar=dict(
            title=dict(
                text="Minutes",
                font=dict(color=TEXT_SECONDARY, size=11)
            ),
            tickfont=dict(color=TEXT_SECONDARY, size=10),
            bgcolor="rgba(0,0,0,0)",
            bordercolor=BORDER,
        ),
    ))
    fig4.update_layout(**base_layout(height=320))
    fig4.update_xaxes(tickfont=dict(size=10, color=TEXT_SECONDARY))
    fig4.update_yaxes(tickfont=dict(size=12, color=TEXT_SECONDARY))
    st.plotly_chart(fig4, width="stretch", config={"displayModeBar": False})

    # ── Session duration distribution ─────────────────────────────────────────

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### Session Duration Distribution")

    session_dur = df.groupby("session_id")["minutes_played"].sum().clip(upper=300)
    fig5 = go.Figure(go.Histogram(
        x=session_dur,
        nbinsx=40,
        marker=dict(color=SPOTIFY_GREEN, opacity=0.85, line=dict(width=0)),
        hovertemplate="Duration: %{x:.0f} min<br>Sessions: %{y}<extra></extra>",
    ))
    fig5.update_layout(**base_layout(height=260))
    fig5.update_xaxes(**axis_style("Session Duration (minutes)"))
    fig5.update_yaxes(**axis_style("Number of Sessions"))
    st.plotly_chart(fig5, width="stretch", config={"displayModeBar": False})
