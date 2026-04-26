"""
Insights Page – Dynamic textual insights + advanced behavior analytics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.stats import entropy as scipy_entropy
from chart_theme import (
    base_layout, axis_style, SPOTIFY_GREEN, TEXT_SECONDARY, GENRE_COLORS, BORDER,
)

DAYS_ORDER = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]


# ── Insight Generators ────────────────────────────────────────────────────────

def _listening_time_profile(df: pd.DataFrame) -> dict | None:
    hour_plays = df.groupby("hour").size()
    night = hour_plays.reindex(range(20, 24), fill_value=0).sum() + \
            hour_plays.reindex(range(0, 2), fill_value=0).sum()
    morning = hour_plays.reindex(range(6, 12), fill_value=0).sum()
    afternoon = hour_plays.reindex(range(12, 18), fill_value=0).sum()
    total = max(1, len(df))
    night_pct = night / total * 100
    morning_pct = morning / total * 100
    afternoon_pct = afternoon / total * 100

    if night_pct >= 35:
        label = "🌙 Night Owl Listener"
        desc  = f"{night_pct:.0f}% of your listening happens after 8 PM. You clearly come alive when the world goes quiet."
    elif morning_pct >= 30:
        label = "🌅 Morning Listener"
        desc  = f"{morning_pct:.0f}% of your listening is in the morning. Music is your sunrise ritual."
    elif afternoon_pct >= 35:
        label = "☀️ Afternoon Listener"
        desc  = f"{afternoon_pct:.0f}% of listening in the afternoon – a true daytime explorer."
    else:
        label = "⏰ All-Day Listener"
        desc  = "Your listening is well distributed throughout the day – true music dedication."
    return {"title": label, "desc": desc}


def _weekend_binge(df: pd.DataFrame) -> dict | None:
    dow = df.groupby("day_of_week")["minutes_played"].sum().reindex(DAYS_ORDER, fill_value=0)
    weekend = dow[["Saturday","Sunday"]].sum()
    weekday = dow[["Monday","Tuesday","Wednesday","Thursday","Friday"]].sum()
    ratio = weekend / max(1, weekday / 5)  # weekend day avg vs weekday day avg
    if ratio >= 2.0:
        label = "🎉 Weekend Binge Listener"
        desc  = f"You listen {ratio:.1f}x more on weekends than on an average weekday. Weekend mode: on."
        return {"title": label, "desc": desc}
    return None


def _genre_loyalty(df: pd.DataFrame) -> dict:
    gc = df["genre"].value_counts(normalize=True)
    top_genre = gc.index[0]
    top_pct   = gc.iloc[0] * 100
    top2 = gc.index[:2].tolist()
    if top_pct >= 50:
        label = f"❤️ {top_genre} Devotee"
        desc  = f"{top_pct:.0f}% of all your listening is {top_genre}. You know what you love."
    else:
        label = f"🎶 {top2[0]} & {top2[1]} Fan"
        desc  = f"Your top two genres – {top2[0]} and {top2[1]} – together make up {(gc.iloc[0]+gc.iloc[1])*100:.0f}% of your listening."
    return {"title": label, "desc": desc}


def _skip_behavior(df: pd.DataFrame) -> dict:
    skip_rate = df["skipped"].mean() * 100
    if skip_rate >= 25:
        label = "⏭️ Selective Skipper"
        desc  = f"You skip {skip_rate:.0f}% of tracks – you know what you want to hear and waste no time getting there."
    elif skip_rate <= 10:
        label = "🎧 Patient Listener"
        desc  = f"Only {skip_rate:.0f}% skip rate – you give every song a real chance. Rare in the streaming era."
    else:
        label = "🎵 Balanced Listener"
        desc  = f"Skip rate of {skip_rate:.0f}% – healthy balance between exploration and commitment."
    return {"title": label, "desc": desc}


def _repeat_loyalty(df: pd.DataFrame) -> dict:
    repeat_rate = (
        df.duplicated(subset=["track_name","artist_name"]).sum() / max(1, len(df)) * 100
    )
    if repeat_rate >= 40:
        label = "🔁 Repeat Aficionado"
        desc  = f"{repeat_rate:.0f}% of your plays are repeat listens. You have your comfort tracks – and you stick with them."
    elif repeat_rate <= 15:
        label = "🔭 Music Explorer"
        desc  = f"Only {repeat_rate:.0f}% repeat plays – you're constantly seeking new music. An explorer at heart."
    else:
        label = "⚖️ Explorer-Loyalist"
        desc  = f"{repeat_rate:.0f}% repeat rate – a perfect blend of discovery and returning to favourites."
    return {"title": label, "desc": desc}


def _diversity_score(df: pd.DataFrame) -> tuple[float, dict]:
    gc = df["genre"].value_counts(normalize=True)
    n_genres = len(gc)
    ent = scipy_entropy(gc.values, base=n_genres) if n_genres > 1 else 0.0
    score = round(ent * 100, 1)
    if score >= 70:
        label = "🌈 Highly Diverse Listener"
        desc  = f"Diversity score: {score}/100. Your taste spans many genres – a true musical omnivore."
    elif score >= 40:
        label = "🎭 Moderately Diverse"
        desc  = f"Diversity score: {score}/100. You have clear preferences but still explore beyond them."
    else:
        label = "🎯 Focused Listener"
        desc  = f"Diversity score: {score}/100. You have a very defined sonic identity – laser-focused taste."
    return score, {"title": label, "desc": desc}


# ── Render ────────────────────────────────────────────────────────────────────

def render_insights(df: pd.DataFrame):
    st.markdown('<div class="section-header">💡 Insights</div>', unsafe_allow_html=True)

    if df.empty:
        st.warning("No data matches the current filters.")
        return

    # ── Dynamic Insight Cards ─────────────────────────────────────────────────

    st.markdown("#### Your Listening Personality")

    insights_raw = [
        _listening_time_profile(df),
        _weekend_binge(df),
        _genre_loyalty(df),
        _skip_behavior(df),
        _repeat_loyalty(df),
    ]
    insights = [i for i in insights_raw if i]

    diversity_score, diversity_insight = _diversity_score(df)
    insights.append(diversity_insight)

    # Two-column layout for cards
    cols = st.columns(2)
    for i, ins in enumerate(insights):
        with cols[i % 2]:
            st.markdown(f"""
            <div class="insight-card">
                <div class="insight-title">{ins['title']}</div>
                <div class="insight-desc">{ins['desc']}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Behavior Radar Chart ──────────────────────────────────────────────────

    st.markdown("#### Listener Profile Radar")

    skip_rate   = df["skipped"].mean() * 100
    repeat_rate = df.duplicated(subset=["track_name","artist_name"]).sum() / max(1, len(df)) * 100
    shuffle_rate = df["shuffle"].mean() * 100
    night_pct   = (
        df[df["hour"].isin(list(range(20,24)) + list(range(0,2)))].shape[0]
        / max(1, len(df)) * 100
    )
    weekend_pct = (
        df[df["day_of_week"].isin(["Saturday","Sunday"])].shape[0]
        / max(1, len(df)) * 100
    )
    avg_pop = df["popularity"].mean()
    explicit_rate = df["explicit"].mean() * 100

    categories = [
        "Night Listening", "Weekend Tendency", "Repeat Loyalty",
        "Skip Tendency", "Shuffle Usage", "Mainstream Taste", "Explicit Content"
    ]
    values = [
        min(100, night_pct * 2),
        min(100, weekend_pct * 3.5),
        min(100, repeat_rate * 2),
        min(100, skip_rate * 3),
        min(100, shuffle_rate),
        avg_pop,
        min(100, explicit_rate * 2),
    ]
    values_closed = values + [values[0]]
    cats_closed   = categories + [categories[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_closed,
        theta=cats_closed,
        fill="toself",
        fillcolor="rgba(29,185,84,0.18)",
        line=dict(color=SPOTIFY_GREEN, width=2),
        marker=dict(size=6, color=SPOTIFY_GREEN),
        hovertemplate="<b>%{theta}</b><br>Score: %{r:.0f}<extra></extra>",
    ))
    fig.update_layout(
        **base_layout(height=420),
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True, range=[0, 100],
                tickfont=dict(size=9, color=TEXT_SECONDARY),
                gridcolor=BORDER, linecolor=BORDER,
            ),
            angularaxis=dict(
                tickfont=dict(size=12, color="#ffffff"),
                linecolor=BORDER, gridcolor=BORDER,
            ),
        ),
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Skip Rate by Genre ────────────────────────────────────────────────────

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Skip Rate by Genre")
        genre_skip = (
            df.groupby("genre")["skipped"].mean().sort_values(ascending=True) * 100
        )
        colors_skip = [GENRE_COLORS.get(g, "#888") for g in genre_skip.index]
        fig2 = go.Figure(go.Bar(
            x=genre_skip.values.round(1),
            y=genre_skip.index,
            orientation="h",
            marker=dict(color=colors_skip, line=dict(width=0)),
            hovertemplate="<b>%{y}</b><br>Skip: %{x:.1f}%<extra></extra>",
        ))
        fig2.update_layout(**base_layout(height=280))
        fig2.update_xaxes(**axis_style("Skip Rate (%)"))
        fig2.update_yaxes(**axis_style("", show_grid=False))
        st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})

    with col2:
        st.markdown("#### Listening Diversity Over Time")
        monthly_diversity = []
        for period, grp in df.groupby("month"):
            gc = grp["genre"].value_counts(normalize=True)
            n  = len(gc)
            sc = scipy_entropy(gc.values, base=max(2, n)) * 100 if n > 1 else 0
            monthly_diversity.append({"month": period, "diversity": round(sc, 1)})
        div_df = pd.DataFrame(monthly_diversity).sort_values("month")
        fig3 = go.Figure(go.Scatter(
            x=div_df["month"], y=div_df["diversity"],
            mode="lines+markers",
            line=dict(color="#AF2896", width=2),
            marker=dict(size=6, color="#AF2896"),
            fill="tozeroy", fillcolor="rgba(175,40,150,0.1)",
            hovertemplate="%{x|%b %Y}<br>Diversity: <b>%{y:.0f}</b><extra></extra>",
        ))
        fig3.update_layout(**base_layout(height=280))
        fig3.update_xaxes(**axis_style("Month"))
        fig3.update_yaxes(**axis_style("Diversity Score (0–100)"))
        st.plotly_chart(fig3, width="stretch", config={"displayModeBar": False})

    # ── Listening Stats Summary Table ─────────────────────────────────────────

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### Full Stats Summary")

    total_hours   = df["minutes_played"].sum() / 60
    total_tracks  = len(df)
    unique_artists = df["artist_name"].nunique()
    unique_tracks  = df["track_name"].nunique()
    avg_session   = df.groupby("session_id")["minutes_played"].sum().mean()
    top_genre     = df["genre"].value_counts().idxmax()
    top_artist    = df["artist_name"].value_counts().idxmax()
    top_track     = df["track_name"].value_counts().idxmax()

    stats = {
        "Total Listening Time":   f"{total_hours:,.1f} hours",
        "Tracks Played":          f"{total_tracks:,}",
        "Unique Artists":         f"{unique_artists}",
        "Unique Tracks":          f"{unique_tracks}",
        "Top Genre":              top_genre,
        "Top Artist":             top_artist,
        "Top Track":              top_track,
        "Skip Rate":              f"{skip_rate:.1f}%",
        "Repeat Rate":            f"{repeat_rate:.1f}%",
        "Shuffle Rate":           f"{shuffle_rate:.1f}%",
        "Avg Session Duration":   f"{avg_session:.1f} min",
        "Listening Diversity":    f"{diversity_score}/100",
    }

    rows = ""
    for k, v in stats.items():
        rows += f"""
        <tr>
          <td style='padding:10px 16px;color:#B3B3B3;font-size:13px;border-bottom:1px solid #333;'>{k}</td>
          <td style='padding:10px 16px;color:#fff;font-size:13px;font-weight:600;border-bottom:1px solid #333;'>{v}</td>
        </tr>"""

    st.markdown(f"""
    <table style='width:100%;border-collapse:collapse;background:#181818;border-radius:12px;overflow:hidden;border:1px solid #333;'>
        <thead>
            <tr style='background:#242424;'>
                <th style='padding:12px 16px;text-align:left;color:#B3B3B3;font-size:11px;text-transform:uppercase;letter-spacing:0.08em;'>Metric</th>
                <th style='padding:12px 16px;text-align:left;color:#B3B3B3;font-size:11px;text-transform:uppercase;letter-spacing:0.08em;'>Value</th>
            </tr>
        </thead>
        <tbody>{rows}</tbody>
    </table>
    """, unsafe_allow_html=True)
