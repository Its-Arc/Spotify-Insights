"""
Spotify Personal Insights Dashboard - Main Entry Point
Run with: streamlit run app.py
"""

import streamlit as st
import streamlit.components.v1 as components

from views.mood_clusters import render_mood_clusters
from views.genre_classifier import render_genre_classifier
from views.recommender import render_recommender

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Spotify Insights Dashboard",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
#    A complete overhaul: Depth, Glassmorphism, and Polish
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --spotify-green: #1DB954;
    --spotify-green-dark: #17a349;
    --bg-primary: #121212;
    --bg-secondary: rgba(36, 36, 36, 0.4);
    --bg-card: rgba(36, 36, 36, 0.65);
    --bg-hover: rgba(50, 50, 50, 0.8);
    --text-primary: #FFFFFF;
    --text-secondary: #B3B3B3;
    --text-muted: #6a6a6a;
    --border: rgba(255, 255, 255, 0.1);
    --border-hover: rgba(29, 185, 84, 0.5);
    --shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
}

/* ── Global Reset ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    background-image: radial-gradient(circle at top right, rgba(29, 185, 84, 0.05), transparent 40%),
                      radial-gradient(circle at bottom left, rgba(29, 185, 84, 0.03), transparent 40%);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #000000 0%, #121212 100%) !important;
    border-right: 1px solid var(--border);
}



/* ── Compress Sidebar Node Gaps ── */
[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
    gap: 0 !important;
}
[data-testid="stSidebar"] div.element-container:has(button) {
    margin-bottom: -5px !important;
}

/* ── Sidebar Nav Buttons ── */
[data-testid="stSidebar"] div.stButton {
    width: 100%;
}
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    padding: 12px 18px !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    transition: all 0.2s ease !important;
    margin-bottom: 2px !important;
}
[data-testid="stSidebar"] .stButton > button div[data-testid="stMarkdownContainer"] p {
    text-align: left !important;
}
/* Inactive States */
[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background-color: transparent !important;
    color: var(--text-secondary) !important;
    border: none !important;
    border-left: 3px solid transparent !important;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background-color: var(--bg-hover) !important;
    color: var(--text-primary) !important;
    transform: translateX(4px) !important;
}
/* Active States */
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: rgba(255, 255, 255, 0.08) !important;
    border: none !important;
    border-left: 3px solid var(--spotify-green) !important;
    color: var(--text-primary) !important;
}
[data-testid="stSidebar"] .stButton > button p {
    margin: 0 !important;
    text-align: left !important;
    width: 100% !important;
}
[data-testid="stSidebar"] .stButton > button div[data-testid="stMarkdownContainer"] {
    width: 100% !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] p {
    color: var(--text-primary) !important;
    font-weight: 600 !important;
}

/* ── Sidebar Logo Area ── */
.sidebar-logo {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 24px 16px;
    margin-bottom: 16px;
    background: linear-gradient(180deg, rgba(29, 185, 84, 0.1) 0%, transparent 100%);
    border-bottom: 1px solid var(--border);
}
.sidebar-logo-text { font-size: 18px; font-weight: 800; color: var(--text-primary); letter-spacing: -0.02em; }
.sidebar-logo-sub  { font-size: 12px; color: var(--spotify-green); font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }

/* ── KPI Cards (Glassmorphism) ── */
.kpi-card {
    background: var(--bg-card);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border-radius: 16px;
    padding: 24px 16px;
    text-align: center;
    border: 1px solid var(--border);
    box-shadow: var(--shadow);
    transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    word-wrap: break-word;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 4px;
    background: linear-gradient(90deg, transparent, var(--spotify-green), transparent);
    opacity: 0;
    transition: opacity 0.3s;
}
.kpi-card:hover { 
    transform: translateY(-4px); 
    border-color: var(--border-hover);
    box-shadow: 0 12px 40px 0 rgba(29, 185, 84, 0.15);
}
.kpi-card:hover::before { opacity: 1; }

.kpi-icon { font-size: 32px; margin-bottom: 12px; }
.kpi-value { 
    font-size: 28px; 
    font-weight: 800; 
    color: var(--text-primary); 
    margin: 4px 0; 
    white-space: nowrap; 
    overflow: hidden; 
    text-overflow: ellipsis; 
}
.kpi-label { 
    font-size: 11px; 
    color: var(--spotify-green); 
    font-weight: 700; 
    text-transform: uppercase; 
    letter-spacing: 0.1em; 
    margin-top: 8px; 
}

/* ── Section Header ── */
.section-header {
    font-size: 28px;
    font-weight: 800;
    color: var(--text-primary);
    margin: 8px 0 32px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
    letter-spacing: -0.02em;
}

/* ── Insight Cards ── */
.insight-card {
    background: var(--bg-card);
    backdrop-filter: blur(10px);
    border-radius: 16px;
    padding: 24px;
    border-left: 4px solid var(--spotify-green);
    border-top: 1px solid var(--border);
    border-right: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
    box-shadow: var(--shadow);
    margin-bottom: 16px;
    transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1) !important;
}
.insight-card:hover { 
    transform: translateY(-4px) !important; 
    box-shadow: 0 12px 30px rgba(29, 185, 84, 0.15) !important;
    border-color: var(--border-hover) !important;
}
.insight-title { font-size: 16px; font-weight: 700; color: var(--text-primary); margin-bottom: 6px; }
.insight-desc  { font-size: 14px; color: var(--text-secondary); line-height: 1.6; }

/* ── Track Table Overhaul ── */
.track-row {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 10px 16px;
    border-radius: 6px;
    border-bottom: 1px solid rgba(255,255,255,0.02);
    border-left: 2px solid transparent;
    transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1) !important;
}
.track-row:hover { 
    background: rgba(255, 255, 255, 0.08) !important; 
    transform: translateX(6px) !important;
    border-left: 2px solid var(--spotify-green) !important;
}
.track-rank { font-size: 14px; font-weight: 700; color: var(--text-muted); width: 24px; text-align: right; }
.track-info .track-name { font-size: 15px; font-weight: 600; color: var(--text-primary); margin-bottom: 2px; }
.track-info .track-artist { font-size: 13px; color: var(--text-secondary); }

/* ── Streamlit Selectbox/Radio overrides ── */
[data-testid="stSelectbox"] > div, [data-testid="stMultiSelect"] > div {
    background: var(--bg-card) !important;
    border-color: var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
    transition: all 0.3s ease !important;
}
[data-testid="stSelectbox"] > div:hover, [data-testid="stMultiSelect"] > div:hover {
    border-color: var(--spotify-green) !important;
    box-shadow: 0 0 12px rgba(29, 185, 84, 0.2) !important;
}

.stRadio > div { 
    background: var(--bg-secondary); padding: 4px; border-radius: 8px; border: 1px solid var(--border); 
}
.stRadio label { 
    background: transparent !important; color: var(--text-secondary) !important; padding: 4px 12px !important; 
    transition: all 0.2s ease-in-out !important; cursor: pointer;
}
.stRadio label:hover {
    color: var(--spotify-green) !important;
}
div[data-testid="stRadio"] div[aria-checked="true"] { 
    background: var(--bg-hover) !important; border-radius: 6px; color: var(--text-primary) !important; font-weight: bold; 
    transition: all 0.2s ease-in-out !important;
}

/* ── Sidebar Logo Area ── */
.sidebar-logo {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 24px 16px;
    margin-top: -50px;
    margin-bottom: 30px;
    background: linear-gradient(180deg, rgba(29, 185, 84, 0.1) 0%, transparent 100%);
    border-bottom: 1px solid var(--border);
    border-radius: 12px;
    transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
}
.sidebar-logo:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(29, 185, 84, 0.15);
    border-color: rgba(29, 185, 84, 0.4);
}
.sidebar-logo-text { font-size: 18px; font-weight: 800; color: var(--text-primary); letter-spacing: -0.02em; }
.sidebar-logo-sub  { font-size: 12px; color: var(--spotify-green); font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }

/* Plotly chart background */
.js-plotly-plot, .plot-container { background: transparent !important; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo" style="padding-bottom: 15px;">
        <span style="font-size:32px;">🎵</span>
        <div style="margin-left: 4px;">
            <div class="sidebar-logo-text" style="font-size: 20px;">Spotify Insights</div>
            <div class="sidebar-logo-sub" style="font-size: 11px;">Personal Analytics</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if "page" not in st.session_state:
        st.session_state.page = "Mood Clusters"
        st.session_state.previous_page = "Mood Clusters"
    
    def set_page(page_name):
        st.session_state.page = page_name

    st.button("🎨 &nbsp; Mood Clusters", key="nav_Mood Clusters", width="stretch",
              type="primary" if st.session_state.page == "Mood Clusters" else "secondary",
              on_click=set_page, args=("Mood Clusters",))

    st.button("🎯 &nbsp; Genre Classifier", key="nav_Genre Classifier", width="stretch",
              type="primary" if st.session_state.page == "Genre Classifier" else "secondary",
              on_click=set_page, args=("Genre Classifier",))

    st.button("🔮 &nbsp; Recommender", key="nav_Recommender", width="stretch",
              type="primary" if st.session_state.page == "Recommender" else "secondary",
              on_click=set_page, args=("Recommender",))

    st.markdown("---")
    st.markdown("<p style='font-size:11px;color:#6a6a6a;text-align:center;'>Powered by Streamlit · Plotly</p>", unsafe_allow_html=True)


# ── Router ─────────────────────────────────────────────────────────────────────

page = st.session_state.page

if st.session_state.get("previous_page") != page:
    st.session_state.previous_page = page
    components.html(
        """
        <script>
            var frames = 0;
            function snapToTop() {
                var parent = window.parent.document;
                var scrollNode = parent.querySelector('.main') || parent.querySelector('[data-testid="stAppViewMain"]');
                if (scrollNode) { 
                    scrollNode.scrollTo({top: 0, behavior: 'instant'}); 
                } else {
                    parent.documentElement.scrollTop = 0;
                }
                frames++;
                if (frames < 30) {
                    requestAnimationFrame(snapToTop);
                }
            }
            requestAnimationFrame(snapToTop);
        </script>
        """,
        height=0,
        width=0,
    )

if page == "Mood Clusters":
    render_mood_clusters()
elif page == "Genre Classifier":
    render_genre_classifier()
elif page == "Recommender":
    render_recommender()
