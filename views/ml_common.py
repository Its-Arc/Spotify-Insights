"""
Shared presentation helpers for the three ML workspace pages.

Only existing global CSS classes are reused (``.section-header``,
``.kpi-card``/``.kpi-value``/``.kpi-label``, ``.insight-card``). No global
styles are injected here; the few inline styles used for subtitles match the
existing dark theme tokens.
"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from load_kaggle_data import (
    DATASET_FILENAME,
    KAGGLE_DATASET_URL,
    PROJECT_ROOT,
    DatasetError,
    DatasetFileNotFoundError,
    DatasetValidationError,
    load_kaggle_dataset,
)

TEXT_SECONDARY = "#B3B3B3"


def render_page_header(title: str, subtitle: str) -> None:
    """Page header using the dashboard's existing section-header styling."""
    st.markdown(f'<div class="section-header">{html.escape(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(
            "<p style='color:#B3B3B3;font-size:15px;line-height:1.65;"
            "margin:-20px 0 26px;max-width:920px;'>"
            f"{subtitle}</p>",
            unsafe_allow_html=True,
        )


def kpi_card(icon: str, value: str, label: str) -> None:
    """Metric card matching the existing dashboard KPI markup."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-icon">{icon}</div>
            <div class="kpi-value">{html.escape(str(value))}</div>
            <div class="kpi-label">{html.escape(str(label))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def insight_card(title: str, description: str) -> None:
    """Card using the existing insight-card styling."""
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-title">{html.escape(str(title))}</div>
            <div class="insight-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    """Sub-section heading consistent with the existing pages (#### style)."""
    st.markdown(f"#### {title}")


def format_duration(duration_ms: float) -> str:
    """Format milliseconds as a compact mm:ss duration."""
    try:
        total_seconds = int(round(float(duration_ms) / 1000))
    except (TypeError, ValueError):
        return "—"
    minutes, seconds = divmod(max(total_seconds, 0), 60)
    return f"{minutes}:{seconds:02d}"


def render_missing_dataset_state() -> None:
    """Helpful empty state when the Kaggle CSV is not in the workspace."""
    render_page_header(
        "📂 Dataset required",
        "This ML page needs the public Kaggle Spotify Tracks Dataset. "
        "The original four dashboard pages do not need it and keep working.",
    )
    st.error(
        "The file **spotify_tracks.csv** could not be found in the project root."
    )
    st.markdown(
        f"**1. Download** the dataset from "
        f"[Spotify Tracks Dataset on Kaggle]({KAGGLE_DATASET_URL}).\n\n"
        f"**2. Place the CSV** at `{PROJECT_ROOT / DATASET_FILENAME}`.\n\n"
        "**3. Or point** the `SPOTIFY_TRACKS_CSV` environment variable at the file's "
        "absolute path.\n\n"
        "The loader also accepts the attachment name `spotify dataset.csv` while "
        "that file sits in the project root."
    )
    st.code(str(PROJECT_ROOT / DATASET_FILENAME), language="text")
    st.info(
        "No synthetic data is substituted on these pages: they only run on the "
        "real Kaggle tracks dataset."
    )


def load_ml_dataset() -> tuple[pd.DataFrame, dict, str]:
    """Load the cleaned Kaggle dataset or render a friendly error state.

    Raises ``streamlit.errors.StopException`` (via ``st.stop``) when the data
    cannot be loaded, so the caller can continue assuming valid data.
    """
    try:
        return load_kaggle_dataset()
    except DatasetFileNotFoundError:
        render_missing_dataset_state()
    except DatasetValidationError as exc:
        render_page_header("📂 Dataset validation failed", "The ML pages need the real Kaggle dataset.")
        st.error(str(exc))
    except DatasetError as exc:  # pragma: no cover - defensive
        render_page_header("📂 Dataset error", "The ML pages need the real Kaggle dataset.")
        st.error(str(exc))
    st.stop()
    raise AssertionError("unreachable")  # pragma: no cover
