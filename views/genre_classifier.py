"""
Genre Classifier page — Random Forest genre prediction with honest evaluation.
"""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chart_theme import BORDER, SPOTIFY_GREEN, TEXT_SECONDARY, axis_style, base_layout
from load_kaggle_data import (
    AUDIO_FEATURES,
    BOUNDED_AUDIO_FEATURES,
    MIN_CLASS_SAMPLES,
    PIPELINE_VERSION,
    build_classification_dataset,
    load_kaggle_dataset,
)
from ml.classification import (
    CLASSIFIER_FEATURES,
    MODEL_VERSION,
    GenreModelResult,
    confusion_subset,
    default_confusion_labels,
    predict_top_genres,
    train_genre_classifier,
)
from views.ml_common import (
    insight_card,
    kpi_card,
    load_ml_dataset,
    render_page_header,
    section,
)


# ── Cached training ──────────────────────────────────────────────────────────


@st.cache_resource(show_spinner=False, max_entries=2)
def _trained_model(
    signature: str, pipeline_version: str, model_version: str
) -> tuple[GenreModelResult, dict]:
    """Train (once per dataset/model version) and cache the classifier + summary."""
    del signature, pipeline_version, model_version  # cache key only
    df, _, _ = load_kaggle_dataset()
    classification_df, classification_summary = build_classification_dataset(df)
    return train_genre_classifier(classification_df), classification_summary


# ── Chart builders ───────────────────────────────────────────────────────────


def _importance_chart(importance: pd.DataFrame) -> go.Figure:
    ordered = importance.sort_values("importance", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=ordered["importance"],
            y=ordered["feature"],
            orientation="h",
            marker=dict(
                color=ordered["importance"],
                colorscale=[[0, "#0f7a36"], [0.5, "#1DB954"], [1, "#1ed760"]],
                line=dict(width=0),
            ),
            text=ordered["importance"].map(lambda value: f"{value:.3f}"),
            textposition="outside",
            textfont=dict(size=11, color=TEXT_SECONDARY),
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(**base_layout(height=340))
    fig.update_xaxes(**axis_style("Mean decrease in impurity"))
    fig.update_yaxes(**axis_style("", show_grid=False))
    return fig


def _confusion_chart(matrix: pd.DataFrame, labels: list[str]) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=matrix.to_numpy(),
            x=matrix.columns.tolist(),
            y=matrix.index.tolist(),
            colorscale=[[0.0, "#0a0a0a"], [0.35, "#0f7a36"], [0.7, "#1DB954"], [1.0, "#1ed760"]],
            hovertemplate=(
                "Actual: <b>%{y}</b><br>Predicted: <b>%{x}</b>"
                "<br>Row share: %{z:.2f}<extra></extra>"
            ),
            colorbar=dict(
                title=dict(text="Row share", font=dict(color=TEXT_SECONDARY, size=11)),
                tickfont=dict(color=TEXT_SECONDARY, size=10),
                bgcolor="rgba(0,0,0,0)",
                bordercolor=BORDER,
            ),
        )
    )
    fig.update_layout(**base_layout(height=max(430, 30 * len(labels) + 120)))
    fig.update_xaxes(**axis_style("Predicted genre"), tickangle=-40)
    fig.update_yaxes(**axis_style("Actual genre"))
    return fig


# ── Predictor inputs ─────────────────────────────────────────────────────────


# Fixed input ranges for the two metadata inputs, which the audio-feature
# audit summary does not describe.
_METADATA_BOUNDS: dict[str, tuple[float, float, float, float]] = {
    "popularity": (0.0, 100.0, 50.0, 1.0),
    "duration_ms": (0.0, 1_800_000.0, 210_000.0, 5_000.0),
}

_FEATURE_LABELS: dict[str, str] = {
    "popularity": "Popularity (0-100)",
    "duration_ms": "Duration (ms)",
}


def _feature_bounds(quality: dict) -> dict[str, tuple[float, float, float, float]]:
    """Per-feature (min, max, default, step) from observed dataset statistics."""
    bounds: dict[str, tuple[float, float, float, float]] = {}
    feature_stats = quality.get("feature_summary", {})
    for feature in CLASSIFIER_FEATURES:
        if feature in _METADATA_BOUNDS:
            bounds[feature] = _METADATA_BOUNDS[feature]
            continue
        stats = feature_stats.get(feature, {})
        observed_min = float(stats.get("min", 0.0))
        observed_max = float(stats.get("max", 1.0))
        median = float(stats.get("median", 0.5))

        if feature in BOUNDED_AUDIO_FEATURES:
            low, high, step = 0.0, 1.0, 0.01
        elif feature == "loudness":
            low = min(-60.0, math.floor(observed_min))
            high = max(5.0, math.ceil(observed_max))
            step = 0.5
        else:  # tempo
            low = min(0.0, math.floor(observed_min))
            high = max(250.0, math.ceil(observed_max))
            step = 1.0
        default = min(max(median, low), high)
        bounds[feature] = (low, high, default, step)
    return bounds


# ── Page ─────────────────────────────────────────────────────────────────────


def render_genre_classifier() -> None:
    """Render the Genre Classifier page."""
    render_page_header(
        "🎯 Genre Classifier",
        "A Random Forest trained on 9 audio features plus popularity and "
        "duration to predict genre across 114 labels.",
    )

    df, quality, signature = load_ml_dataset()

    context = st.columns(4)
    with context[0]:
        kpi_card("🎵", f"{quality['unique_track_ids']:,}", "Unique Tracks")
    with context[1]:
        kpi_card("🏷️", f"{quality['genre_count']:,}", "Genre Labels in Data")
    with context[2]:
        kpi_card("🎚️", str(len(AUDIO_FEATURES)), "Audio Features")
    with context[3]:
        kpi_card("⚠️", f"{quality['conflicting_id_count']:,}", "Conflicting Track IDs")

    # ── Training ─────────────────────────────────────────────────────────────
    section("Training & Model Status")
    st.caption(
        "The model trains on first visit per dataset version and is then cached. "
        "Changing widgets below does not retrain it."
    )

    if not st.session_state.get("genre_training_notice_shown"):
        st.info(
            "Training a Random Forest across ~70k tracks and 100+ genre classes takes "
            "roughly a minute on first load. Later visits reuse the cached model."
        )

    with st.spinner("Training Random Forest and evaluating on the held-out split…"):
        result, _classification_summary = _trained_model(
            signature, PIPELINE_VERSION, MODEL_VERSION
        )
    st.session_state["genre_training_notice_shown"] = True

    metrics = result.metrics
    metric_cols = st.columns(5)
    with metric_cols[0]:
        kpi_card("✅", f"{metrics['accuracy'] * 100:.1f}%", "Test Accuracy")
    with metric_cols[1]:
        kpi_card("📊", f"{metrics['macro_f1']:.3f}", "Macro F1")
    with metric_cols[2]:
        kpi_card("⚖️", f"{metrics['weighted_f1']:.3f}", "Weighted F1")
    with metric_cols[3]:
        kpi_card("🎲", f"{metrics['baseline_accuracy'] * 100:.1f}%", "Baseline Accuracy")
    with metric_cols[4]:
        kpi_card("🏷️", f"{result.n_classes:,}", "Evaluated Genres")

    with st.expander("Evaluation details & diagnostics"):
        st.markdown(
            f"- **Held-out metrics:** accuracy {metrics['accuracy']:.4f}, macro F1 "
            f"{metrics['macro_f1']:.4f}, weighted F1 {metrics['weighted_f1']:.4f}, "
            f"macro precision {metrics['macro_precision']:.4f}, macro recall "
            f"{metrics['macro_recall']:.4f}.\n"
            f"- **Baseline:** the majority-class DummyClassifier scores "
            f"{metrics['baseline_accuracy']:.4f} test accuracy.\n"
            f"- **Top-3 accuracy:** {metrics['top3_accuracy']:.4f} of held-out tracks "
            "have the true genre among the model's three highest-scoring genres.\n"
            f"- **Training accuracy:** {metrics['train_accuracy']:.4f}. This is only "
            "an overfitting diagnostic — it is not a performance claim for unseen tracks.\n"
            "- **No preprocessing:** Random Forest does not need scaling, so no "
            "transformer is fitted (and no leakage is possible through one).\n"
            "- **Rare classes:** classes with fewer than "
            f"{MIN_CLASS_SAMPLES} tracks are excluded before splitting and reported."
        )

    # ── Feature importance ───────────────────────────────────────────────────
    section("What Influences the Model? — Random Forest Feature Importance")
    st.plotly_chart(
        _importance_chart(result.feature_importance),
        width="stretch",
        config={"displayModeBar": False},
    )

    # ── Confusion matrix ─────────────────────────────────────────────────────
    section("Confusion Matrix (Held-Out Test Set)")
    default_labels = default_confusion_labels(result.per_class, n=10)
    selected_labels = st.multiselect(
        "Genres to display",
        options=list(result.classes),
        default=default_labels,
        max_selections=20,
        key="genre_confusion_labels",
        help="Defaults to the ten best-supported genres. Select up to 20 for a readable matrix.",
    )
    if not selected_labels:
        st.info("Select at least one genre to display the confusion matrix.")
    else:
        matrix = confusion_subset(result.confusion, selected_labels, normalize=True)
        st.plotly_chart(
            _confusion_chart(matrix, selected_labels),
            width="stretch",
            config={"displayModeBar": False},
        )

    # ── Per-class performance ────────────────────────────────────────────────
    with st.expander("Per-class performance table"):
        table = result.per_class.copy()
        table.columns = ["Genre", "Precision", "Recall", "F1 score", "Support"]
        st.dataframe(
            table.style.format(
                {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1 score": "{:.3f}"}
            ),
            width="stretch",
            hide_index=True,
        )

    # ── Interactive predictor ────────────────────────────────────────────────
    section("🎵 Predict a Genre")
    st.caption(
        "Inputs default to dataset medians and use ranges that cover the observed "
        "values. Change the sliders, then submit — the cached model is reused."
    )

    bounds = _feature_bounds(quality)
    with st.form("genre_prediction_form"):
        columns = st.columns(3)
        prediction_inputs: dict[str, float] = {}
        for index, feature in enumerate(CLASSIFIER_FEATURES):
            low, high, default, step = bounds[feature]
            with columns[index % 3]:
                prediction_inputs[feature] = st.slider(
                    _FEATURE_LABELS.get(feature, feature.replace("_", " ").title()),
                    min_value=float(low),
                    max_value=float(high),
                    value=float(round(default, 3)),
                    step=float(step),
                    key=f"genre_predict_{feature}",
                )
        submitted = st.form_submit_button("Predict genre", type="primary", width="stretch")

    if submitted:
        try:
            st.session_state["genre_predictions"] = predict_top_genres(
                prediction_inputs, result.model, top_k=3
            )
            st.session_state["genre_prediction_error"] = None
        except ValueError as exc:  # pragma: no cover - defensive
            st.session_state["genre_predictions"] = None
            st.session_state["genre_prediction_error"] = str(exc)

    error = st.session_state.get("genre_prediction_error")
    predictions: pd.DataFrame | None = st.session_state.get("genre_predictions")
    if error:
        st.error(f"Could not produce a prediction: {error}")
    if predictions is not None and not predictions.empty:
        prediction_cols = st.columns(len(predictions))
        for column, (_, row) in zip(prediction_cols, predictions.iterrows()):
            with column:
                insight_card(
                    str(row["genre"]),
                    f"Model score <b>{row['model_score']:.3f}</b>",
                )
        st.caption(
            "Scores are Random Forest `predict_proba` outputs. They are **uncalibrated "
            "class scores**, not guaranteed probabilities or certainty."
        )


__all__ = ["render_genre_classifier"]
