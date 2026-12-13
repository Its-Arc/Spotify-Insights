# 🎵 Spotify Music Intelligence Dashboard

A three-page **Streamlit** app for exploring 114,000 Spotify tracks with machine
learning: unsupervised **mood clustering**, a **genre classifier**, and a
**content-based track recommender**. Everything runs on the public Kaggle
*Spotify Tracks Dataset* and the app's own dark, Spotify-inspired UI.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.20+-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

---

## Overview

| Page | Technique | Question it answers |
|---|---|---|
| 🎨 **Mood Clusters** | K-Means + PCA (scikit-learn) | Which recurring audio-feature profiles exist in the catalogue? |
| 🎯 **Genre Classifier** | Random Forest (300 trees) | How well can nine audio features plus popularity and duration predict the dataset's genre label? |
| 🔮 **Recommender** | Cosine `NearestNeighbors` (brute force) | Which tracks have the closest audio-feature profile to this one? |

All three pages share the dataset, the loader, the caching layer and the visual
language. There are no logins, no external APIs, no database, and no synthetic
data anywhere in the running app: if the Kaggle CSV is missing, each page shows
a setup screen instead of a traceback.

---

## ✨ Features

### Shared shell

- Dark glassmorphism theme (custom CSS), Inter typography, Spotify green accents.
- Sidebar with the three pages; the active page is highlighted.
- Scroll-to-top on navigation.
- Every expensive artefact (cleaned data, K-Means fit, Random Forest, neighbour
  index) is cached and keyed by the dataset signature and a pipeline/model
  version, so reruns and widget changes do not retrain.
- Explicit empty state with download instructions when the CSV is absent.

### 🎨 Mood Clusters

- KPI row: unique tracks, audio-feature count, genre labels, collapsed duplicate
  rows.
- **Elbow diagnostic:** inertia for K = 2–10 on a deterministic sample of up to
  15,000 unique tracks.
- **K slider:** K = 2–6, default 4; the model for a chosen K is cached.
- **Track mood map:** two-component PCA projection of up to 12,000 sampled
  tracks, coloured by cluster (PCA is visualisation only, never a model input).
- **Mood profile cards:** cluster name, size, share, original-unit feature
  averages and the three most frequent genres.
- **Average profile chart:** grouped bar chart of energy, danceability, valence,
  acousticness and instrumentalness over the full cluster, plus an expandable
  profile table.
- **Sample tracks:** a deterministic (seed 42) sample of up to five tracks per
  cluster.
- Sample-based silhouette score displayed for the selected K.

### 🎯 Genre Classifier

- KPI row: unique tracks, genre labels, audio features, conflicting track IDs.
- **Held-out evaluation:** stratified 80/20 split, five headline cards
  (accuracy, macro F1, weighted F1, majority-class baseline, evaluated classes),
  and an expander with precision/recall and overfitting diagnostics.
- **Feature importance:** horizontal bar chart of impurity-based importances.
- **Interactive confusion matrix:** normalised by row, defaulting to the ten
  best-supported genres, up to 20 selectable.
- **Per-class table:** precision, recall, F1 and support for every class.
- **Predict a Genre:** an eleven-input form (defaults = dataset medians, ranges
  cover observed values) returning the top three genres with their model scores,
  clearly labelled as uncalibrated outputs.

### 🔮 Recommender

- KPI row: catalogue size, audio features, distance metric, "all-pairs matrix:
  not built".
- **Search** tracks by name or artist (case-insensitive substring), or start
  from the 25 most popular tracks.
- **Top 10 nearest tracks** with rank, artist, genre, cosine distance, numeric
  similarity (1 − distance) and popularity, plus an expandable table.
- **Radar charts:** the selected track's normalised audio profile, and the
  selected track against the average of its top five neighbours.
- The neighbour index is fitted once per dataset version; a query computes only
  the neighbours it needs, so no 89,740 × 89,740 similarity matrix is built.

---

## 📂 Project structure

```text
Spotify Insights/
├── app.py                    # Entry point: page config, global CSS, sidebar, router
├── chart_theme.py            # Shared Plotly theme tokens and axis helpers
├── load_kaggle_data.py       # CSV resolution, validation, cleaning, audit, caching
├── ml/
│   ├── __init__.py
│   ├── clustering.py         # StandardScaler + KMeans + PCA + heuristic mood labels
│   ├── classification.py     # Random Forest, split, metrics, prediction
│   └── recommendation.py     # Cosine NearestNeighbors + radar display scaling
├── views/
│   ├── __init__.py
│   ├── ml_common.py          # Shared header, KPI/insight cards, dataset states
│   ├── mood_clusters.py      # Mood Clusters page
│   ├── genre_classifier.py   # Genre Classifier page
│   └── recommender.py        # Track Recommender page
├── tests/
│   ├── conftest.py           # Deterministic fixtures with deliberate data defects
│   ├── test_data_loader.py
│   ├── test_classification.py
│   ├── test_clustering.py
│   └── test_recommendation.py
├── requirements.txt          # Runtime dependencies
├── requirements-dev.txt      # Runtime + pytest
├── pytest.ini                # Test paths and warning filter
├── spotify_tracks.csv        # Kaggle dataset, not committed (or 'spotify dataset.csv')
└── README.md
```

---

## 💾 Datasets

**Source:** *Spotify Tracks Dataset* by **Maharshi Pandya** on Kaggle —
<https://www.kaggle.com/datasets/maharshipandya/spotify-tracks-dataset>

- 114,000 rows and 114 genre labels, with track metadata, popularity,
  duration and nine audio features.
- Kaggle lists the database under the **Open Database License (ODbL) 1.0**,
  with the contents © the original authors.
- The CSV is **not redistributed in this repository** and is listed in
  `.gitignore`; download it yourself and follow the source's terms.
- The app never downloads, renames or modifies the file — it reads a local copy.

### Where the loader looks (first match wins)

1. An explicit path passed to the loader API.
2. The `SPOTIFY_TRACKS_CSV` environment variable.
3. `spotify_tracks.csv` in the project root (documented name).
4. `spotify dataset.csv` in the project root (the common attachment name).

### Duplicate-ID policy

The Kaggle file repeats some `track_id` values (sometimes with different genre
labels). Two deliberate policies:

- **Clustering and recommendation** collapse to one row per `track_id`: keep the
  highest-popularity row, breaking ties with the original file order (stable
  sort). This yields the 89,740-track catalogue.
- **Classification** excludes every `track_id` whose rows disagree on
  `track_genre` (ambiguous label, potential leakage), then keeps one row per
  remaining ID. Classes with fewer than 10 tracks would also be excluded and
  reported; none are in this dataset.

---

## 🧠 Models

### 1. Mood Clusters — `ml/clustering.py`

| Aspect | Choice |
|---|---|
| Features | `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo` |
| Preprocessing | one `StandardScaler`, fitted on the full unique-track catalogue |
| Model | `KMeans(n_clusters=K, random_state=42, n_init=10)` on all 89,740 unique tracks |
| K range | 2–6 in the UI (default 4); elbow chart covers 2–10 |
| Elbow | inertia on a deterministic 15,000-track sample |
| Visualisation | `PCA(n_components=2)` on a deterministic 12,000-track sample, using the K-Means scaler; never a clustering input |
| Silhouette | euclidean score on a deterministic 3,000-track sample, reported as sample-based |

### 2. Genre Classifier — `ml/classification.py`

| Aspect | Choice |
|---|---|
| Target | the dataset's `track_genre` label |
| Features | the nine audio features plus `popularity` and `duration_ms` |
| Data | one row per `track_id`, conflicting-ID rows excluded → 73,441 rows |
| Split | stratified 80/20, `random_state=42`, verified disjoint `track_id` sets |
| Preprocessing | none — Random Forest needs no scaling, so nothing can leak |
| Model | `RandomForestClassifier(n_estimators=300, max_depth=25, min_samples_split=5, min_samples_leaf=2, max_features="log2", n_jobs=-1, random_state=42)` |
| Baseline | `DummyClassifier(strategy="most_frequent")` fitted on the training split |
| Metrics | held-out accuracy, top-3 accuracy, macro/weighted F1, macro precision/recall, per-class precision/recall/F1/support |
| Predictor | the nine audio features plus two metadata inputs, assembled in the exact training feature order; scores are **uncalibrated** `predict_proba` outputs |

### 3. Recommender — `ml/recommendation.py`

| Aspect | Choice |
|---|---|
| Features | the same nine audio features, standardised with one `StandardScaler` |
| Index | `NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=-1)`, fitted once |
| Query | returns only the requested neighbours; no all-pairs matrix |
| Identity | `track_id`; the query track and duplicate IDs are excluded |
| Ordering | ascending cosine distance; similarity reported as 1 − distance |
| Display scaling | radar charts map features to 0–1 using documented bounds (0–1 features unchanged, loudness −60…+5 dB, tempo 0…250 BPM, widened if the data exceeds them) — separate from the model's `StandardScaler` |

---

## 📈 Measured results

Everything below was produced by running this code on the Kaggle CSV
(November 2026). No values are estimated.

### Data audit

| Metric | Value |
|---|---|
| Raw CSV rows | 114,000 |
| Exact duplicate rows removed | 450 |
| Rows removed for missing required fields | 1 |
| Rows removed by range/type checks | 0 |
| Cleaned rows | 113,549 |
| Distinct `track_id` values | 89,740 |
| Rows collapsed by the unique-track policy | 23,809 |
| Track IDs with conflicting genre labels | 16,299 |
| Rows belonging to conflicting IDs | 40,108 |
| Genre labels in cleaned data | 114 |
| Classification rows (conflicts removed) | 73,441 |
| Evaluated genre classes | 112 |
| Rare classes excluded by the 10-track threshold | 0 |

### Random Forest genre classifier

| Metric | Held-out test value |
|---|---|
| Accuracy | **0.4746** (47.5%) |
| Macro F1 | **0.4280** |
| Weighted F1 | 0.4605 |
| Top-3 accuracy | 0.6772 |
| Macro precision | 0.4960 |
| Macro recall | 0.4255 |
| Majority-class baseline accuracy | 0.0136 |
| Training / test rows | 58,752 / 14,689 |
| Classes | 112 |
| Training accuracy (diagnostic only) | 0.9908 |

Top impurity-based importances: popularity 0.144, duration 0.100,
acousticness 0.095. The tuned model beats the baseline by a wide margin, but
47.5% across 112 overlapping genre labels remains a modest result and is
reported as measured.

### Mood clusters (K = 4)

| Metric | Value |
|---|---|
| Tracks fitted | 89,740 |
| Silhouette (3,000-track sample) | 0.174 |
| PCA explained variance | PC1 32.2%, PC2 16.1% |
| Cluster sizes | 36,710 (Party) · 27,507 (Intense, darker) · 18,504 (Melancholic) · 7,019 (Intense, brighter) |

A silhouette of ≈0.17 indicates weak-to-moderate separation: the clusters are
useful descriptive groupings, not natural kinds.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or newer (verified on 3.13.7)
- `pip`

### Installation

```bash
git clone https://github.com/Its-Arc/Spotify-Insights.git
cd "Spotify Insights"

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
# optional, for the test suite
pip install -r requirements-dev.txt
```

### Dataset placement

1. Download the CSV from the Kaggle page above.
2. Save it in the project root as **`spotify_tracks.csv`** — or keep the
   attachment name `spotify dataset.csv`, which the loader also accepts.
3. Or set `SPOTIFY_TRACKS_CSV` to the file's absolute path.

Without the file the app still starts: each page renders a "Dataset required"
screen with the download link and expected path.

### Run

```bash
streamlit run app.py
```

Then open <http://localhost:8501>. The Mood Clusters page loads first.

### Test

```bash
pytest -q
```

---

## 🧪 Testing

61 tests covering data cleaning, model determinism, split integrity and
recommendation correctness. Run with: `pytest -q`

---

## 🛠️ Tech stack

- **Framework:** Streamlit
- **Visualisation:** Plotly
- **Data:** pandas, NumPy
- **ML:** scikit-learn (StandardScaler, KMeans, PCA, RandomForest,
  NearestNeighbors, metrics) and SciPy
- **Design:** custom CSS glassmorphism, Inter, Spotify-inspired dark palette

**Verified environment:** Python 3.13.7, Streamlit 1.56.0, pandas 3.0.2,
NumPy 2.4.4, Plotly 6.7.0, scikit-learn 1.9.1, SciPy 1.17.1, pytest 9.2.0.

`requirements.txt` declares lower floors. Streamlit is pinned to `>=1.50`
because the UI uses `st.dataframe(width="stretch")` (1.49+) and
`st.form_submit_button(width=...)` (1.50+); scikit-learn is capped `<2.0`.

---