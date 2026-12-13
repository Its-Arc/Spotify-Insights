# Spotify Music Intelligence Dashboard — ML Extension

## Product Requirements Document (PRD) — Version 4.0

**Project:** Extension of the existing Spotify Insights Dashboard  
**Document version:** 4.0  
**Prepared:** 9 November 2026  
**Implementation environment:** Google Antigravity (AI coding agent)  
**Project type:** Existing-project extension; not a rewrite or a new application  
**Primary framework:** Streamlit  
**Existing repository:** `https://github.com/Its-Arc/Spotify-Insights`

---

## 0. How to use this PRD

This document is the implementation source of truth for the ML extension. Give it to Antigravity together with the existing repository. Antigravity must inspect the actual source code before editing anything.

The README supplied for the existing project describes the intended current application, but it does not expose every implementation detail. Therefore, requirements below distinguish between:

- **Confirmed baseline:** facts stated in the existing README.
- **Required behavior:** behavior the implementation must deliver.
- **Repository verification:** details Antigravity must confirm in the actual files before changing them.

Do not assume that every function, CSS class, import location, or file shown in this PRD already exists. Verify it against the repository.

### Non-negotiable implementation rules

1. Extend the existing project in place. Do not create a replacement application.
2. Do not rewrite, delete, rename, or refactor existing functionality merely to make the extension easier.
3. Preserve the four existing pages and their behavior.
4. Preserve the existing synthetic listening-history dataset and its generation pipeline.
5. Keep the Kaggle tracks dataset separate from the existing listening-history dataset.
6. Make the smallest safe edits to `app.py` and the existing dependency file.
7. Do not invent model metrics, test results, screenshots, or deployment success.
8. Do not commit secrets, API tokens, credentials, or private user data.
9. Do not silently download, overwrite, or replace datasets.
10. Run tests and inspect the final diff before declaring the work complete.

---

# 1. Project overview

## 1.1 Existing product

The existing **Spotify Insights Dashboard** is an interactive personal listening-history analytics application built with Streamlit and Plotly.

The supplied README describes these existing capabilities:

- A Spotify-inspired dark interface with glassmorphism styling.
- Inter typography and Spotify-green accents.
- Sidebar navigation between modular dashboard pages.
- Global Date Range, Genre, and Artist filters for the existing analytics pages.
- Listening behavior analysis using time-based visualizations.
- Track, artist, album, and genre analysis.
- Automated listening insights.
- A synthetic listening-history dataset stored as `spotify_data.parquet`, generated or loaded through `generate_data.py`.

The README lists these existing pages:

1. Overview
2. Listening Behavior
3. Content Analysis
4. Insights

These pages are existing product functionality and must remain operational.

## 1.2 Product vision for the extension

Extend Spotify Insights into a broader **Spotify Music Intelligence Dashboard** by adding a separate ML workspace built on a public Spotify tracks dataset.

The extension will add three capabilities:

1. **Mood Clusters:** use unsupervised learning to group tracks with similar audio-feature profiles and visualize the groups.
2. **Genre Classifier:** use supervised learning to predict a dataset genre label from audio features and evaluate the classifier on held-out data.
3. **Track Recommender:** use content-based nearest-neighbor search to find tracks with similar audio-feature profiles.

The outcome should feel like one coherent product, not three unrelated ML demos attached to a dashboard.

## 1.3 Goals

- Preserve all existing dashboard functionality.
- Add three useful, interactive ML pages that reuse the existing visual language.
- Demonstrate practical use of data cleaning, feature preparation, unsupervised learning, supervised learning, nearest-neighbor search, model evaluation, and interactive visualization.
- Make the ML results technically defensible and explain their limitations.
- Avoid unnecessary computation and memory-heavy pairwise similarity matrices.
- Make local setup and deployment understandable and reproducible.
- Add automated tests for critical data and ML behavior.
- Update the README so the integrated product can be evaluated by recruiters and technical interviewers.

## 1.4 Non-goals

The extension is **not** intended to:

- Replace the original synthetic listening-history dashboard.
- Connect to a user's Spotify account or request Spotify OAuth permissions.
- Stream or play music.
- Call the Spotify Web API at runtime.
- Claim to infer a listener's real emotional state.
- Claim the recommender is personalized from user behavior or collaborative-filtering data.
- Claim that audio-feature similarity proves two songs sound alike to every listener.
- Claim that a genre model has production-grade accuracy before it is evaluated.
- Add a database, backend API, authentication system, or cloud architecture that is not needed for this scope.
- Introduce a large new framework solely for resume value.

---

# 2. Existing repository baseline and protection rules

## 2.1 Existing project structure from the supplied README

The supplied README documents the following structure:

```text
Spotify-Insights/
├── app.py
├── generate_data.py
├── chart_theme.py
├── requirements.txt
├── views/
│   ├── overview.py
│   ├── listening_behavior.py
│   ├── content_analysis.py
│   └── insights.py
└── spotify_data.parquet
```

The actual repository may contain additional files such as `views/__init__.py`, configuration files, or deployment files. Antigravity must inspect the repository and preserve them.

## 2.2 Existing files that must not be changed

Unless an actual integration defect makes a minimal change unavoidable, do not edit:

- `generate_data.py`
- `chart_theme.py`
- `spotify_data.parquet`
- `views/overview.py`
- `views/listening_behavior.py`
- `views/content_analysis.py`
- `views/insights.py`
- Existing CSS, logo, typography, layout, filter widgets, and visual components in `app.py`

The four existing pages must not be refactored as part of this work.

## 2.3 Files expected to be added

```text
Spotify-Insights/
├── app.py                         # Minimal integration edits only
├── load_kaggle_data.py             # New independent dataset loader
├── ml/
│   ├── __init__.py
│   ├── clustering.py
│   ├── classification.py
│   └── recommendation.py
├── views/
│   ├── mood_clusters.py
│   ├── genre_classifier.py
│   └── recommender.py
├── tests/
│   ├── conftest.py
│   ├── test_data_loader.py
│   ├── test_clustering.py
│   ├── test_classification.py
│   └── test_recommendation.py
├── requirements-dev.txt           # Test-only dependencies, if appropriate
├── .gitignore                     # Update safely if one already exists
└── README.md                       # Update existing README; do not replace blindly
```

Do not create duplicate files if equivalent files already exist. If the repository uses a different but sensible test layout, preserve it and document the mapping.

## 2.4 Mandatory repository reconnaissance before editing

Before writing or changing code, Antigravity must:

1. Read the complete existing `README.md`.
2. Read the complete `app.py` and inspect its imports, sidebar, `st.session_state` handling, navigation callbacks, router, CSS, and filter application.
3. Read all four existing page modules sufficiently to understand their render signatures and shared conventions.
4. Read `chart_theme.py`, `generate_data.py`, and `requirements.txt`.
5. Inspect the current Git status and existing uncommitted changes. Do not overwrite the user's work.
6. Confirm the actual Python version and the existing Streamlit API usage.
7. Confirm whether the project already has tests, a `.gitignore`, or deployment configuration.
8. Report any mismatch between the README/this PRD and the actual repository before making the smallest safe integration edits.

If the actual code contradicts a presumed insertion point in this PRD, adapt to the real code. Do not force a literal insertion that breaks the application.

---

# 3. Dataset specification and data governance

## 3.1 Dataset source

Use the Spotify Tracks Dataset by **maharshipandya**.

- Kaggle source: `https://www.kaggle.com/datasets/maharshipandya/spotify-tracks-dataset`
- A public mirror/dataset card is available at: `https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset`
- Expected local filename: `spotify_tracks.csv`
- Expected local location: repository root, unless the actual repository already has a clearly established data directory. If a data directory is used, update every path and setup instruction consistently.

The dataset card currently describes approximately 114,000 rows, about 20.1 MB, and 125 genre labels. Treat these as source metadata, not hard-coded truths. The actual downloaded file must be profiled at runtime because dataset revisions or downloaded copies can differ.

**Licensing requirement:** inspect and record the license shown on the exact Kaggle dataset version being used. Do not assume that a mirror's license automatically establishes the license of the Kaggle source. Retain attribution and follow the source's terms. Do not redistribute the CSV in the repository unless its license permits it.

## 3.2 Separation from the existing dataset

`spotify_tracks.csv` is a separate dataset used only by the three new ML pages.

`spotify_data.parquet` remains the existing synthetic listening-history dataset used by the original four pages.

The two datasets must not be merged, substituted, renamed, or silently converted into each other.

## 3.3 Expected source columns

The downloaded source is expected to contain these relevant columns:

| Column | Expected type | Usage |
|---|---|---|
| `track_id` | string | Track identity; inspect duplicates before using as a unique key |
| `artists` | string | Display metadata |
| `album_name` | string | Display metadata |
| `track_name` | string | Display metadata |
| `popularity` | numeric, 0–100 | Display and optional filtering; not an audio feature |
| `duration_ms` | numeric | Display metadata |
| `explicit` | boolean-like | Display metadata |
| `danceability` | float | ML feature |
| `energy` | float | ML feature |
| `loudness` | float, dB | ML feature |
| `speechiness` | float | ML feature |
| `acousticness` | float | ML feature |
| `instrumentalness` | float | ML feature |
| `liveness` | float | ML feature |
| `valence` | float | ML feature |
| `tempo` | float, BPM | ML feature |
| `track_genre` | string | Classification target and descriptive metadata |

The source may contain extra columns such as `Unnamed: 0`, `key`, `mode`, and `time_signature`. Ignore extra columns unless a future approved scope explicitly uses them. Do not fail merely because harmless extra columns exist.

## 3.4 Audio feature constants

Define this list once in `load_kaggle_data.py` and import it everywhere else. Do not duplicate the list in page files.

```python
AUDIO_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]
```

Keep metadata and target columns separate from `AUDIO_FEATURES`. Do not accidentally train models using `track_name`, `artists`, `track_id`, `popularity`, `duration_ms`, or `track_genre` as input features.

## 3.5 Data-loader responsibilities

Create `load_kaggle_data.py` as the single source of truth for loading and validating the Kaggle dataset.

Required behavior:

1. Read `spotify_tracks.csv` with pandas.
2. Check that all required columns exist. Raise a clear, actionable error listing missing columns.
3. Keep only the required columns listed in this PRD; ignore unrelated source columns.
4. Remove exact duplicate rows.
5. Strip leading/trailing whitespace from string metadata and genre fields.
6. Coerce expected numeric columns safely; invalid conversions become missing values and are handled explicitly.
7. Remove rows missing essential fields: `track_id`, `track_name`, `artists`, `popularity`, `duration_ms`, any `AUDIO_FEATURES` value, or `track_genre`.
8. Treat `album_name` and `explicit` as nullable metadata if the source contains missing values; do not drop otherwise usable tracks solely because optional display metadata is missing. Use a clear display fallback such as `Unknown album` where needed.
9. Validate obvious constraints: popularity in [0, 100], positive duration, finite numeric features, and bounded 0–1 features within a small numeric tolerance. Do not silently clamp bad values; record and remove invalid rows or raise a clear validation error.
10. Reset the index after cleaning.
11. Preserve `track_id` as a string. Do not use `track_name` alone as an identity.
12. Never modify the CSV in place.
13. Return a cleaned DataFrame and expose a data-quality summary for the UI/logs/tests.

Suggested constants:

```python
REQUIRED_COLUMNS = [...]
KEEP_COLUMNS = [...]
BOUNDED_AUDIO_FEATURES = [
    "danceability", "energy", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence"
]
```

The exact implementation may differ, but it must meet the behavioral requirements.

## 3.6 Dataset audit and duplicate identity policy

Do not assume `track_id` is unique merely because it is a Spotify ID. Profile the downloaded dataset and report:

- Raw row count.
- Exact duplicate row count.
- Rows removed for missing/invalid required fields.
- Cleaned row count.
- Distinct `track_id` count.
- Number of IDs appearing more than once.
- Number of IDs associated with more than one `track_genre` label.
- Number of distinct genre labels and rows per genre.
- Feature minima, maxima, and missing-value counts after cleaning.

Task-specific treatment:

**Clustering:** use one row per unique `track_id` so duplicate catalog rows do not artificially weight a track's cluster. For repeated IDs with conflicting metadata, use a deterministic documented selection rule (for example, highest popularity, then stable sort) and record how many rows were collapsed.

**Recommendation:** use one row per unique `track_id`, applying the same deterministic selection rule. A recommendation list must not contain duplicate track IDs or the selected track itself.

**Classification:** conflicting target labels for the same `track_id` create label ambiguity and potential leakage. Identify IDs that map to multiple genre labels. Exclude those IDs from the classification dataset and report the number excluded. For IDs with repeated rows but one consistent genre, keep one deterministic row. The final classification dataset must contain at most one row per `track_id`.

Do not randomly select one of several conflicting genre labels just to keep the row.

## 3.7 Missing dataset behavior

If `spotify_tracks.csv` is missing:

- Do not crash during import of `app.py`.
- Do not prevent the original four pages from loading.
- Show a clear error only when the user opens one of the new ML pages.
- Explain where to place the CSV and link to the source in the page/help text.
- Do not silently substitute synthetic listening-history data.

The data loader should raise a clear `FileNotFoundError` or project-specific exception. The page layer should catch it and render a helpful Streamlit message.

## 3.8 Caching and dataset versioning

Use Streamlit caching deliberately:

- `@st.cache_data` for cleaned data, data profiles, elbow results, and other serializable outputs.
- `@st.cache_resource` for trained scikit-learn model objects, fitted scalers, and fitted nearest-neighbor estimators.
- Do not mutate cached DataFrames in place; use `.copy()` before adding presentation columns.
- Avoid excluding a DataFrame from a cache key with an underscore-prefixed parameter unless a separate, reliable dataset version is included in the cache key.

Implement a dataset fingerprint/version based at minimum on resolved file path, file size, and `mtime_ns`. Pass that version as a normal cache-key argument to expensive model builders. Include a model/config version string where appropriate so changing features or training parameters invalidates old cached objects.

A content hash may be used if desired, but do not re-read and hash the full CSV on every Streamlit rerun without a reason. A file signature check should be lightweight.

---

# 4. Application integration

## 4.1 Scope of `app.py` changes

`app.py` must receive only the minimal edits required to expose the three new pages:

1. Import the three new render functions.
2. Add three new sidebar navigation controls using the existing navigation style and callback conventions.
3. Add three corresponding router branches.

Expected imports, adjusted to the actual repository's import style:

```python
from views.mood_clusters import render_mood_clusters
from views.genre_classifier import render_genre_classifier
from views.recommender import render_recommender
```

Expected page labels:

- `Mood Clusters`
- `Genre Classifier`
- `Recommender`

Expected route behavior:

```python
elif page == "Mood Clusters":
    render_mood_clusters()
elif page == "Genre Classifier":
    render_genre_classifier()
elif page == "Recommender":
    render_recommender()
```

Use the actual router structure and insertion points discovered during reconnaissance.

## 4.2 Navigation requirements

- New controls must use the existing `st.session_state.page` and existing page-change callback if that is how the repository works.
- Use unique Streamlit widget keys.
- Match the existing button widths, active/inactive state, spacing, and emoji conventions.
- Do not change the existing sidebar logo or navigation labels.
- Do not introduce a second navigation system.

## 4.3 Global filters

The current global Date Range, Genre, and Artist filters apply to the existing listening-history pages.

Do **not** pass the existing `df` into the new ML render functions unless a real shared requirement is discovered and approved.

Do **not** apply the existing filters to the Kaggle dataset. The new pages load and filter their own independent dataset.

Do not alter the current filter widgets or their behavior.

## 4.4 Import and startup safety

- Importing the new page modules must not load the Kaggle CSV or train models.
- Expensive work must happen only when the corresponding page needs it, then be cached.
- Missing CSV files must not prevent the existing application from starting.
- Do not load large data or train models at module import time.

---

# 5. Runtime dependencies and compatibility

## 5.1 Runtime dependencies

Inspect the existing `requirements.txt` before editing it. Preserve existing dependencies and constraints unless they are demonstrably incompatible.

Add scikit-learn with a compatible bounded version range, for example:

```text
scikit-learn>=1.4.0,<2.0
```

Because this PRD's navigation examples use Streamlit's `width="stretch"` API, the project must either:

- require a Streamlit version that supports it (minimum `streamlit>=1.48.0`), or
- use an API supported by the existing pinned Streamlit version and keep the dependency floor consistent.

Do not leave a dependency declaration claiming support for versions that the code does not support.

The supplied README shows badges for Python 3.9+, Streamlit 1.32+, and Plotly 5.20+. Antigravity must verify the actual `requirements.txt` and deployed Python runtime. Update README badges/setup requirements only if necessary and after compatibility is tested.

Do not replace the entire requirements file with a guessed list. Add only dependencies that are actually needed. Scikit-learn will provide its own core numerical dependencies; avoid duplicate package declarations unless the app already requires them directly.

## 5.2 Development dependencies

If no test framework is already configured, add a development-only dependency file such as:

```text
pytest>=8.0
```

Do not install test-only tools into the production environment unless needed by the deployment platform.

## 5.3 Version and environment verification

Before implementation is complete:

- Confirm the app imports and runs using the declared dependencies.
- Confirm the Python version supported by the chosen dependency versions.
- Confirm `width="stretch"` or any alternate width argument works in the tested Streamlit version.
- Document the tested Python and key library versions in the README or a reproducibility section.

---

# 6. ML module specifications

All model logic belongs in `ml/`. Streamlit page files belong in `views/` and should primarily handle UI, user input, chart construction, and calls into the ML modules.

## 6.1 `ml/__init__.py`

Create an empty package marker unless the repository already has an established package convention.

## 6.2 `ml/clustering.py` — K-Means mood clustering

### Purpose

Group tracks based on their audio-feature profiles using K-Means and provide human-readable, heuristic cluster descriptions.

### Required functions

Implement cohesive functions equivalent to:

- `compute_inertias(...)`
- `train_kmeans(...)`
- `predict_clusters(...)` or an equivalent sample prediction helper
- `get_pca_coords(...)`
- `assign_mood_labels(...)`
- `get_cluster_profile(...)`

Names may be adjusted to fit good code design, but responsibilities must remain clear and testable.

### Feature preparation

- Use only `AUDIO_FEATURES`.
- Fit `StandardScaler` on the unique-track clustering dataset.
- Fit the final K-Means model using the scaled features.
- Use a fixed random seed (`random_state=42`) for reproducibility.
- Set `n_init` explicitly (for example, 10) rather than relying on version-dependent defaults.
- Expose `n_clusters` as a parameter.
- Validate that the requested number of clusters is smaller than the number of valid rows.

### Elbow method performance

Do not fit 9 elbow models against the entire 114k-row dataset on every rerun.

- Use a deterministic random sample of up to 15,000–20,000 unique tracks for the elbow calculation.
- Calculate inertia for K values 2 through 10.
- Use a fixed random seed for sampling and K-Means.
- Cache the results using the dataset fingerprint, feature list, sample size, and K range as cache-key inputs.
- Label the chart clearly as an elbow analysis on a reproducible sample.
- Do not claim that the elbow method automatically proves the best K. It is a diagnostic to help the user choose a cluster count.

Optional: calculate a silhouette score on a smaller deterministic sample (for example, at most 3,000 rows) for the selected K. If included, clearly label it as sample-based and do not make the page prohibitively slow.

### Final model

- Train the selected K-Means model on the full cleaned unique-track feature set by default.
- Cache the fitted model, scaler, and labels using `@st.cache_resource` and a dataset fingerprint.
- If full-data training proves too slow or unstable on the actual deployment tier, document measured evidence and use a deterministic, configurable training sample. Do not silently switch between full and sampled training.
- Keep the training sample size and seed visible in configuration if sampling is used.

### Correct inverse scaling for mood interpretation

**Critical:** `KMeans.cluster_centers_` are in standardized feature space. Mood rules must not compare these standardized values directly with raw thresholds such as 0.6.

Before interpreting cluster centers, use:

```python
original_centers = scaler.inverse_transform(model.cluster_centers_)
```

Build the profile DataFrame from `original_centers` and compare raw-unit values for energy, danceability, valence, and any other feature used by the rules.

Add unit tests that would fail if standardized centers were compared directly to raw thresholds.

### Human-readable mood labels

Mood labels are heuristic descriptions derived from cluster averages, not labels provided by Spotify and not psychological measurements.

Use transparent, configurable rules based on original-scale centroids. Suggested descriptive labels:

- `High-energy / Danceable`
- `Calm / Positive`
- `Low-energy / Low-valence`
- `High-energy / Less-danceable`
- `Balanced / Mixed`

You may retain friendlier display labels such as Party, Chill, Melancholic, and Intense, but include descriptive language and a tooltip/caption explaining the interpretation.

Rules must:

- use original-scale centroid values;
- be documented in code;
- handle clusters that do not match a rule;
- avoid assigning the exact same display label to multiple clusters without a differentiator;
- remain stable for a given trained model.

Do not imply that the model has discovered an objective emotional state.

### PCA visualization

- Use PCA only for 2D visualization; do not use PCA coordinates as the inputs to the K-Means model.
- Fit the PCA visualization on a deterministic sample of approximately 10,000–15,000 unique tracks.
- Transform the sample using the same fitted StandardScaler as the K-Means model.
- Fit a two-component PCA on the scaled visualization sample and return `PC1`, `PC2` and explained-variance information.
- Predict the selected model's cluster assignment for the visualization sample using the fitted K-Means model.
- Plot a sampled subset rather than all 114k points to keep the browser chart responsive.
- Preserve original row identity when joining sample coordinates, cluster IDs, and track metadata.

### Cluster profile output

For each cluster, calculate:

- Track count and percentage of the clustering dataset.
- Mean energy.
- Mean danceability.
- Mean valence.
- Mean acousticness.
- Mean instrumentalness.
- Mean loudness and tempo where useful.
- Most common `track_genre` values (descriptive only; genre is not a clustering input).

Do not infer a cluster's mood from genre labels. Mood interpretation must come from the audio-feature centroid rules.

## 6.3 `ml/classification.py` — Random Forest genre classification

### Purpose

Predict `track_genre` from the nine audio features and provide honest multiclass evaluation.

### Target classes

Use all valid genre classes present in the cleaned dataset by default, not an arbitrary top-ten subset.

The dataset card currently reports 125 genres. The implementation must derive the actual number of classes from the downloaded file and display it.

If data profiling reveals very rare classes that cannot support a stratified train/test split, handle them explicitly:

- report the affected classes;
- exclude only classes below a documented minimum sample threshold if required;
- show how many rows/classes were excluded;
- never silently call a ten-class model a 125-class model or describe tied categories as the “top ten genres”.

Prefer a full-genre model if the actual data supports it.

### Duplicate and split policy

Use the classification-ready dataset described in Section 3.6:

- one row per `track_id`;
- exclude IDs with conflicting genre labels;
- use a stratified 80/20 train/test split with fixed `random_state=42` where class counts permit;
- verify that no `track_id` occurs in both train and test sets.

### Preprocessing and leakage prevention

Random Forest does not require feature standardization. Do not scale the features simply for appearance or consistency with K-Means.

If any preprocessing transformer is used, fit it only on training data. Split first, fit preprocessing on the training split, and apply the fitted transformation to the test split. A scikit-learn `Pipeline` is preferred when it makes the steps clearer.

Never fit a scaler, feature selector, or other learned preprocessing step on the full dataset before evaluating on the holdout test set.

### Model configuration

Use a reproducible `RandomForestClassifier` with:

- `random_state=42`;
- `n_jobs=-1` where supported by the deployment environment;
- explicit `n_estimators` (a reasonable default such as 150–200);
- a documented class-weight choice if class imbalance is material.

Keep hyperparameters in one configuration location rather than scattering them across the page.

### Baseline model

Train a simple `DummyClassifier` baseline using the training split only. Report baseline test accuracy alongside Random Forest results. This demonstrates whether the model improves over a trivial strategy.

### Required evaluation metrics

Calculate on the held-out test set:

- Accuracy.
- Macro F1-score.
- Weighted F1-score.
- Macro precision.
- Macro recall.
- Baseline accuracy.
- Per-class precision, recall, F1-score, and support.

Use `zero_division=0` where appropriate and handle undefined values explicitly.

Do not display training accuracy as the main result. It may be included as a secondary diagnostic with a clear label. Do not tune the model using the test set.

### Feature importance

- Use the fitted Random Forest's `feature_importances_`.
- Return a DataFrame with feature and importance columns, sorted descending.
- Label it “Random Forest feature importance”.
- Explain that impurity-based feature importance is a model-specific association, not proof of causality.

### Confusion matrix

- Calculate the confusion matrix using held-out test predictions.
- Use normalized values for readability, with a toggle or explanatory caption for raw counts if implemented.
- Because the full dataset may contain 125 classes, do not force all labels into a permanently tiny unreadable chart. Provide an interactive class subset selector (default to a useful subset, such as 10 classes) or another readable drill-down.
- Ensure the displayed label order matches the matrix row/column order.
- Clearly state whether rows represent actual classes and columns represent predicted classes.

### Interactive genre predictor

Provide a form with sliders/inputs for all nine audio features. Use the dataset's observed valid minimum and maximum (or defensible documented bounds covering them) rather than hard-coded ranges that exclude real observations.

Suggested broad safe bounds based on the dataset card are:

- 0–1 for the seven bounded features;
- approximately -60 to +5 dB for loudness;
- approximately 0–250 BPM for tempo.

Prefer data-derived limits and sensible defaults such as feature medians. The actual dataset profile is authoritative.

On submit:

1. Build the feature row in the exact training feature order.
2. Pass it through the same trained model pipeline/preprocessing used at training time.
3. Return the top three predicted genre labels and their model scores.
4. Use session state or a Streamlit form so slider changes do not retrain the model or trigger expensive work on every interaction.

Random Forest `predict_proba` values are model outputs and are not necessarily calibrated probabilities. Label these as **model scores** or **uncalibrated class scores**, not guaranteed confidence or certainty. Add a short explanatory caption.

## 6.4 `ml/recommendation.py` — content-based track recommender

### Purpose

Recommend tracks with similar audio-feature profiles using cosine-distance nearest-neighbor search.

### Important architecture change

Do **not** build or cache a full pairwise cosine similarity matrix.

A 114,000 × 114,000 matrix is unnecessarily large, and even a 10,000 × 10,000 matrix consumes substantial memory. The project does not need to materialize all pairwise similarities to answer one track query.

Use `sklearn.neighbors.NearestNeighbors` with:

```python
NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_jobs=-1,
)
```

Fit the estimator once on the transformed unique-track feature matrix. A query computes only the neighbors required for the selected track. Cache the fitted estimator and preprocessing object with `@st.cache_resource`.

### Dataset size

Use the full cleaned unique-track recommender dataset by default. The NearestNeighbors approach removes the original need to limit the dataset to the top 10,000 tracks solely to avoid a dense 10k × 10k similarity matrix.

This avoids unnecessary popularity bias and gives broader catalog coverage.

If performance testing on the actual deployment environment shows a need to limit rows, introduce a documented configurable cap and state the resulting coverage limitation in the UI. Do not silently select only the most popular tracks.

### Feature preparation

- Use only `AUDIO_FEATURES`.
- Fit one `StandardScaler` on the unique-track recommendation dataset.
- Fit `NearestNeighbors(metric="cosine", algorithm="brute")` on the scaled matrix.
- Cache the scaler and estimator using the dataset fingerprint and a model/config version.
- Keep the feature order fixed and shared between fit and query.

The feature standardization is a modeling choice that gives each input feature comparable scale; document it. Do not imply that cosine distance is a listener preference score.

### Track identity and lookup

- Do not identify the selected item using `track_name` alone.
- Use `track_id` as the internal lookup key after applying the unique-track policy.
- Display a friendly label such as `Track Name — Artist Name (Genre)` in the selectbox.
- Keep the corresponding `track_id` as the selected value.
- Handle unavailable or invalid selections gracefully.

### Recommendation function

Return the top N neighbors for the selected track, excluding the selected track itself by identity.

Suggested result columns:

- `track_id`
- `track_name`
- `artists`
- `album_name`
- `track_genre`
- `popularity`
- `cosine_distance`
- `cosine_similarity`

Sort by ascending cosine distance (or descending cosine similarity). Ensure the result contains no duplicate IDs and no self-match.

Do not call a transformed cosine value a “match probability”. A cosine similarity value may be outside the 0–1 interval depending on the transformed vectors. Display the numeric cosine similarity/distance honestly; do not present an arbitrary percent-match badge.

### Track feature radar charts

For radar chart presentation only, map audio features to a consistent 0–1 display scale. This chart normalization is separate from the scaler used by the recommender.

Use documented display bounds, for example:

- already bounded 0–1 features remain unchanged;
- loudness mapped from a documented dB interval that covers the data (approximately -60 to +5 dB);
- tempo mapped from a documented BPM interval that covers the data (approximately 0 to 250 BPM).

Do not use `(loudness + 60) / 60` if the dataset contains values above 0 dB, because the transformed value can exceed 1. Either use a covering interval or a data-derived display scaler fitted once on the catalog.

### Recommendation comparison

Show:

- the selected track's metadata and audio profile;
- the top 10 recommendations;
- cosine distance/similarity values;
- a radar chart comparing the selected track with the average feature profile of the top five recommendations;
- genre and popularity metadata for context.

The chart must identify the recommendation average as an aggregate of the top five retrieved neighbors. Do not call this personalized recommendation quality.

---

# 7. Streamlit page specifications

All three pages must follow the existing dashboard's layout, typography, spacing, colors, card treatments, chart conventions, and interaction patterns. Reuse existing helpers and classes only after confirming they exist in the actual CSS.

The new pages must not inject new global CSS or alter existing global styles. If an existing CSS class is absent, use standard Streamlit layout components or a small page-local style that does not change the global theme. Do not claim a CSS class exists just because it is listed in an earlier planning document.

## 7.1 Shared page requirements

Each page must:

- expose a function with a clear render entry point;
- load the Kaggle dataset only when the page is opened;
- show a helpful loading state for expensive operations;
- handle missing or invalid data without breaking the whole app;
- show a useful empty/error state rather than a stack trace;
- be independent of the existing global filters;
- use Plotly charts styled consistently with the existing dashboard;
- use responsive Streamlit columns and avoid overcrowded layouts;
- label sample-based visuals and heuristic/model-derived interpretations clearly;
- avoid retraining on every widget interaction;
- show a concise dataset note or source attribution where appropriate.

Suggested Plotly layout tokens, subject to the existing `chart_theme.py` conventions:

```python
layout=dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(18,18,18,0.5)",
    font=dict(color="#FFFFFF", family="Inter"),
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.1)",
        zerolinecolor="rgba(255,255,255,0.1)",
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.1)",
        zerolinecolor="rgba(255,255,255,0.1)",
    ),
)
```

Prefer `chart_theme.py` shared helpers if they can be reused without modifying existing behavior.

## 7.2 `views/mood_clusters.py`

**Render function:** `render_mood_clusters()`  
**Data:** cleaned unique-track dataset from `load_kaggle_data.py` and its task-specific helper  
**Global filters:** do not apply

### Page layout

1. **Header**
   - Title: `🎨 Mood Clusters`
   - Subtitle: explain that tracks are grouped by audio-feature patterns using K-Means.
   - State that mood names are heuristic descriptions.

2. **Dataset context**
   - Show total unique tracks used for clustering.
   - Show number of audio features.
   - Optionally show number of source genre labels as metadata, not as model input.

3. **Elbow curve**
   - Calculate K-Means inertia for K=2 through K=10 on a deterministic sample of up to 15,000–20,000 unique tracks.
   - Plot K on the x-axis and inertia on the y-axis.
   - Title: `Finding a Useful K — Elbow Method`.
   - Explain that the elbow is a diagnostic rather than an automatic answer.

4. **Cluster-count control**
   - Slider: 2–6 clusters, default 4.
   - Use a unique widget key.
   - Changing K should retrieve/train the corresponding cached model.

5. **Model summary**
   - Show selected K and the number of tracks used to fit the final model.
   - If silhouette score is included, label its sample size and explain its interpretation.

6. **PCA scatter plot**
   - Use a deterministic visualization sample of approximately 10,000–15,000 unique tracks.
   - x-axis: PC1; y-axis: PC2.
   - Color by cluster/mood label.
   - Hover fields: track name, artist, genre, and mood label.
   - Title: `Track Mood Map — PCA Projection`.
   - Display explained variance for PC1 and PC2 where practical.
   - Caption: PCA is a 2D projection for visualization; clusters were learned in the original standardized feature space.

7. **Mood/cluster profile cards**
   - One card per cluster.
   - Display heuristic cluster name, track count, percentage, and a concise audio-profile summary.
   - Counts must be based on the full clustering dataset, not only the PCA sample.
   - Use responsive columns; do not create more columns than fit the viewport.

8. **Cluster profile chart/table**
   - Show mean energy, danceability, valence, acousticness, and instrumentalness per cluster.
   - Make the original-unit values interpretable.

9. **Sample tracks per cluster**
   - Use a deterministic random sample of up to five tracks per cluster.
   - Show track name, artist, and genre.
   - Use expanders if this keeps the page compact.

10. **Methodology note**
    - Explain that K-Means groups tracks by the selected audio features.
    - Explain that mood labels are hand-authored heuristics over cluster averages, not an emotion detector.

## 7.3 `views/genre_classifier.py`

**Render function:** `render_genre_classifier()`  
**Data:** classification-ready dataset described in Section 6.3  
**Global filters:** do not apply

### Page layout

1. **Header**
   - Title: `🎯 Genre Classifier`.
   - Subtitle: Random Forest multiclass prediction from audio features.
   - Show the actual number of included genres and training rows after data-quality exclusions.

2. **Training and model status**
   - Train on demand or on first page visit, then cache the trained model and evaluation outputs.
   - Do not train at module import time.
   - Show a loading state while training.
   - If training is unavailable because of insufficient examples or invalid data, show a clear explanation.

3. **Model evaluation KPI row**
   Show at minimum:
   - Test accuracy.
   - Macro F1-score.
   - Weighted F1-score.
   - Baseline accuracy.
   - Number of evaluated genres.

   Use the existing dashboard card styling only if verified in the actual CSS.

4. **Evaluation explanation**
   - Show train/test split ratio and random seed.
   - Show how many conflicting-ID rows/classes were excluded.
   - State that metrics are from held-out test data.

5. **Feature importance chart**
   - Horizontal Plotly bar chart.
   - Feature names sorted by importance.
   - Title: `What Influences the Model? — Random Forest Feature Importance`.
   - Explain that these are model-specific importance values, not causal effects.

6. **Confusion matrix**
   - Plot normalized confusion matrix for an interactive selected subset of genres.
   - Default to a readable subset (for example, 10 genres).
   - Provide a way to change the subset.
   - Clearly label actual vs predicted axes.
   - Do not render a 125-class heatmap as the only view if it is unreadable.

7. **Per-class performance**
   - Provide a sortable table of precision, recall, F1-score, and support for the evaluated genres.
   - This gives users access to class-level behavior beyond the selected confusion matrix.

8. **Interactive predictor**
   - Subheader: `🎵 Predict a Genre`.
   - Nine input controls, organized in two responsive columns or a compact form.
   - Use observed dataset ranges or documented broad bounds that cover observed values.
   - Set sensible defaults from the dataset (such as medians) rather than arbitrary values.
   - Use a form submit button so changing controls does not repeatedly trigger prediction/model work.
   - On submit, display the top three predicted genre labels and their uncalibrated model scores.
   - Explain that scores are model outputs, not guaranteed probabilities.

9. **Limitations note**
   - The target is the dataset's `track_genre` label, not a universal ground-truth genre taxonomy.
   - Genres can overlap musically, and the available audio features may not distinguish all labels reliably.
   - The held-out metrics describe this dataset and split, not guaranteed performance on arbitrary new Spotify tracks.

## 7.4 `views/recommender.py`

**Render function:** `render_recommender()`  
**Data:** full cleaned unique-track recommender dataset by default  
**Global filters:** do not apply

### Page layout

1. **Header**
   - Title: `🔮 Track Recommender`.
   - Subtitle: find tracks with similar audio-feature profiles using cosine-distance nearest-neighbor search.
   - Show the actual catalog size used; do not state `10,000` unless a measured deployment cap is enabled.

2. **Model preparation**
   - Fit/cache the scaler and NearestNeighbors estimator on first page visit.
   - Do not construct an all-pairs similarity matrix.
   - Show a loading state.

3. **Track search**
   - Search/select by a user-friendly label containing track name, artist, and genre.
   - Keep `track_id` as the internal value.
   - Do not use `track_name` as a unique key.
   - Handle same-title songs by different artists.

4. **Selected track card**
   - Track name.
   - Artist.
   - Album (with fallback if missing).
   - Genre.
   - Popularity.
   - Duration, if useful.

5. **Selected track audio profile**
   - Radar chart of normalized display features.
   - Title: `Audio Feature Profile`.
   - Clearly separate chart normalization from the recommender's StandardScaler transformation.

6. **Recommendations**
   - Return the top 10 nearest tracks, excluding the selected track.
   - Show rank, track name, artist, genre, popularity, and cosine distance or cosine similarity.
   - Use the existing track-row styling only if verified in CSS.
   - Do not show arbitrary `XX.X% match` badges.
   - Ensure no duplicate track IDs appear.

7. **Comparison chart**
   - Compare the selected track's normalized audio features with the average normalized features of the top five recommendations.
   - Use clearly differentiated traces and show a legend.
   - Title: `Selected Track vs Top 5 Recommendations`.

8. **Methodology note**
   - State that this is content-based recommendation using audio features.
   - State that cosine proximity is not proof of subjective similarity or user preference.
   - State that popularity and genre are displayed as context but are not recommendation inputs unless explicitly added to the feature design and documented.

---

# 8. Design system and UX requirements

## 8.1 Existing visual direction

The supplied README describes a premium Spotify-inspired dark UI. The earlier PRD lists these design tokens, which Antigravity must verify against the actual `app.py` CSS before reuse:

| Token | Intended value |
|---|---|
| Background | `#121212` |
| Card background | `rgba(36, 36, 36, 0.65)` |
| Card backdrop filter | `blur(10px)` |
| Spotify green | `#1DB954` |
| Dark green | `#17a349` |
| Primary text | `#FFFFFF` |
| Secondary text | `#B3B3B3` |
| Muted text | `#6a6a6a` |
| Border | `rgba(255, 255, 255, 0.1)` |
| Hover border | `rgba(29, 185, 84, 0.5)` |
| Card shadow | `0 8px 32px 0 rgba(0, 0, 0, 0.37)` |
| Card radius | `16px` |
| Font | Inter |

## 8.2 CSS class verification

The earlier PRD mentions these classes:

- `.kpi-card`
- `.kpi-value`
- `.kpi-label`
- `.kpi-icon`
- `.section-header`
- `.insight-card`
- `.insight-title`
- `.insight-desc`
- `.track-row`
- `.track-rank`
- `.track-info`

Antigravity must search the actual CSS and verify each class before use. If a class does not exist or its structure differs, do not invent a dependency on it. Reuse existing styles where possible and use normal Streamlit components otherwise.

## 8.3 UX quality bar

- Consistent page headers and subtitles.
- Clear chart titles, axis labels, legends, and hover labels.
- Useful loading states for model fitting.
- Error messages that tell the user what to do next.
- No horizontal overflow or unreadably dense charts on typical desktop widths.
- Responsive columns and compact cards.
- Consistent spacing and alignment with the existing pages.
- Accessible text contrast and meaningful labels.
- No decorative metric or badge that repeats information already stated.
- Avoid unnecessary animation that slows rendering.

---

# 9. Testing strategy

Testing is required. Do not declare the project complete merely because Streamlit starts or charts render once.

## 9.1 Unit tests

Use small deterministic test fixtures so the test suite does not require the full 114k-row CSV.

### `tests/test_data_loader.py`

Test:

- Required-column validation.
- Extra source columns are ignored safely.
- Exact duplicate rows are removed.
- Leading/trailing whitespace is removed.
- Invalid numeric values are handled.
- Missing required values are removed or raise a clear error according to policy.
- Optional missing album/explicit metadata is handled.
- `track_id` remains a string.
- Duplicate ID and conflicting genre audit counts are correct.
- Unique-track and classification-ready preparation follow the documented policies.
- Missing file error is actionable.
- Dataset signature changes when file metadata changes.

### `tests/test_clustering.py`

Test:

- Feature order is consistent.
- Invalid cluster counts are rejected.
- Training is deterministic with a fixed seed.
- Label/cluster output length matches the input.
- Inverse-scaled centers are used for mood labeling.
- Mood labels are non-empty and distinguish clusters when their heuristic profiles differ.
- PCA output has two coordinates per sampled row and explained-variance values are valid.
- Cluster profile counts sum to the full clustering dataset count.

### `tests/test_classification.py`

Test:

- Conflicting track IDs are excluded from classification data.
- No track ID appears in both train and test sets.
- All eligible labels are encoded and decoded consistently.
- The model trains on a small balanced fixture.
- Metrics are calculated on the test set.
- Feature importance includes the nine features and sorts descending.
- Predictor returns up to three valid labels with descending model scores.
- Feature order at prediction matches training order.
- Rare-class handling is deterministic and visible in the evaluation summary.

### `tests/test_recommendation.py`

Test:

- The nearest-neighbor estimator fits the feature matrix.
- A recommendation query excludes the selected track ID.
- Results contain no duplicate track IDs.
- Results are ordered by increasing cosine distance.
- Same-title tracks with different IDs remain distinguishable.
- Unknown track ID returns a clear empty result or handled error.
- The result schema includes the required metadata and distance/similarity columns.

## 9.2 Integration and manual tests

Verify:

1. The existing four pages still render and behave as before.
2. All three new pages appear in the sidebar.
3. Navigation and active-state styling work.
4. Existing filters still affect only the original pages.
5. New pages do not depend on existing global-filter state.
6. The app starts when `spotify_tracks.csv` is absent and the original pages remain usable.
7. Each new page shows a useful missing-dataset message when opened without the CSV.
8. All model outputs are cached and do not retrain on ordinary widget changes.
9. Track selection handles duplicate titles.
10. Charts remain responsive on the actual dataset.
11. The app runs using the declared dependencies.

## 9.3 Static checks

Run at minimum:

```bash
python -m compileall app.py load_kaggle_data.py ml views
pytest -q
```

Also run any existing project checks. Do not delete or weaken existing tests to make this PRD pass.

## 9.4 Regression evidence

Before completion, provide a concise report containing:

- Tests run and pass/fail counts.
- Any test not run and why.
- Existing pages manually checked.
- New pages manually checked.
- Actual dataset counts after cleaning and task-specific exclusions.
- Actual genre count.
- Actual model metrics, if training completed.
- Any performance or deployment limitation observed.

Do not fabricate screenshots, metrics, or successful deployment results.

---

# 10. Deployment and data delivery

## 10.1 Local setup

The README must explain:

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install runtime dependencies from `requirements.txt`.
4. Install test dependencies if running tests.
5. Download the exact dataset version from the cited source, subject to its license/terms.
6. Place it at the documented path as `spotify_tracks.csv`.
7. Run the app using:

```bash
streamlit run app.py
```

The setup instructions must include a clear message that the original dashboard can still be opened without the ML CSV, but the three new pages require that file.

## 10.2 Dataset storage choice

Do not put the CSV in Streamlit secrets. Secrets are for credentials and configuration, not for storing a dataset file.

Choose and document one deployment path:

**Option A — Commit the CSV:** only if the exact dataset license/terms permit redistribution and repository size is acceptable. Keep the source attribution and dataset version documented.

**Option B — Host the CSV externally:** use a stable, authorized public file location and configure the application to obtain it using a documented URL/configuration setting. Validate download success, expected file type, and reasonable file size. Do not hard-code credentials or a temporary download URL.

**Option C — Manual deployment provisioning:** document how the file is added to the deployed environment using the platform's supported process.

Do not assume that a local file will automatically exist in Streamlit Community Cloud. Do not claim deployment works until the exact selected storage path has been tested.

## 10.3 Streamlit Community Cloud

If deploying to Streamlit Community Cloud:

- Confirm the selected Python version and package compatibility.
- Confirm the dataset is available at runtime using the chosen storage method.
- Keep secrets out of Git.
- Add only necessary secrets/configuration.
- Test cold start and first model-training behavior within the platform's resource limits.
- Confirm the app can still start without a private credential being present.

## 10.4 Dataset attribution

The README must name the dataset author, source URL, retrieval date/version if known, license as verified on the source, and a short explanation of how it is used.

---

# 11. README update requirements

Update the existing README; do not replace its existing project context with a completely unrelated README.

The final README should present the application as one integrated dashboard and include:

1. Project title and concise overview.
2. Existing personal listening-history analytics capabilities.
3. New ML capabilities: Mood Clusters, Genre Classifier, and Track Recommender.
4. Screenshots or GIFs of the seven pages, captured from the real application. Do not create fake product screenshots.
5. A concise architecture/project-structure section.
6. Runtime tech stack.
7. Dataset source, attribution, version, and license note.
8. Explanation of the separate synthetic listening-history and Kaggle tracks datasets.
9. ML methodology: K-Means, PCA visualization, Random Forest, and cosine nearest-neighbor recommendation.
10. Actual evaluation results only after tests/model training.
11. Data preparation and duplicate-ID policy.
12. Local setup and dataset placement instructions.
13. Deployment link only after deployment is verified.
14. Known limitations and future improvements.

Do not put placeholder accuracy values in the final README. If a metric is not available, omit it or clearly mark it as not yet measured.

---

# 12. Resume positioning

The final project should support truthful resume bullets. Use measured results only.

Suggested templates (fill placeholders only after actual implementation and evaluation):

- Extended a Streamlit-based Spotify analytics dashboard with an ML workspace featuring unsupervised track clustering, multiclass genre prediction, and content-based music recommendations.
- Applied K-Means clustering to **[actual unique-track count]** Spotify tracks using nine audio features, with PCA-based visualization and interpretable, heuristic cluster profiles.
- Trained and evaluated a Random Forest classifier across **[actual genre count]** genre labels, achieving **[measured test accuracy]** accuracy and **[measured macro F1]** macro F1 on a held-out test set.
- Built a cosine-distance nearest-neighbor recommender over **[actual unique-track count]** tracks, returning the top 10 audio-feature neighbors without materializing a dense pairwise similarity matrix.

Do not say:

- “125 genres” unless the final training dataset actually contains 125 eligible classes.
- “114k unique tracks” unless the unique-track count is verified.
- “personalized recommendations” unless user-level preference data is actually used.
- “emotion detection” or “detects a user's mood” for heuristic K-Means clusters.
- “X% accuracy” unless it is the measured held-out test accuracy from the final model configuration.

---

# 13. Acceptance criteria / definition of done

The extension is complete only when the relevant items below are satisfied.

## Repository safety and integration

- [ ] Antigravity inspected the actual repository before edits.
- [ ] Existing uncommitted user changes were preserved.
- [ ] Existing four pages remain present and operational.
- [ ] Existing `generate_data.py` and `spotify_data.parquet` are unchanged.
- [ ] Existing global filters and CSS are unchanged unless a specifically documented minimal fix was required.
- [ ] Three new page routes work and use unique widget keys.
- [ ] Missing Kaggle CSV does not prevent the original app from starting.

## Dataset

- [ ] Dataset source, version, and license/terms have been checked and documented.
- [ ] `load_kaggle_data.py` validates required columns.
- [ ] Cleaning and data-quality summary are deterministic and tested.
- [ ] Duplicate `track_id` and conflicting genre-label handling follows Section 3.6.
- [ ] Task-specific dataset counts are visible or available in a data-quality report.
- [ ] Dataset cache invalidates when the file signature changes.

## Mood Clusters

- [ ] K-Means uses the nine audio features and a reproducible seed.
- [ ] Elbow K=2–10 is calculated on a deterministic sample and cached.
- [ ] Final clustering uses the documented full-data or measured sample policy.
- [ ] Cluster centers are inverse-transformed before mood interpretation.
- [ ] PCA is used only for visualization and is sample-based.
- [ ] Scatter plot, cluster cards, profiles, and sample tracks render.
- [ ] Mood descriptions are explicitly labeled heuristic.

## Genre Classifier

- [ ] All eligible genre classes are used by default; exclusions are documented.
- [ ] Classification dataset has no conflicting duplicate track IDs.
- [ ] Train/test split is stratified where possible and IDs do not leak between splits.
- [ ] No preprocessing leakage occurs.
- [ ] Random Forest and DummyClassifier baseline train successfully.
- [ ] Accuracy, macro F1, weighted F1, precision, recall, and per-class metrics are calculated.
- [ ] Feature importance and readable confusion-matrix drill-down render.
- [ ] Interactive prediction returns top three labels in the correct feature order.
- [ ] Prediction scores are described as uncalibrated model scores unless calibrated.

## Recommender

- [ ] Full unique-track catalog is used by default, or a measured cap is documented.
- [ ] NearestNeighbors with cosine distance is used.
- [ ] No dense all-pairs similarity matrix is created.
- [ ] Track identity uses `track_id`, not title alone.
- [ ] Recommendations exclude the selected track and duplicate IDs.
- [ ] Results are ordered by cosine distance.
- [ ] Radar chart normalization covers the actual feature ranges.
- [ ] Similarity is not mislabeled as a percentage match or user preference.

## Quality and deployment

- [ ] Unit tests pass.
- [ ] Static compilation succeeds.
- [ ] Existing and new pages have been manually smoke-tested.
- [ ] Runtime dependency declarations match tested APIs.
- [ ] README contains verified setup and dataset instructions.
- [ ] Dataset hosting/availability is configured and tested for deployment, or deployment is explicitly marked pending.
- [ ] No secrets or unauthorized dataset files were committed.
- [ ] Actual metrics and dataset counts are reported without fabrication.

---

# 14. Antigravity execution plan

Antigravity should implement the work in the following phases. Do not skip repository reconnaissance or regression verification.

## Phase 0 — Inspect and report

1. Inspect the complete repository and Git status.
2. Compare the repository with Sections 2 and 4 of this PRD.
3. Identify actual existing navigation, routing, filters, CSS helpers, and dependency versions.
4. Confirm the actual dataset file is present. If it is absent, implement missing-file handling and continue using small test fixtures; do not invent real-data results.
5. Produce a concise implementation plan and list any blockers or material mismatches.

## Phase 1 — Data foundation

1. Implement `load_kaggle_data.py`.
2. Add schema validation, cleaning, dataset profiling, duplicate-ID audit, and task-specific unique-track/classification-ready preparation.
3. Add dataset fingerprinting and safe Streamlit caching.
4. Add focused unit tests for the loader.
5. Verify the existing app still imports when the dataset file is absent.

## Phase 2 — ML logic

Implement and test the modules independently from the Streamlit UI:

1. `ml/clustering.py`
2. `ml/classification.py`
3. `ml/recommendation.py`

Use small test fixtures for unit tests. Use the actual dataset for final evaluation only when it is present and valid.

## Phase 3 — Streamlit pages

Implement:

1. `views/mood_clusters.py`
2. `views/genre_classifier.py`
3. `views/recommender.py`

Keep ML calculations in `ml/`; keep pages focused on rendering and user interaction.

## Phase 4 — Minimal app integration

1. Add the three imports.
2. Add the three navigation controls.
3. Add the three router branches.
4. Confirm global filters do not apply to the Kaggle pages.
5. Re-run the original four-page smoke tests.

## Phase 5 — Polish and documentation

1. Verify the visual style against actual CSS.
2. Improve chart titles, labels, loading states, errors, and methodology notes.
3. Update README and project structure.
4. Add or update `.gitignore` safely.
5. Document data acquisition and deployment setup.

## Phase 6 — Final verification

1. Run compilation and tests.
2. Run the app locally.
3. Manually open and test all seven pages if the dataset is available.
4. Inspect Git diff and confirm protected files have not been changed.
5. Report completed work, test evidence, actual metrics, known limitations, and anything still requiring user action.

---

# 15. Final instructions to Antigravity

Treat this PRD as a specification, not permission to rewrite the application.

**Before editing:** inspect the existing repository and preserve user changes.

**During implementation:** work incrementally; keep the existing four pages operational; keep the Kaggle dataset independent; avoid all-pairs similarity matrices; avoid data leakage; inverse-transform K-Means centers before applying raw-value rules; use track IDs for identity; cache expensive artifacts with a dataset version in the cache key; and add tests.

**When something in the repository differs from this PRD:** adapt to the actual source code while preserving the requirements. Do not invent missing functions or CSS classes. If a requirement cannot be implemented safely, explain the conflict and implement the safest partial solution rather than damaging existing functionality.

**Before declaring completion:** run the tests, inspect the diff, verify existing pages, and report only results that were actually observed. Do not fabricate model performance, dataset counts, screenshots, or a live deployment URL.

The final deliverable is one integrated, maintainable, tested Spotify Music Intelligence Dashboard that extends the existing Spotify Insights project without breaking it.

---

# 16. Reference links

These references support the dataset and API/methodology choices in this PRD. Re-check them during implementation if a dependency or source version changes.

- Kaggle dataset search/result for **Spotify Tracks Dataset** by maharshipandya: `https://www.kaggle.com/search?q=spotify+in%3Adatasets`
- Dataset card and currently published schema/metadata: `https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset`
- Streamlit 1.48 `st.button` API, including `width="stretch"`: `https://docs.streamlit.io/1.48.0/develop/api-reference/widgets/st.button`
- scikit-learn common pitfalls, including data leakage and fitting preprocessing only on training data: `https://scikit-learn.org/stable/common_pitfalls.html`
- scikit-learn `NearestNeighbors` API: `https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.NearestNeighbors.html`

**End of PRD — Version 4.0**
