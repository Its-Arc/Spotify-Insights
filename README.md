# 🎵 Spotify Insights Dashboard

A premium, interactive analytics dashboard built with **Streamlit** and **Plotly** to visualize personal listening history. This project offers deep insights into listening habits, genre preferences, and artist engagement with a sleek, modern UI inspired by the Spotify brand.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.20+-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

---

## ✨ Features

- **🏠 Comprehensive Overview**: Instant access to key metrics like total listening time, unique artists, and top genres.
- **📈 Listening Behavior**: Interactive heatmaps and time-series charts showing *when* you listen most (hour of day, day of week).
- **🎸 Content Analysis**: Deep dive into your favorite tracks, albums, and artists with popularity rankings and genre distribution.
- **💡 Smart Insights**: Automated data stories and patterns discovered within your listening history.
- **🌗 Premium UI/UX**: Custom glassmorphic design system featuring:
    - Dynamic hover effects and animations.
    - Responsive sidebar navigation.
    - Integrated global filters for Date, Genre, and Artist.
    - Seamless page transitions with automatic scroll-to-top.

---

## 🛠️ Tech Stack

- **Framework**: [Streamlit](https://streamlit.io/) (Data-centric UI)
- **Visualizations**: [Plotly](https://plotly.com/python/) (High-fidelity interactive charts)
- **Data Handling**: [Pandas](https://pandas.pydata.org/) & [PyArrow](https://arrow.apache.org/) (Efficient Parquet processing)
- **Design**: Custom CSS with **Glassmorphism**, **Inter** Typography, and a custom Spotify-inspired dark theme.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher
- `pip` (Python package manager)

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Its-Arc/Spotify-Insights.git
   cd Spotify-Insights
   ```

2. **Set up a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Running the App

Start the Streamlit server:
```bash
streamlit run app.py
```

*Note: On the first run, the app will automatically generate a synthetic dataset (`spotify_data.parquet`) if none is found.*

---

## 📂 Project Structure

```text
Spotify-Insights/
├── app.py              # Main entry point & routing
├── generate_data.py    # Synthetic data generator & loader
├── chart_theme.py      # Shared Plotly styling tokens
├── requirements.txt    # Project dependencies
├── views/              # Modular dashboard pages
│   ├── overview.py
│   ├── listening_behavior.py
│   ├── content_analysis.py
│   └── insights.py
└── spotify_data.parquet # Listening history dataset
```

---

## 📊 Data Schema

The dashboard processes a listening history dataset with the following fields:
- `played_at`: Timestamp of the track.
- `track_name` / `artist_name` / `album_name`: Metadata.
- `genre` / `sub_genre`: Categorization.
- `ms_played`: Duration spent listening.
- `skipped`: Boolean indicating if the track was skipped.
- `device_type`: Mobile, Desktop, or Tablet.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.

---

**Developed with ❤️ by [Its-Arc](https://github.com/Its-Arc)**
