
# Spotify Lyric Search

A hybrid machine learning model that searches for songs by lyric snippets using TF-IDF vectorization and exact matching.

## Features

- **Hybrid Search**: Combines exact match detection with TF-IDF ranking
- **Fast Performance**: Character-level n-gram analysis for accurate lyric matching
- **High Accuracy**: Top-5 accuracy evaluation on the Spotify Million Song Dataset
- **CLI Interface**: Simple command-line tool for interactive searches

## Requirements

- Python 3.8+
- pandas
- scikit-learn
- numpy

## Installation

```bash
git clone https://github.com/RickOnJava/spotify-lyric-search.git
cd spotify-lyric-search
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Setup

Download the [Spotify Million Song Dataset](https://www.kaggle.com/datasets/saurabhshur/spotify-million-song-dataset) and place `Spotify_Million_Song_Dataset_exported.csv` in the `data/` folder. (Already Have)

## Usage

```bash
python lyric_search.py
```

Enter a lyric snippet when prompted. The model returns the top 5 matching songs with confidence scores.

Optional: Run accuracy evaluation after each search.


## Sample Output

```
🎵 Spotify Lyric Search (Hybrid ML Model) 🎵

Enter a lyric snippet: Look at her face, it's a wonderful face

🔍 Top Predictions:

1. She's My Kind Of Girl — ABBA (Score: 0.9529, Method: Exact Match)
2. They Say It's Wonderful — Irving Berlin (Score: 0.7203, Method: TF-IDF)
3. Wonderful Life — Zucchero (Score: 0.7094, Method: TF-IDF)
4. Your Wonderful Love — The Temptations (Score: 0.675, Method: TF-IDF)
5. Wonderful — Lady Gaga (Score: 0.6388, Method: TF-IDF)

Run model accuracy evaluation? (y/n): y

📊 Model Performance:
Top-5 Accuracy: 1.0
```


## Project Structure

```
spotify-lyric-search/
├── data/
│   └── Spotify_Million_Song_Dataset_exported.csv
├── venv/
├── lyric_search.py
├── requirements.txt
└── README.md
```
