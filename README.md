<div align="center">

# 🎬 Hybrid Movie Recommendation System

<img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
<img src="https://img.shields.io/badge/Surprise-SVD-6DB33F?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Dataset-MovieLens%20100K-E50914?style=for-the-badge"/>
<img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>

**A hybrid movie recommendation engine that combines Content-Based Filtering (TF-IDF + Cosine Similarity) and Collaborative Filtering (SVD Matrix Factorization) into a unified Streamlit application.**

</div>

![Hybrid movie recommender](preview-hybrid.png)


---

## 📑 Table of Contents

- [Overview](#-overview)
- [Live Demo](#-live-demo)
- [System Architecture](#-system-architecture)
- [Models & Evaluation](#-models--evaluation)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)

---

## 🔍 Overview

This project implements a **Hybrid Recommendation System** for movies, built on the **MovieLens 100K** dataset. It addresses the core limitations of each standalone approach:

- **Content-Based alone** suffers from over-specialization (recommends only very similar genres)
- **Collaborative Filtering alone** has a cold-start problem for new users

By combining both, the hybrid engine achieves better accuracy and broader coverage.

### Key Features

- 🎭 **Content-Based Filtering** — TF-IDF on genres + Cosine Similarity
- 👥 **Collaborative Filtering** — Truncated SVD matrix factorization
- 🔀 **Hybrid Engine** — Weighted average (α=0.5) of normalized scores from both models
- 📊 **EDA Dashboard** — Rating distribution, genre popularity, long-tail analysis
- 👤 **User Profiling** — Per-user genre preferences, rating statistics, and history
- 🖥️ **Interactive Streamlit UI** — Movie selector, user ID input, adjustable top-N

---

## 🎬 Live Demo

**[hybrid-movie-recommendation-system-mma.streamlit.app](https://hybrid-movie-recommendation-system-mma.streamlit.app/)**

---

## 🏗️ System Architecture

```
MovieLens 100K Dataset
        │
        ▼
┌─────────────────────┐
│  data_preprocessing │  ← Cleaning, year extraction, genre encoding,
│        .py          │    SMOTE-ready user profiles, CSV export
└─────────┬───────────┘
          │
    ┌─────┴──────┐
    │            │
    ▼            ▼
┌──────────┐  ┌──────────────────┐
│ Content- │  │  Collaborative   │
│  Based   │  │   Filtering      │
│ Filtering│  │  (Truncated SVD) │
│(TF-IDF + │  │                  │
│ Cosine)  │  │  user_item_matrix│
└────┬─────┘  └───────┬──────────┘
     │                │
     │   Normalize    │
     │  (MinMaxScaler)│
     └────────┬───────┘
              │
              ▼
     ┌─────────────────┐
     │  Hybrid Engine  │  hybrid_score = 0.5 × content + 0.5 × collab
     └────────┬────────┘
              │
              ▼
     ┌─────────────────┐
     │  Streamlit App  │  Interactive UI with evaluation metrics
     └─────────────────┘
```

---

## 🧠 Models & Evaluation

### 1. Content-Based Filtering

Uses **TF-IDF vectorization** on movie genres to represent each movie as a feature vector, then computes **Cosine Similarity** between all movie pairs.

```python
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres"])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
```

**Output:** A ranked list of movies most similar in genre profile to the selected title.

---

### 2. Collaborative Filtering (SVD)

Builds a **User-Item Rating Matrix** and applies **Truncated SVD** (50 components) to decompose it into latent user and item factor matrices.

```python
svd = TruncatedSVD(n_components=50, random_state=42)
user_factors = svd.fit_transform(user_item_matrix)  # shape: (n_users, 50)
item_factors = svd.components_.T                    # shape: (n_movies, 50)
predicted_ratings = np.dot(user_factors, item_factors.T)
```

For **new users** with no rating history, the system falls back to globally popular movies (rated ≥ 10 times, sorted by average rating).

---

### 3. Hybrid Engine

Both scores are normalized to [0, 1] using `MinMaxScaler`, then combined with equal weight:

```
hybrid_score = 0.5 × content_score + 0.5 × collaborative_score
```

The final ranked list is sorted by `hybrid_score` descending.

---

### 📊 Evaluation Metrics

| Metric | Collaborative Filtering |
|---|---|
| **RMSE** | Computed on rated entries in the user-item matrix |
| **MAE** | Computed on rated entries in the user-item matrix |
| **Precision** | Threshold ≥ 4.0 stars (binary classification) |
| **Recall** | Threshold ≥ 4.0 stars (binary classification) |
| **F1-Score** | Harmonic mean of Precision and Recall |

> Content-based and hybrid evaluation are also computed on a 100-sample test set in `evaluation_metrics.py`.

---

## 🗃️ Dataset

**MovieLens 100K** — collected by GroupLens Research

| File | Description |
|---|---|
| `movies.csv` | Movie metadata: `movieId`, `title`, `genres`, `year`, one-hot genre columns |
| `ratings.csv` | User ratings: `userId`, `movieId`, `rating` (0.5–5.0), `timestamp` |
| `users.csv` | Generated user profiles: `rating_count`, `average_rating`, `rating_std`, `top_genres` |

### Preprocessing Steps (`data_preprocessing.py`)

- Drop nulls and duplicates (by `movieId` for movies, by `(userId, movieId)` for ratings)
- Cast types: `userId` → `int`, `movieId` → `int`, `rating` → `float`
- Convert `timestamp` to `datetime`
- Extract `year` from movie title using regex `\(\d{4}\)`
- Split genres into list → apply `MultiLabelBinarizer` for one-hot encoding
- Filter by minimum rating thresholds per user and per movie
- Generate user genre preference profiles

### EDA Highlights (`eda.ipynb`)

- Rating distribution (most ratings cluster at 3.5–4.0)
- Movie popularity long-tail distribution (log scale)
- Average rating per movie histogram
- Average rating vs. popularity scatter (jointplot)
- Most popular genres bar chart

---

## 📁 Project Structure

```
Hybrid-Movie-Recommendation/
│
├── streamlit_app.py         # Main Streamlit application
│
├── collaborative.py         # Surprise SVD training & evaluation
├── content_based.py         # TF-IDF + Cosine Similarity module
├── hybrid_model.py          # Hybrid recommendation engine
├── data_preprocessing.py    # Data cleaning & feature engineering
├── evaluation_metrics.py    # Full evaluation across all three models
│
├── eda.ipynb                # Exploratory Data Analysis notebook
│
├── movies.csv               # Preprocessed movie data
├── ratings.csv              # Preprocessed ratings data
├── users.csv                # Generated user profiles
│
└── requirements.txt         # Python dependencies
```

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.10+

### 1. Clone the repository

```bash
git clone https://github.com/Mahmoud-Mansour5/Hybrid-Movie-Recommendation-System.git
cd Hybrid-Movie-Recommendation
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` includes:

```
pandas
scikit-learn
surprise
streamlit
numpy
matplotlib
```

### 3. (Optional) Re-run preprocessing

```bash
python data_preprocessing.py
```

> This regenerates `movies.csv`, `ratings.csv`, and `users.csv` from scratch.

### 4. Run the Streamlit app

```bash
streamlit run streamlit_app.py
```

---

## 🚀 Usage

1. Open the app at `http://localhost:8501`
2. In the **sidebar**, select a movie from the dropdown
3. Enter a **User ID** (1 to 943 for MovieLens 100K)
4. Adjust the number of recommendations using the slider
5. Toggle **"Show detailed view"** or **"Show visualizations"** as needed
6. Click **🚀 Get Recommendations**

### What you'll see

- **🎭 Content-Based** tab — movies with similar genre profiles, ranked by cosine similarity
- **👥 Collaborative** tab — personalized picks based on users with similar rating patterns
- **🔥 Hybrid** tab — the best of both, showing `content_score`, `collaborative_score`, and final `hybrid_score`
- **📊 Evaluation** section — RMSE, MAE, Precision, Recall, F1 with bar charts

---

## 📚 References

- [MovieLens 100K Dataset — GroupLens](https://grouplens.org/datasets/movielens/100k/)
- [Surprise Library — SVD Documentation](https://surpriselib.com/)
- [scikit-learn TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [scikit-learn TruncatedSVD](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

<div align="center">

*Data Science Tools Course · Alexandria National University · 2026*

</div>
