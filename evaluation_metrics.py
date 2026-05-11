import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, precision_score, recall_score, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise.accuracy import rmse as surprise_rmse, mae as surprise_mae

# Load data
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

# COLLABORATIVE FILTERING EVALUATION (Surprise SVD)
# ==========================================

reader = Reader(rating_scale=(0.5, 5.0))
data = Dataset.load_from_df(ratings[["userId", "movieId", "rating"]], reader)
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

model = SVD()
model.fit(trainset)
predictions = model.test(testset)

rmse_value = surprise_rmse(predictions, verbose=False)
mae_value = surprise_mae(predictions, verbose=False)

y_true = [1 if true_r >= 4.0 else 0 for (_, _, true_r) in testset]
y_pred = [1 if pred.est >= 4.0 else 0 for pred in predictions]

precision_value = precision_score(y_true, y_pred, zero_division=0)
recall_value = recall_score(y_true, y_pred, zero_division=0)
f1_value = f1_score(y_true, y_pred, zero_division=0)

print("Collaborative Filtering Evaluation Metrics:")
print(f"RMSE: {rmse_value:.4f}")
print(f"MAE: {mae_value:.4f}")
print(f"Precision: {precision_value:.4f}")
print(f"Recall: {recall_value:.4f}")
print(f"F1-Score: {f1_value:.4f}")

# CONTENT-BASED EVALUATION
# ==========================================

movies["genres"] = movies["genres"].str.replace("|", " ", regex=False)
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres"])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()

def get_content_predictions(user_id, movie_id):
    user_ratings = ratings[ratings['userId'] == user_id]
    if user_ratings.empty:
        return ratings['rating'].mean()

    movie_rows = movies[movies['movieId'] == movie_id]
    if movie_rows.empty:
        return user_ratings['rating'].mean()

    movie_idx = movie_rows.index[0]
    similar_movies = []
    for idx, row in movies.iterrows():
        if movie_id != row['movieId']:
            sim = cosine_sim[movie_idx, idx]
            if sim > 0.5:
                similar_movies.append(row['movieId'])

    similar_ratings = user_ratings[user_ratings['movieId'].isin(similar_movies)]
    if not similar_ratings.empty:
        return similar_ratings['rating'].mean()
    else:
        return user_ratings['rating'].mean()

# Sample evaluation for content-based (small sample due to computation)
test_ratings = ratings.sample(100, random_state=42)
content_predictions = []
for _, row in test_ratings.iterrows():
    pred = get_content_predictions(row['userId'], row['movieId'])
    content_predictions.append(pred)

content_rmse = np.sqrt(mean_squared_error(test_ratings['rating'], content_predictions))
content_mae = mean_absolute_error(test_ratings['rating'], content_predictions)

print("\nContent-Based Filtering Evaluation Metrics (Sample):")
print(f"RMSE: {content_rmse:.4f}")
print(f"MAE: {content_mae:.4f}")

# HYBRID EVALUATION

hybrid_predictions = []
for _, row in test_ratings.iterrows():
    collab_pred = model.predict(row['userId'], row['movieId']).est
    content_pred = get_content_predictions(row['userId'], row['movieId'])
    hybrid_predictions.append(0.5 * collab_pred + 0.5 * content_pred)

hybrid_rmse = np.sqrt(mean_squared_error(test_ratings['rating'], hybrid_predictions))
hybrid_mae = mean_absolute_error(test_ratings['rating'], hybrid_predictions)

print("\nHybrid Model Evaluation Metrics (Sample):")
print(f"RMSE: {hybrid_rmse:.4f}")
print(f"MAE: {hybrid_mae:.4f}")