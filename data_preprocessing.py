import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
import re

movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

movies.dropna(inplace=True)
ratings.dropna(inplace=True)

movies.drop_duplicates(subset=['movieId'], inplace=True)
ratings.drop_duplicates(subset=['userId', 'movieId'], inplace=True)

ratings["userId"] = ratings["userId"].astype(int)
ratings["movieId"] = ratings["movieId"].astype(int)
ratings["rating"] = ratings["rating"].astype(float)

ratings['timestamp'] = pd.to_datetime(ratings['timestamp'])

def extract_year(title):
    match = re.search(r'\((\d{4})\)', title)
    return int(match.group(1)) if match else None

movies['year'] = movies['title'].apply(extract_year)

movies['genres_list'] = movies['genres'].str.split('|')

mlb = MultiLabelBinarizer()
genres_encoded = mlb.fit_transform(movies['genres_list'])
genres_df = pd.DataFrame(genres_encoded, columns=mlb.classes_, index=movies.index)
movies = pd.concat([movies, genres_df], axis=1)

min_ratings_per_user = 5
min_ratings_per_movie = 5

user_counts = ratings['userId'].value_counts()
movie_counts = ratings['movieId'].value_counts()

active_users = user_counts[user_counts >= min_ratings_per_user].index
popular_movies = movie_counts[movie_counts >= min_ratings_per_movie].index

ratings = ratings[ratings['userId'].isin(active_users) & ratings['movieId'].isin(popular_movies)]

movies = movies[movies['movieId'].isin(ratings['movieId'].unique())]

genre_columns = [col for col in movies.columns if col not in ['movieId', 'title', 'genres', 'genres_list', 'year']]
ratings_with_genres = ratings.merge(movies[['movieId'] + genre_columns], on='movieId', how='left')
user_genre_preferences = ratings_with_genres.groupby('userId')[genre_columns].sum()

def top_genres_for_user(row):
    sorted_genres = row.sort_values(ascending=False)
    top = [genre for genre, value in sorted_genres.items() if value > 0]
    return ", ".join(top[:3]) if top else "Unknown"

user_profiles = ratings.groupby('userId')['rating'].agg(
    rating_count='count',
    average_rating='mean',
    rating_std='std'
).fillna(0).reset_index()
user_profiles['top_genres'] = user_genre_preferences.apply(top_genres_for_user, axis=1).values
user_profiles['average_rating'] = user_profiles['average_rating'].round(3)
user_profiles['rating_std'] = user_profiles['rating_std'].round(3)

movies.to_csv("movies.csv", index=False)
ratings.to_csv("ratings.csv", index=False)
user_profiles.to_csv("users.csv", index=False)

print("Movies Shape:", movies.shape)
print("Ratings Shape:", ratings.shape)
print("Users Shape:", user_profiles.shape)

print(movies.head())
print(ratings.head())
print(user_profiles.head())

print("\nRating Statistics:")
print(ratings['rating'].describe())

print("\nNumber of Active Users:", len(active_users))
print("Number of Popular Movies:", len(popular_movies))
print("Number of User Profiles:", len(user_profiles))