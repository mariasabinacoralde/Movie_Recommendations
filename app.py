
from flask import Flask, render_template, request
import pandas as pd
import os

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Create Flask application
app = Flask(__name__)


# Load movie dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "dataset", "movies.csv")

# Check if the dataset exists
if not os.path.exists(DATA_PATH):
    print("Dataset file not found!")
    print("Please check your dataset folder.")
else:
    print("Dataset found!")

    movies = pd.read_csv(DATA_PATH, encoding="utf-8")

    print("Dataset loaded successfully!")
    print(movies.head())


# Make sure the dataset has an ID column
if "id" not in movies.columns:
    movies.insert(0, "id", range(1, len(movies) + 1))


# Prepare movie genres
movies["genre"] = movies["genre"].fillna("")


# Create movie recommendation system
vectorizer = CountVectorizer()

if movies["genre"].str.strip().ne("").any():
    genre_matrix = vectorizer.fit_transform(movies["genre"])
    similarity = cosine_similarity(genre_matrix)
else:
    similarity = None


# Function for movie recommendations
def recommend_movies(movie_id):

    movie_index = movies[movies["id"] == movie_id].index

    if len(movie_index) == 0 or similarity is None:
        return []

    movie_index = movie_index[0]

    # Get similarity scores
    scores = list(enumerate(similarity[movie_index]))

    # Sort movies based on similarity
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    # Remove the selected movie
    scores = [item for item in scores if item[0] != movie_index]

    # Get the top 5 recommended movies
    scores = scores[:5]

    recommended = []

    for index, score in scores:
        recommended.append(movies.iloc[index].to_dict())

    return recommended


# Home page
@app.route("/")
def index():

    return render_template("index.html")


# Movies page
@app.route("/movies")
def movies():

    search = request.args.get("search", "").strip()

    movie_list = globals()["movies"].to_dict(orient="records")

    # Search movies by title or genre
    if search:
        movie_list = [
            movie for movie in movie_list
            if search.lower() in str(movie["title"]).lower()
            or search.lower() in str(movie["genre"]).lower()
        ]

    return render_template("movies.html", movies=movie_list)


# Movie details page
@app.route("/details/<int:movie_id>")
def details(movie_id):

    movie = movies[movies["id"] == movie_id]

    if movie.empty:
        return "Movie not found", 404

    # Get selected movie information
    movie_info = movie.iloc[0].to_dict()

    # Get similar movie recommendations
    recommendations = recommend_movies(movie_id)

    return render_template(
        "details.html",
        movie=movie_info,
        recommendations=recommendations
    )


# Run the application
if __name__ == "__main__":
    app.run(debug=True)
