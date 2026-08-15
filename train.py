import pandas as pd
import ast
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------------
# 1. Load datasets
# -----------------------------------

movies = pd.read_csv("data/tmdb_5000_movies.csv")
credits = pd.read_csv("data/tmdb_5000_credits.csv")


# -----------------------------------
# 2. Merge datasets
# -----------------------------------

movies = movies.merge(
    credits,
    left_on="id",
    right_on="movie_id"
)


# -----------------------------------
# 3. Select important columns
# -----------------------------------

movies = movies[
    [
        "movie_id",
        "title_x",
        "overview",
        "genres",
        "keywords",
        "cast",
        "crew"
    ]
]

movies.rename(
    columns={"title_x": "title"},
    inplace=True
)


# -----------------------------------
# 4. Remove missing values
# -----------------------------------

movies.dropna(inplace=True)


# -----------------------------------
# 5. Convert JSON-like columns
# -----------------------------------

def convert(text):
    result = []

    for item in ast.literal_eval(text):
        result.append(item["name"])

    return result


movies["genres"] = movies["genres"].apply(convert)
movies["keywords"] = movies["keywords"].apply(convert)


# -----------------------------------
# 6. Extract top 3 cast members
# -----------------------------------

def convert_cast(text):
    result = []

    for item in ast.literal_eval(text)[:3]:
        result.append(item["name"])

    return result


movies["cast"] = movies["cast"].apply(convert_cast)


# -----------------------------------
# 7. Extract director
# -----------------------------------

def fetch_director(text):

    result = []

    for item in ast.literal_eval(text):

        if item["job"] == "Director":
            result.append(item["name"])
            break

    return result


movies["crew"] = movies["crew"].apply(fetch_director)


# -----------------------------------
# 8. Convert overview into words
# -----------------------------------

movies["overview"] = movies["overview"].apply(
    lambda x: x.split()
)


# -----------------------------------
# 9. Remove spaces from tags
# -----------------------------------

movies["genres"] = movies["genres"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["keywords"] = movies["keywords"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["cast"] = movies["cast"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["crew"] = movies["crew"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)


# -----------------------------------
# 10. Create tags
# -----------------------------------

movies["tags"] = (
    movies["overview"]
    + movies["genres"]
    + movies["keywords"]
    + movies["cast"]
    + movies["crew"]
)


# -----------------------------------
# 11. Create final dataframe
# -----------------------------------

new_movies = movies[
    ["movie_id", "title", "tags"]
].copy()


# -----------------------------------
# 12. Convert tags to string
# -----------------------------------

new_movies["tags"] = new_movies["tags"].apply(
    lambda x: " ".join(x)
)


# -----------------------------------
# 13. Convert text to vectors
# -----------------------------------

cv = CountVectorizer(
    max_features=5000,
    stop_words="english"
)

vectors = cv.fit_transform(
    new_movies["tags"]
)


# -----------------------------------
# 14. Calculate similarity
# -----------------------------------

similarity = cosine_similarity(vectors).astype("float32")


# -----------------------------------
# 15. Save model
# -----------------------------------

with open("models/movies.pkl", "wb") as file:
    pickle.dump(new_movies, file)


with open("models/similarity.pkl", "wb") as file:
    pickle.dump(similarity, file)


print("=================================")
print("Movie Recommendation Model Ready!")
print("=================================")

print("Movies:", len(new_movies))
print("Similarity matrix:", similarity.shape)

print("\nModel saved successfully.")