import streamlit as st
import pandas as pd
import pickle
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CineSuggest",
    page_icon="🎬",
    layout="wide"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: #aaaaaa;
}

.movie-card {
    padding: 20px;
    border-radius: 15px;
    background-color: #1c1f26;
    margin-bottom: 20px;
}

.movie-title {
    font-size: 25px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MOVIE MODEL
# =====================================================

@st.cache_data
def load_movies():

    with open("models/movies.pkl", "rb") as file:
        movies = pickle.load(file)

    return movies


movies = load_movies()


# =====================================================
# LOAD ORIGINAL DATASET
# =====================================================

@st.cache_data
def load_movie_details():

    return pd.read_csv(
        "data/tmdb_5000_movies.csv"
    )


movie_details = load_movie_details()


# =====================================================
# CREATE VECTORS
# =====================================================

@st.cache_resource
def create_vectors():

    cv = CountVectorizer(
        max_features=5000,
        stop_words="english"
    )

    vectors = cv.fit_transform(
        movies["tags"]
    )

    return vectors


vectors = create_vectors()


# =====================================================
# RECOMMENDATION FUNCTION
# =====================================================

def recommend(movie):

    # Find selected movie
    movie_index = movies[
        movies["title"] == movie
    ].index[0]

    # Calculate similarity
    distances = cosine_similarity(
        vectors[movie_index],
        vectors
    )[0]

    # Get top 5 similar movies
    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommendations = []

    for i in movie_list:

        movie_id = movies.iloc[
            i[0]
        ]["movie_id"]

        movie_name = movies.iloc[
            i[0]
        ]["title"]

        details = movie_details[
            movie_details["id"] == movie_id
        ]

        if len(details) > 0:

            details = details.iloc[0]

            overview = details["overview"]

            rating = details["vote_average"]

            release_date = details["release_date"]

            try:

                genres_list = ast.literal_eval(
                    details["genres"]
                )

                genres = ", ".join(
                    genre["name"]
                    for genre in genres_list
                )

            except:

                genres = "Unknown"

        else:

            overview = "No description available."

            rating = "N/A"

            release_date = "N/A"

            genres = "Unknown"

        recommendations.append({
            "title": movie_name,
            "rating": rating,
            "release_date": release_date,
            "genres": genres,
            "overview": overview
        })

    return recommendations


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="title">🎬 CineSuggest</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Discover your next favorite movie</div>',
    unsafe_allow_html=True
)

st.write("")

st.divider()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.header("🎬 CineSuggest")

    st.write(
        "A Machine Learning based movie recommendation system."
    )

    st.divider()

    st.write("### 📊 Dataset")

    st.write(
        f"Movies available: **{len(movies):,}**"
    )

    st.write("### 🤖 Algorithm")

    st.write("Content-Based Filtering")

    st.write("### 🧠 Techniques")

    st.write("CountVectorizer")

    st.write("Cosine Similarity")


# =====================================================
# MOVIE SELECTOR
# =====================================================

st.subheader("🔎 Find Movies You May Like")

selected_movie = st.selectbox(
    "Select a movie",
    sorted(movies["title"].values)
)


# =====================================================
# RECOMMEND BUTTON
# =====================================================

if st.button(
    "🍿 Recommend Movies",
    use_container_width=True
):

    recommendations = recommend(
        selected_movie
    )

    st.success(
        f"Recommendations based on **{selected_movie}**"
    )

    st.divider()

    for index, movie in enumerate(
        recommendations,
        start=1
    ):

        st.markdown(
            f"""
            <div class="movie-card">

            <div class="movie-title">
            {index}. {movie['title']}
            </div>

            <br>

            ⭐ Rating: {movie['rating']}

            <br><br>

            🎭 Genres: {movie['genres']}

            <br>

            📅 Release Date: {movie['release_date']}

            <br><br>

            📝 {movie['overview']}

            </div>
            """,
            unsafe_allow_html=True
        )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Built with Python • Pandas • Scikit-learn • Streamlit"
)