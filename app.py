from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load dataset
movies = pd.read_csv("movies.csv")

# Vectorization
cv = CountVectorizer()
genre_matrix = cv.fit_transform(movies['genre'])

# Similarity calculation
similarity = cosine_similarity(genre_matrix)

@app.route('/', methods=['GET', 'POST'])
def index():
    recommendations = []
    selected_movie = None

    if request.method == 'POST':
        selected_movie = request.form['movie']
        movie_index = movies[movies['title'] == selected_movie].index[0]
        similarity_scores = list(enumerate(similarity[movie_index]))
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

        for i in similarity_scores[1:6]:
            recommendations.append(movies.iloc[i[0]]['title'])

    return render_template(
        'index.html',
        movie_list=movies['title'].tolist(),
        recommendations=recommendations,
        selected_movie=selected_movie
    )

if __name__ == "__main__":
    app.run(debug=True)
