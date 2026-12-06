import json
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity


movies = None
similarity_matrix = None
vectorizer = None


def load_data(filename='tmdb_5000_movies.csv'):
    data = pd.read_csv(filename)
    print('Shape:', data.shape)
    print('Columns:', data.columns.tolist())
    print('First five rows:')
    print(data.head())
    print('Data types:')
    print(data.dtypes)
    print('Missing values:')
    print(data.isna().sum())
    print('Movie identifier: title')
    print('Text features: overview, genres, keywords')
    print('Duplicate titles:', int(data['title'].duplicated().sum()))
    print('Empty descriptions:', int(data['overview'].fillna('').str.strip().eq('').sum()))
    return data


def parse_json_names(value):
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        items = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(items, list):
        return []
    return [str(item['name']).strip() for item in items
            if isinstance(item, dict) and item.get('name')]


def clean_text(text):
    words = re.sub(r'[^a-z0-9\s]', ' ', str(text).lower()).split()
    return ' '.join(word for word in words if word not in ENGLISH_STOP_WORDS)


def build_recommender(data):
    global movies, similarity_matrix, vectorizer
    movies = data[['title', 'overview', 'genres', 'keywords']].dropna(subset=['title']).copy()
    movies = movies.drop_duplicates(subset=['title'], keep='first').reset_index(drop=True)

    genres = movies['genres'].map(parse_json_names).map(lambda names: ' '.join(names))
    keywords = movies['keywords'].map(parse_json_names).map(lambda names: ' '.join(names))
    combined = (
        movies['overview'].fillna('').astype(str) + ' ' +
        genres + ' ' +
        keywords
    )
    movies['clean_text'] = combined.map(clean_text)

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    vectors = vectorizer.fit_transform(movies['clean_text']).astype('float32')
    print('Number of movies:', len(movies))
    print('Vocabulary size:', len(vectorizer.vocabulary_))
    print('TF-IDF matrix shape:', vectors.shape)

    similarity_matrix = cosine_similarity(vectors, dense_output=True).astype('float32')
    print('Cosine similarity matrix shape:', similarity_matrix.shape)
    print('Cosine similarity matrix dtype:', similarity_matrix.dtype)
    print('Cosine similarity matrix estimated MB:', similarity_matrix.nbytes / (1024 * 1024))
    return movies['title'].tolist()


def recommend_with_scores(item_name, top_n=5):
    if not isinstance(item_name, str) or not item_name.strip():
        return []
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
        return []

    matches = movies.index[movies['title'].str.casefold() == item_name.strip().casefold()]
    if len(matches) == 0:
        return []

    idx = int(matches[0])
    scores = similarity_matrix[idx]
    ranked = sorted(
        ((i, float(score)) for i, score in enumerate(scores) if i != idx),
        key=lambda pair: (-pair[1], movies.iloc[pair[0]]['title'].casefold(), pair[0]),
    )

    results = []
    seen = set()
    for i, score in ranked:
        title = movies.iloc[i]['title']
        title_key = title.casefold()
        if score <= 0 or title_key in seen:
            continue
        seen.add(title_key)
        results.append((title, score))
        if len(results) == top_n:
            break
    return results


def recommend(item_name, top_n=5):
    return [title for title, _ in recommend_with_scores(item_name, top_n)]


if __name__ == '__main__':
    titles = build_recommender(load_data())
    for title in ['Avatar', 'The Dark Knight', 'Titanic']:
        print(title, '->', recommend_with_scores(title, 5))
