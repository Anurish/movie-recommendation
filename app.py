import streamlit as st
import recommender
from pathlib import Path
from download_dataset import download_dataset

st.title('Movie Recommendation System')
st.write('Find movies with similar descriptions using TF-IDF and cosine similarity.')

@st.cache_resource
def initialize():
    dataset = Path(__file__).resolve().parent / 'tmdb_5000_movies.csv'
    if not dataset.is_file():
        download_dataset(dataset.parent)
    return recommender.build_recommender(recommender.load_data(str(dataset)))

try:
    titles = initialize()
except FileNotFoundError:
    st.error(
        'Dataset missing. Add tmdb_5000_movies.csv to the project folder or '
        'run `python download_dataset.py` to retrieve it.'
    )
    st.stop()

selected = st.selectbox('Select a movie', titles, index=0)

if st.button('Generate Recommendations', type='primary'):
    results = recommender.recommend_with_scores(selected, 5)
    if results:
        st.subheader('Recommended movies')
        for number, (title, score) in enumerate(results, 1):
            st.write(f'{number}. **{title}** — similarity: `{score:.4f}`')
    else:
        st.warning('No matching recommendations were found.')
