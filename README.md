# Movie Recommendation System

## Problem statement

This application recommends movies with descriptions similar to a selected title. It is a content-based system using the TMDB 5000 Movie Dataset: it does not use ratings from other users or collaborative filtering.

## Dataset

- Dataset: **TMDB 5000 Movie Dataset**
- Source: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
- Required local file: `tmdb_5000_movies.csv`
- Recommendation identifiers: `title`
- Text features: `overview`, genre names parsed from `genres`, and keyword names parsed from `keywords`

The CSV is not committed to this repository. Licensing and redistribution terms should be checked before committing it. Run `python download_dataset.py` to retrieve the authorized Kaggle dataset for local use. The Streamlit app also attempts this download if the CSV is absent.

## Project structure

```text
app.py                  Streamlit interface
recommender.py          Dataset loading, preprocessing, TF-IDF and recommendation logic
download_dataset.py     Reproducible TMDB 5000 CSV acquisition
requirements.txt        Python dependencies
render.yaml             Render web-service configuration
.gitignore              Excludes credentials, virtual environments and generated files
tmdb_5000_movies.csv    Local real dataset (not committed)
```

## Text preprocessing

The application:

1. Combines `overview`, parsed JSON genre names and parsed JSON keyword names.
2. Converts text to lowercase.
3. Removes punctuation and special characters.
4. Removes English stopwords.
5. Replaces missing values with empty strings.
6. Removes duplicate titles while keeping the first deterministic record.
7. Stores the result in `movies["clean_text"]`.

## TF-IDF and cosine similarity

`TfidfVectorizer` converts cleaned text to numerical vectors using at most 5,000 unigram/bigram features. Cosine similarity compares the direction of document vectors, making it appropriate for text of varying length. The complete all-movie float32 matrix is retained in memory so `recommend()` can rank every item. The float32 matrix for 4,803 movies is approximately 92 MB.

## Recommendation logic

`recommend(item_name, top_n=5)` performs a case-insensitive title lookup, ranks cosine scores, excludes the selected movie, and returns up to `top_n` unique positive-similarity movies. Invalid names and invalid `top_n` values return an empty list.

## Local installation

Python 3.12 is recommended.

```sh
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python download_dataset.py
python recommender.py
```

## Run the Streamlit app

```sh
python -m streamlit run app.py
```

Then open the local URL printed by Streamlit, normally `http://localhost:8501`.

## GitHub

GitHub repository URL: https://github.com/Anurish/movie-recommendation

## Render deployment

Render deployment URL: https://movie-recommendation-y0fk.onrender.com

Recommended Render configuration:

- Build: `pip install -r requirements.txt`
- Start: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`
- Branch: `main`
- Instance: `Free`

The app downloads the real CSV during startup when it is absent. To avoid startup download dependence, an authorized copy of `tmdb_5000_movies.csv` may be made available in the deployment working directory.

## Validation status

| Task | Status |
|---|---|
| 1. Load and inspect dataset | PASS - real Kaggle dataset obtained locally |
| 2. Text preprocessing | PASS - overview, genres and keywords cleaned |
| 3. TF-IDF vectorization | PASS - 5,000-feature unigram/bigram vectorizer |
| 4. Cosine similarity | PASS - complete float32 similarity matrix |
| 5. Recommendation function | PASS - tested with three movies and invalid inputs |
| 6. Streamlit application | PASS - tested locally in a browser at `http://127.0.0.1:8501` |
| 7. GitHub setup | PASS - repository created and source pushed |
| 8. Render deployment | PASS - free web service is live on Render |
| 9. Final validation | PASS - deployed app loaded and three movies were tested in browser |

## Actual local test results

| Selected movie | Actual recommendations |
|---|---|
| Avatar | Aliens (0.3640), Alien (0.3636), Moonraker (0.3554), Silent Running (0.3403), Mission to Mars (0.3270) |
| The Dark Knight | The Dark Knight Rises (0.5102), Batman Forever (0.4528), Batman Begins (0.4348), Batman Returns (0.3962), Batman v Superman: Dawn of Justice (0.3636) |
| Titanic | Captain Phillips (0.2255), Ghost Ship (0.2137), Poseidon (0.2101), Triangle (0.2073), Romance & Cigarettes (0.1870) |

The selected movie was absent from each result list. Invalid names and invalid `top_n` values returned an empty list. The same three movies were tested through the local Streamlit browser interface.
The deployed app was tested through the public Render URL for Avatar, The Dark Knight, and Titanic. The same recommendation lists and similarity values were returned, with no selected movie appearing in its own recommendations.

## Known limitations

- The real CSV is excluded from Git to avoid unverified redistribution.
- Streamlit startup can download the dataset when it is not present.
- The complete float32 similarity matrix is about 92 MB and may require adequate Render memory.
- GitHub and Render operations require account authentication and explicit user approval.
