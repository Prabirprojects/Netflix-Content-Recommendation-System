# Netflix Content Recommendation System

**Task 1 · Auspify Technologies Machine Learning Internship**

Pick a Netflix title to find similar movies and TV shows in the supplied 8,790-row catalog. Each recommendation includes a cosine similarity score and the metadata you can use to compare it with your selection.

## Run it

Use Python 3.10 or later from the repository root.

```bash
python -m pip install -r requirements.txt
python recommender.py recommend --title "Ganglands" --top 5
python recommender.py recommend --show-id s3 --type "TV Show" --top 5
python recommender.py evaluate
python -m unittest discover -s tests -v
```

Open [the executed notebook](netflix_recommender.ipynb) on GitHub, or start it locally with `jupyter notebook netflix_recommender.ipynb`. A partial or misspelled title returns suggestions where possible. When a title has multiple catalog entries, use the show ID to select the intended entry.

## Assignment workflow

| Step | Implementation |
| --- | --- |
| Prepare content features | Clean missing metadata and duplicates. Extract genres, content type, rating, release decade, countries, and directors. |
| Encode the features | Build a sparse TF-IDF matrix from field-prefixed metadata tokens. Weight genres and content type by repeating their tokens. |
| Calculate similarity | Compute cosine similarity on demand for the selected title. |
| Recommend titles | Rank positive matches, exclude the selected title and same-name entries, and optionally filter to movies or TV shows. |
| Evaluate the ranking | Compare genre overlap with a seeded random baseline. Repeat with genre features removed to measure overlap on unseen metadata. |

For **Ganglands**, the top five matches include **Lupin**, **Crime Time**, and **Fatal Destiny**.

## Evaluation

500 randomly sampled queries with genre metadata, seed 42, top 10. Genre precision@10 is the fraction of the ten slots filled by titles sharing at least one genre with the query. The two models and the random baseline use the same eligible catalog for each query.

| Method | Genre precision@10 | Slots filled |
| --- | ---: | ---: |
| Random baseline | 0.241 | 100% |
| Full metadata | 1.000 | 100% |
| Genres held out | 0.514 | 100% |

![Bar chart comparing random, full metadata, and genres-held-out precision at 10](images/precision_vs_random.png)

The full model uses genres directly, so its score checks that ranking behaves as intended. The held-out result measures whether the other metadata predicts genre overlap better than chance. Both are catalog-based measures. The dataset contains no viewer history or relevance labels, so recommendations are driven by the title the viewer selects.

## Repository contents

- [Recommender and CLI](recommender.py)
- [Executed notebook and sample results](netflix_recommender.ipynb)
- [Catalog](data/netflix_titles.csv)
- [Regression tests](tests/test_recommender.py)
