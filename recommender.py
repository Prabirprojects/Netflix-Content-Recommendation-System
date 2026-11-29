"""Content-based search for the Auspify Technologies Netflix catalog task."""

import argparse
import difflib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATASET = Path(__file__).resolve().parent / "data" / "netflix_titles.csv"
FIELDS = {
    "listed_in": ("genre", 3),
    "type": ("type", 2),
    "rating": ("rating", 1),
    "country": ("country", 1),
    "director": ("director", 1),
}
REQUIRED = {"show_id", "title", "release_year", *FIELDS}
DISPLAY = ["show_id", "title", "type", "release_year", "rating", "listed_in"]


def load_catalog(path=DATASET):
    catalog = pd.read_csv(path, dtype={"show_id": str})
    missing = REQUIRED.difference(catalog.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
    for field in ("show_id", "title", *FIELDS):
        values = catalog[field].fillna("").astype(str).str.strip()
        catalog[field] = values.mask(values.str.casefold().isin({"not given", "unknown", "n/a"}), "")
    catalog["release_year"] = pd.to_numeric(catalog["release_year"], errors="coerce").astype("Int64")
    catalog = catalog.loc[catalog["title"].ne("") & catalog["show_id"].ne("")]
    catalog = catalog.drop_duplicates(subset=[column for column in catalog.columns if column != "show_id"])
    catalog = catalog.drop_duplicates(subset="show_id").reset_index(drop=True)
    if len(catalog) < 2:
        raise ValueError("The catalog needs at least two valid titles.")
    return catalog


def normalize(text):
    return " ".join(text.casefold().split())


def metadata_values(text):
    return {normalize(value) for value in text.split(",") if value.strip()}


def feature_documents(catalog, include_genre=True):
    for row in catalog.to_dict("records"):
        tokens = []
        for field, (prefix, weight) in FIELDS.items():
            if field == "listed_in" and not include_genre:
                continue
            for value in sorted(metadata_values(row[field])):
                tokens.extend([f"{prefix}:{value.replace(' ', '_')}"] * weight)
        year = row["release_year"]
        if pd.notna(year):
            tokens.append(f"decade:{year // 10 * 10}s")
        yield " ".join(tokens)


class Recommender:
    def __init__(self, catalog, *, include_genre=True):
        self.catalog = catalog.reset_index(drop=True)
        self.title_keys = self.catalog["title"].map(normalize).to_numpy()
        self.id_index = {normalize(value): index for index, value in enumerate(self.catalog["show_id"])}
        self.vectorizer = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
        self.matrix = self.vectorizer.fit_transform(feature_documents(self.catalog, include_genre))

    @classmethod
    def from_csv(cls, path=DATASET):
        return cls(load_catalog(path))

    def find(self, title=None, *, show_id=None):
        if show_id is not None:
            try:
                return self.id_index[normalize(show_id)]
            except KeyError:
                raise ValueError(f"Show ID {show_id!r} was not found.") from None

        key = normalize(title or "")
        if not key:
            raise ValueError("Enter a title or pass --show-id.")
        matches = np.flatnonzero(self.title_keys == key)
        if len(matches) > 1:
            choices = self.catalog.iloc[matches]
            labels = ", ".join(
                f"{row.show_id} ({row.type}, {row.release_year})" for row in choices.itertuples()
            )
            raise ValueError(f"Multiple entries for {title!r}. Choose a show ID: {labels}.")
        if len(matches):
            return int(matches[0])

        partial_matches = [candidate for candidate in dict.fromkeys(self.title_keys) if key in candidate]
        candidates = partial_matches[:5] or difflib.get_close_matches(key, self.title_keys, n=5)
        if candidates:
            suggested = self.catalog.loc[np.isin(self.title_keys, candidates), "title"].unique()[:5]
            raise ValueError(f"Title {title!r} was not found. Try: {', '.join(suggested)}.")
        raise ValueError(f"Title {title!r} was not found.")

    def eligible(self, index, content_type=None):
        mask = self.title_keys != self.title_keys[index]
        if content_type is not None:
            mask &= self.catalog["type"].eq(content_type).to_numpy()
        return np.flatnonzero(mask)

    def rank(self, index, k, content_type=None):
        if k < 1:
            raise ValueError("The recommendation count must be positive.")
        candidates = self.eligible(index, content_type)
        scores = cosine_similarity(self.matrix[index], self.matrix).ravel()[candidates]
        positive = scores > 0
        candidates, scores = candidates[positive], scores[positive]
        ids = self.catalog.iloc[candidates]["show_id"].to_numpy()
        order = np.lexsort((ids, -scores))[:k]
        return candidates[order], scores[order]

    def recommend(self, title=None, k=10, *, show_id=None, content_type=None):
        index = self.find(title, show_id=show_id)
        indices, scores = self.rank(index, k, content_type)
        result = self.catalog.iloc[indices][DISPLAY].copy()
        result.insert(2, "similarity", scores)
        return result.reset_index(drop=True)


def evaluate(catalog, *, k=10, sample_size=500, seed=42):
    """Compare genre overlap with random and hold genres out of a second model."""
    if k < 1 or sample_size < 1:
        raise ValueError("The cutoff and sample size must be positive.")
    full = Recommender(catalog)
    held_out = Recommender(catalog, include_genre=False)
    genres = [metadata_values(text) for text in full.catalog["listed_in"]]
    eligible_queries = [index for index, tags in enumerate(genres) if tags]
    if not eligible_queries:
        raise ValueError("Evaluation needs at least one title with genre metadata.")
    rng = np.random.default_rng(seed)
    queries = rng.choice(eligible_queries, size=min(sample_size, len(eligible_queries)), replace=False)
    rows = []
    for index in queries:
        pool = full.eligible(index)
        for label, candidates in (
            ("Random baseline", rng.choice(pool, size=min(k, len(pool)), replace=False)),
            ("Full metadata", full.rank(index, k)[0]),
            ("Genres held out", held_out.rank(index, k)[0]),
        ):
            rows.append({
                "method": label,
                "genre_precision": sum(bool(genres[index] & genres[candidate]) for candidate in candidates) / k,
                "slots_filled": len(candidates) / k,
            })
    return pd.DataFrame(rows).groupby("method", sort=False).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASET, help="Catalog CSV path")
    commands = parser.add_subparsers(dest="command", required=True)
    recommend = commands.add_parser("recommend", help="Find titles similar to one you select")
    query = recommend.add_mutually_exclusive_group(required=True)
    query.add_argument("--title")
    query.add_argument("--show-id")
    recommend.add_argument("--top", type=int, default=5)
    recommend.add_argument("--type", choices=["Movie", "TV Show"])
    evaluation = commands.add_parser("evaluate", help="Compare models with a seeded random baseline")
    evaluation.add_argument("--top", type=int, default=10)
    evaluation.add_argument("--sample", type=int, default=500)
    args = parser.parse_args()
    try:
        catalog = load_catalog(args.data)
        if args.command == "evaluate":
            result = evaluate(catalog, k=args.top, sample_size=args.sample)
            print(result.to_string(float_format="{:.3f}".format))
        else:
            result = Recommender(catalog).recommend(
                args.title, args.top, show_id=args.show_id, content_type=args.type
            )
            print("No titles share features with that selection." if result.empty else
                  result.to_string(index=False, formatters={"similarity": "{:.3f}".format}))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
