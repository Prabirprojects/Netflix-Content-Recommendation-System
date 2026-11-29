import tempfile
import unittest
from pathlib import Path

import pandas as pd

from recommender import Recommender, evaluate, load_catalog


class RecommenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.model = Recommender(cls.catalog)

    def test_recommendations_are_positive_ranked_and_match_type_filter(self):
        results = self.model.recommend("  gAnGLanDs  ", 5, content_type="TV Show")
        self.assertEqual(len(results), 5)
        self.assertTrue(results["similarity"].is_monotonic_decreasing)
        self.assertTrue(results["similarity"].between(0, 1, inclusive="right").all())
        self.assertTrue(results["type"].eq("TV Show").all())
        self.assertNotIn("Ganglands", results["title"].tolist())
        pd.testing.assert_frame_equal(results, self.model.recommend(show_id="s3", k=5, content_type="TV Show"))

    def test_unknown_title_suggests_closest_match(self):
        with self.assertRaisesRegex(ValueError, "Ganglands"):
            self.model.recommend("Gangland")

    def test_invalid_recommendation_count(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            self.model.recommend("Ganglands", k=0)

    def test_duplicate_title_can_be_selected_by_show_id(self):
        titles = pd.DataFrame([
            ["s1", "Same Name", "Movie", 2001, "Drama", "PG", "Not Given", ""],
            ["s2", "Same Name", "TV Show", 2002, "Drama", "PG", "", ""],
            ["s3", "Another Film", "Movie", 2003, "Drama", "PG", "", ""],
            ["s4", "Unrelated", "TV Show", 2012, "Action", "TV-MA", "", ""],
        ], columns=["show_id", "title", "type", "release_year", "listed_in", "rating", "director", "country"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "catalog.csv"
            titles.to_csv(path, index=False)
            catalog = load_catalog(path)
        self.assertEqual(catalog.iloc[0]["director"], "")
        model = Recommender(catalog)
        with self.assertRaisesRegex(ValueError, "s1.*s2"):
            model.recommend("Same Name")
        self.assertEqual(model.recommend(show_id="s1")["show_id"].tolist(), ["s3"])

    def test_seeded_evaluation_reports_all_methods(self):
        first = evaluate(self.catalog, k=5, sample_size=20)
        second = evaluate(self.catalog, k=5, sample_size=20)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first.index.tolist(), ["Random baseline", "Full metadata", "Genres held out"])
        self.assertTrue(first["genre_precision"].between(0, 1).all())
        self.assertTrue(first["slots_filled"].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
