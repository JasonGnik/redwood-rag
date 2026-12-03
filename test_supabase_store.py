import unittest

from supabase_store import keyword_plan, rank_hybrid


class HostedRankingTests(unittest.TestCase):
    def test_keyword_gate_includes_selective_terms_beyond_the_first_four(self):
        words = ["rare", "second", "third", "fourth", "fifth", "fifth", "a"]
        frequencies = {"rare": 1, "second": 10, "third": 20, "fourth": 30, "fifth": 100, "a": 800}
        terms, weights = keyword_plan(words, frequencies, 1000, 2)
        self.assertEqual(terms, words[:5])
        self.assertAlmostEqual(weights["fifth"], 2 * keyword_plan(["fifth"], {"fifth": 100}, 1000, 2)[1]["fifth"])
        self.assertEqual(weights["a"], 2)

    def test_common_only_query_falls_back_to_the_least_frequent_term(self):
        terms, _ = keyword_plan(["common", "very"], {"common": 400, "very": 151}, 1000, 2)
        self.assertEqual(terms, ["very"])

    def test_strongest_chunk_per_parent_keeps_other_relevant_documents(self):
        candidates = [("a:2", 9, 0.25), ("a:0", 9, 0.15), ("b:0", 3, 0.30), ("c:0", 4, 0.20)]
        parents = [
            {"source_row": 9, "title": "primary evidence", "content": "timeout timeout"},
            {"source_row": 3, "title": "other evidence", "content": "timeout"},
            {"source_row": 4, "title": "unrelated evidence", "content": "retry"},
        ]
        ranked = rank_hybrid(candidates, parents, {"timeout": 3}, 4, 0.25, 2)
        self.assertEqual([chunk_id for chunk_id, _ in ranked], ["a:0", "b:0"])
