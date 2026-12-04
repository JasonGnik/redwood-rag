import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch

from semantic_reranking import apply_ranking, rerank_pool
from supabase_store import SupabaseRetriever, hosted_search_settings, keyword_plan, rank_hybrid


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

    def test_reranker_settings_apply_only_to_mixed_hosted_search(self):
        with patch.dict("os.environ", {"FIRSTAGENT_SEMANTIC_RERANK": "1"}):
            settings = hosted_search_settings("hybrid", 5, 0.25)
            self.assertEqual((settings["keyword_candidates"], settings["vector_candidates"]), (1800, 500))
            self.assertEqual(settings["rerank_candidates"], 160)
            for mode, weight in [("bm25", 0.25), ("vector", 0.25), ("hybrid", 0), ("hybrid", 1)]:
                self.assertNotIn("rerank_candidates", hosted_search_settings(mode, 5, weight))

    def test_reranking_keeps_candidate_identity_and_fills_from_hybrid_order(self):
        ranked = [(f"chunk-{index}", 1 / (index + 1)) for index in range(161)]
        parents = [
            {"source_row": index, "title": f"Source {index}", "content": "One\\nTwo" * 100}
            for index in reversed(range(161))
        ]
        choices = rerank_pool(ranked, parents, {key: index for index, (key, _) in enumerate(ranked)})
        self.assertEqual(len(choices), 160)
        self.assertEqual(choices[2], (3, "Source 2", ("One\nTwo" * 100)[:470]))
        self.assertEqual(apply_ranking(ranked, [161, 3, 3, 0, 2], 4), [ranked[i] for i in (2, 1, 0, 3)])
        self.assertEqual(apply_ranking(ranked, [], 2), ranked[:2])

    def test_reranking_keeps_a_strong_hybrid_leader_in_the_fifth_slot(self):
        ranked = [(str(index), score) for index, score in enumerate([0.98, 0.91, 0.88, 0.8, 0.7, 0.6])]
        selected = [3, 4, 5, 6, 2]
        six_results = [ranked[i] for i in [2, 3, 4, 5, 0, 1]]
        for count in [1, 2, 5, 6]:
            self.assertEqual(apply_ranking(ranked, selected, count), six_results[:count])
        self.assertEqual(apply_ranking(ranked, [3, 4, 1, 5, 2], 2), [ranked[2], ranked[3]])

    def test_hosted_search_reranks_after_releasing_the_database_connection(self):
        retriever = SupabaseRetriever.__new__(SupabaseRetriever)
        retriever.manifest = {
            "project_ref": "test", "document_count": 2, "imported_chunks": 2,
            "average_chunk_tokens": 10, "common_term_idf": 1,
        }
        retriever.tokenizer = Mock()
        retriever.tokenizer.encode.return_value.ids = [1, 2]
        retriever.embedding = Mock(return_value=[[1.0, 0.0]])
        retriever.tracer = Mock()

        @contextmanager
        def span(*args):
            yield {}

        retriever.tracer.span.side_effect = span
        db = Mock()
        db.execute.return_value.fetchall.return_value = [("query", 1)]
        connection_released = False

        @contextmanager
        def connect():
            nonlocal connection_released
            connection_released = False
            try:
                yield db
            finally:
                connection_released = True

        def select(question, choices):
            self.assertTrue(connection_released)
            self.assertEqual(choices, [(1, "First", "Same"), (2, "Second", "Same")])
            return [2]

        parents = [
            {"source_row": row, "title": title, "content": "Same"}
            for row, title in enumerate(["First", "Second"])
        ]
        chunks = {key: {"chunk_id": key} for key in ["a", "b"]}
        with (
            patch.dict("os.environ", {"FIRSTAGENT_SEMANTIC_RERANK": "1"}),
            patch("supabase_store.connect", connect),
            patch("supabase_store.search_keywords", return_value={}),
            patch("supabase_store.search_cosine", return_value=[("a", 0, 0.1), ("b", 1, 0.2)]),
            patch("supabase_store._read_parents", return_value=parents),
            patch("supabase_store.fetch_chunks", return_value=chunks),
            patch("semantic_reranking.select_candidates", side_effect=select) as model,
        ):
            matches = retriever.search("query", top_k=2)
            self.assertEqual([match["chunk_id"] for match in matches], ["b", "a"])
            model.side_effect = ValueError("unavailable")
            fallback = retriever.search("query", top_k=2)
            self.assertEqual([match["chunk_id"] for match in fallback], ["a", "b"])
