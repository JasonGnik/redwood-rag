import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import eval_retrieval as evaluation


class EvaluationTests(unittest.TestCase):
    def test_parent_report_saves_the_exact_query_dependent_passage(self):
        retriever = Mock()
        retriever.manifest = {"backend": "parent-search"}
        result = {"doc_id": "a", "chunk_id": "a:0:parent-match", "title": "Guide",
                  "text": "Guide\n\nRelevant detail.", "char_start": 40, "char_end": 56}
        retriever.search.return_value = [result]
        question = {"question_id": "q", "question": "Find a detail", "expected_doc_ids": ["a"]}
        with contextlib.redirect_stdout(io.StringIO()):
            _, rows = evaluation.evaluate(retriever, [question])
        self.assertEqual([row["retrieved_passages"] for row in rows], [[result]] * 3)

    def test_duplicate_chunks_do_not_inflate_recall(self):
        retriever = Mock()
        retriever.search.return_value = [
            {"doc_id": "other", "chunk_id": "other:0"},
            {"doc_id": "a", "chunk_id": "a:0"},
            {"doc_id": "a", "chunk_id": "a:1"},
        ]
        question = {"question_id": "q", "question": "query only", "expected_doc_ids": ["a", "b"], "gold_answer": "Never input to search"}
        progress = Mock()
        with contextlib.redirect_stdout(io.StringIO()):
            summaries, rows = evaluation.evaluate(retriever, [question], progress=progress)
        for summary in summaries:
            self.assertEqual(summary["hit_rate"], 1)
            self.assertEqual(summary["document_recall"], 0.5)
            self.assertEqual(summary["mrr"], 0.5)
        self.assertEqual(len(rows), 3)
        self.assertEqual(progress.call_args.args[:2], (3, 3))
        for call in retriever.search.call_args_list:
            self.assertEqual(call.args[0], "query only")

    def test_splits_and_saved_run_history(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            questions = [{"question_id": str(i), "question": f"query {i}", "expected_doc_ids": ["a"]} for i in range(5)]
            (data / "eval_questions.jsonl").write_text("\n".join(json.dumps(question) for question in questions))
            original = b'{"original": "baseline"}\n'
            latest = data / "retrieval_eval_dev.json"
            latest.write_bytes(original)
            retriever = Mock()
            retriever.manifest = {"full_corpus": True}
            retriever.search.return_value = [{"doc_id": "a", "chunk_id": "a:0"}]
            with patch.object(evaluation, "DATA_DIR", data), contextlib.redirect_stdout(io.StringIO()):
                dev = {question["question_id"] for question in evaluation.load_questions("dev")}
                held = {question["question_id"] for question in evaluation.load_questions("test")}
                self.assertFalse(dev & held)
                self.assertEqual(len(dev), 4)
                report = evaluation.run_evaluation(retriever)
                self.assertEqual({row["question_id"] for row in report["questions"]}, dev)
                self.assertTrue(any(path.read_bytes() == original for path in (data / "evaluations").glob("previous_*.json")))
                self.assertEqual(json.loads(latest.read_text())["run_id"], report["run_id"])
                retriever.manifest = {"full_corpus": False}
                with self.assertRaisesRegex(ValueError, "full-corpus"):
                    evaluation.run_evaluation(retriever)

    def test_saved_hosted_settings_match_each_search_mode(self):
        retriever = Mock()
        retriever.manifest = {"full_corpus": True, "backend": "supabase"}
        for weight, top_k, expected in [
            (0.25, 5, (300, 50, "normalized_parent_bm25_plus_chunk_cosine", None)),
            (0.25, 350, (350, 350, "normalized_parent_bm25_plus_chunk_cosine", None)),
            (0, 5, (50, 0, "weighted_rrf", 60)),
            (1, 5, (0, 50, "weighted_rrf", 60)),
        ]:
            with self.subTest(weight=weight, top_k=top_k), tempfile.TemporaryDirectory() as folder:
                data = Path(folder)
                (data / "eval_questions.jsonl").write_text("")
                with patch.object(evaluation, "DATA_DIR", data), patch.object(
                    evaluation, "evaluate", return_value=([], [])
                ):
                    evaluation.run_evaluation(retriever, vector_weight=weight, top_k=top_k)
                report = json.loads((data / "retrieval_eval_dev.json").read_text())
                self.assertNotIn("candidates_per_search", report)
                self.assertNotIn("rrf_constant", report)
                settings = report["search_settings"]
                hybrid = settings["hybrid"]
                self.assertEqual(
                    (hybrid["keyword_candidates"], hybrid["vector_candidates"],
                     hybrid["ranking_method"], hybrid.get("rrf_constant")),
                    expected,
                )
                if expected[-1] is None:
                    self.assertNotIn("rrf_constant", hybrid)
                self.assertEqual(settings["bm25"], {
                    "keyword_candidates": max(50, top_k), "vector_candidates": 0,
                    "vector_weight": 0, "ranking_method": "weighted_rrf", "rrf_constant": 60,
                })
                self.assertEqual(settings["vector"], {
                    "keyword_candidates": 0, "vector_candidates": max(50, top_k),
                    "vector_weight": 1, "ranking_method": "weighted_rrf", "rrf_constant": 60,
                })


if __name__ == "__main__":
    unittest.main()
