import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import eval_retrieval as evaluation


class EvaluationTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
