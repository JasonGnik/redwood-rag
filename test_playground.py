"""Exercise the browser interface without sending test runs to Langfuse."""

import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parent


@unittest.skipUnless((ROOT / "data/smoke_index/manifest.json").exists(), "Requires the small test index")
class PlaygroundTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"FIRSTAGENT_BACKEND": "local", "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        self.app.selectbox(key="index_path").select(str(ROOT / "data/smoke_index")).run()

    def submit(self):
        next(button for button in self.app.button if button.label == "Search documents").click().run()
        self.assertFalse(self.app.exception)

    def test_search_modes_and_saved_settings(self):
        self.app.text_area(key="question").input("How do I roll back perf-canary?")
        for mode in ["Hybrid", "BM25 keyword", "Vector semantic"]:
            next(box for box in self.app.selectbox if box.label == "Search method").select(mode)
            self.submit()
            run = self.app.session_state["last_run"]
            self.assertEqual(run["mode"], mode)
            self.assertEqual(len(run["results"]), 5)
            self.assertEqual(len(run["trace"]["stages"]), 3)
            self.assertTrue(run["trace"]["trace_id"])
            self.assertFalse(run["langfuse_configured"])

    def test_benchmark_question_and_inline_citations(self):
        question = self.app.selectbox(key="benchmark_question").options[0]
        self.app.selectbox(key="benchmark_question").select(question).run()
        self.assertEqual(self.app.text_area(key="question").value, question)
        def sample_answer(question, results, tracer):
            text = results[0]["text"].split()
            return {"status": "answered", "missing": "", "claims": [
                {"statement": "Use the `runbook`.", "quote": " ".join(text[:4]), "passage": 1},
                {"statement": "Check the result.", "quote": " ".join(text[4:8]), "passage": 1},
            ]}

        with patch("answering.answer_question", side_effect=sample_answer), patch(
            "answering.review_answer", side_effect=lambda q, a, r, *_: (a, r, {"action": "accept", "reason": "Complete."})
        ):
            next(b for b in self.app.button if b.label == "Answer with citations").click().run()
        self.assertFalse(self.app.exception)
        markup = "".join(node.proto.body for node in self.app.get("html"))
        self.assertEqual(markup.count("<mark>"), 2)
        self.assertEqual(markup.count("<p class=\"cited-answer\">"), 1)
        self.assertEqual(markup.count("<summary>[1]"), 1)
        for target in ("passage-1-quote-1", "passage-1-quote-2"):
            self.assertIn(f'href="#{target}"', markup)
            self.assertIn(f'id="{target}"', markup)
        self.assertIn("Check against the reference answer", [e.label for e in self.app.expander])
        with patch("answering.answer_question") as generate_again:
            next(b for b in self.app.button if b.label == "Answer with citations").click().run()
            generate_again.assert_not_called()
        self.assertTrue(self.app.session_state["last_run"]["reused_answer"])


    def test_empty_question_has_a_friendly_message(self):
        self.app.text_area(key="question").input("   ")
        self.submit()
        self.assertTrue(any("Enter a question" in message.value for message in self.app.info))

    def test_evaluation_rejects_the_small_index(self):
        self.app.radio(key="workspace_view").set_value("Evaluation").run()
        self.app.radio(key="eval_category").set_value("Retrieval").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any("Select the full-corpus index" in message.value for message in self.app.info))
        self.assertFalse(any(button.label == "Run development evaluation" for button in self.app.button))

    @unittest.skipUnless((ROOT / "data/retrieval_eval_dev.json").exists(), "Requires a saved evaluation")
    def test_saved_evaluation_is_visible_without_running_again(self):
        self.app.selectbox(key="index_path").select(str(ROOT / "data/index")).run()
        self.app.radio(key="workspace_view").set_value("Evaluation").run()
        self.app.radio(key="eval_category").set_value("Retrieval").run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.table), 1)
        self.assertIn("Hit rate", self.app.table[0].value.columns)
        self.assertTrue(any(button.label == "Run development evaluation" for button in self.app.button))

    def test_completed_build_is_selected_after_rerun(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            target = data / "index"

            def fake_build(path, progress=None):
                path.mkdir()
                progress(1, 1, "Finished")
                (path / "manifest.json").write_text(json.dumps({
                    "full_corpus": True, "document_count": 1, "chunk_count": 2,
                }))

            with patch("retrieval.DATA_DIR", data), patch("retrieval.INDEX_DIR", target), patch("build_index.build", fake_build):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
                next(button for button in app.button if button.label == "Build full index").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.selectbox(key="index_path").value, str(target))


if __name__ == "__main__":
    unittest.main()
