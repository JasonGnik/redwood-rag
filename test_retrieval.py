"""Regression checks: run with python -m unittest -v."""

import unittest

import pandas as pd

from retrieval import chunk_documents, fuse, load_tokenizer


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer()

    def test_long_document_is_not_silently_truncated(self):
        text = ("Deployment rollback café 中文: restore previous version. " * 100).strip()
        docs = pd.DataFrame([{
            "doc_id": "test", "title": "Rollback runbook",
            "source_type": "confluence", "content": text,
        }])
        chunks = list(chunk_documents(docs, self.tokenizer))
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0]["char_start"], 0)
        self.assertEqual(chunks[-1]["char_end"], len(text))
        for previous, current in zip(chunks, chunks[1:]):
            self.assertLess(current["char_start"], previous["char_end"])
            self.assertGreater(current["char_end"], previous["char_end"])
        for chunk in chunks:
            self.assertIn(text[chunk["char_start"]:chunk["char_end"]], chunk["text"])
            self.assertLessEqual(len(self.tokenizer.encode(chunk["text"]).ids), 256)

    def test_long_title_leaves_room_for_content(self):
        docs = pd.DataFrame([{
            "doc_id": "test", "title": "deployment " * 100,
            "source_type": "jira", "content": "rollback " * 400,
        }])
        chunks = list(chunk_documents(docs, self.tokenizer))
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(self.tokenizer.encode(chunk["text"]).ids), 256)
            self.assertIn("rollback", chunk["text"])

    def test_weight_endpoints_match_individual_searches(self):
        self.assertEqual(
            [key for key, _ in fuse(["a", "b"], ["b", "a"], 0)], ["a", "b"]
        )
        self.assertEqual(
            [key for key, _ in fuse(["a", "b"], ["b", "a"], 1)], ["b", "a"]
        )
        self.assertEqual(fuse(["keyword"], ["semantic"], 0.25)[0][0], "keyword")

    def test_reused_document_ids_keep_all_source_records(self):
        docs = pd.DataFrame([
            {"doc_id": "same-id", "title": "Runbook", "source_type": "confluence", "content": "Restore the previous release."},
            {"doc_id": "same-id", "title": "Incident", "source_type": "jira", "content": "The gateway stopped responding."},
        ])
        chunks = list(chunk_documents(docs, self.tokenizer))
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len({chunk["chunk_id"] for chunk in chunks}), 2)
        self.assertEqual({chunk["doc_id"] for chunk in chunks}, {"same-id"})
        self.assertEqual({chunk["source_row"] for chunk in chunks}, {0, 1})


if __name__ == "__main__":
    unittest.main()
