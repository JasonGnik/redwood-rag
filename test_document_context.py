import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

from document_context import whole_documents


class DocumentContextTests(unittest.TestCase):
    def test_cloud_parents_keep_rank_and_distinguish_reused_document_ids(self):
        hits = [{"source_row": i, "doc_id": "reused", "chunk_id": f"reused:{i}:{chunk}", "backend": "supabase"}
                for i, chunk in [(9, 1), (9, 3), (4, 0)]]
        hits[0].update(char_start=5, char_end=11)
        docs = [{"source_row": i, "doc_id": "reused", "title": f"Title {i}", "content": f"Full body {i}."}
                for i in [9, 4]]
        tracer = Mock()
        tracer.span.return_value = nullcontext({})
        with patch("supabase_store.fetch_parents", return_value=docs) as fetch:
            results = whole_documents(hits, tracer)
        fetch.assert_called_once_with([9, 4])
        self.assertEqual([r["chunk_id"] for r in results], ["reused:9:full", "reused:4:full"])
        self.assertEqual(results[0]["matched_chunk_id"], hits[0]["chunk_id"])
        self.assertEqual(results[0]["matched_excerpt"], "body 9")
        self.assertIn("Full body 4.", results[1]["text"])
