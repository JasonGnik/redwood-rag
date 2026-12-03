"""Verify interrupted builds resume safely without re-embedding stored chunks."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import build_index


class IndexResumeTests(unittest.TestCase):
    def test_resume_reuses_completed_batches_and_rejects_changed_text(self):
        class Collection:
            def __init__(self):
                self.ids = set()
                self.fail = True
                self.added = []

            def add(self, ids, **kwargs):
                if self.ids and self.fail:
                    self.fail = False
                    raise RuntimeError("Simulated interrupted batch")
                self.added.extend(ids)
                self.ids.update(ids)

            def get(self, **kwargs):
                return {"ids": list(self.ids)}

            def count(self):
                return len(self.ids)

        collection = Collection()
        chunks = [{"chunk_id": str(i), "text": f"content {i}"} for i in range(129)]
        docs = pd.DataFrame({"doc_id": ["source"]})
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "index"
            with patch.object(build_index.pd, "read_parquet", return_value=docs), \
                 patch.object(build_index, "load_tokenizer"), \
                 patch.object(build_index, "chunk_documents", side_effect=lambda *args: iter(chunks)), \
                 patch.object(build_index, "open_collection", return_value=collection), \
                 patch.object(build_index, "fingerprint", return_value="source-hash"), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    build_index.build(target)
                self.assertEqual(collection.count(), 128)
                self.assertFalse((target / "manifest.json").exists())
                chunks[0]["text"] = "changed source"
                with self.assertRaisesRegex(ValueError, "changed"):
                    build_index.build(target, resume=True)
                self.assertEqual(collection.count(), 128)
                chunks[0]["text"] = "content 0"
                build_index.build(target, resume=True)
                self.assertEqual(collection.count(), 129)
                self.assertEqual(len(collection.added), 129)
                self.assertTrue((target / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
