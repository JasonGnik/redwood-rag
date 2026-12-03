import unittest
from unittest.mock import patch

from eval_quote_first import QuoteFirst, quote_first


class QuoteFirstTests(unittest.TestCase):
    def test_claims_use_the_evidence_from_their_own_question_part(self):
        docs = [{"text": "Owner: Pat."}, {"text": "Issued in May."}]
        draft = QuoteFirst(parts=[
            {"requested_detail": "When?", "evidence": [{"passage": 2, "quote": "in May"}]},
            {"requested_detail": "Who?", "evidence": [{"passage": 1, "quote": "Pat"}]},
        ], status="answered", missing="", claims=[
            {"statement": "Pat owns it.", "part": 2, "evidence": 1},
            {"statement": "Issued in May.", "part": 1, "evidence": 1},
        ])
        with patch("eval_quote_first.codex_structured", return_value=draft) as call:
            answer, _, dropped = quote_first("When and who?", docs)
        self.assertEqual(dropped, 0)
        self.assertEqual([c["passage"] for c in answer["claims"]], [1, 2])
        self.assertEqual(set(call.call_args.args[0]), {"question", "passages"})

    def test_unmatched_quote_is_excluded_from_the_answer(self):
        draft = QuoteFirst(parts=[{"requested_detail": "When?", "evidence": [{"passage": 1, "quote": "in July"}]}],
                           status="answered", missing="", claims=[{"statement": "July.", "part": 1, "evidence": 1}])
        with patch("eval_quote_first.codex_structured", return_value=draft):
            answer, parts, dropped = quote_first("When?", [{"text": "Issued in May."}])
        self.assertEqual(dropped, 1)
        self.assertFalse(parts[0]["evidence"][0]["verified"])
        self.assertEqual((answer["status"], answer["claims"]), ("insufficient", []))
