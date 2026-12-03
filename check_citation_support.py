"""Run the two live Luna cases explicitly with python -m unittest -v check_citation_support."""

import unittest

from answering import Answer, claim_has_quote, verify_answer


class LiveCitationSupportTests(unittest.TestCase):
    def test_certificate_renewal(self):
        claim = {"statement": "The certificate lasts 18 months and renews automatically.",
                 "passage": 1, "quote": "18 months."}
        draft = Answer(status="answered", claims=[claim], missing="")
        duration = "The certificate is valid for 18 months."
        renewal = "It renews automatically."
        for passage, has_renewal in [(duration, False), (f"{duration} {renewal}", True)]:
            with self.subTest(passage=passage):
                rows = [{"text": passage}]
                print(f"\nClaim: {claim['statement']}\nPassage: {passage}", flush=True)
                print(f"Quote-only check for {claim['quote']!r}: {claim_has_quote(draft.claims[0], rows)}",
                      flush=True)
                answer = verify_answer("How long, and how is it renewed?", draft, rows, discard_unsupported=True)
                print(f"Live support check: {answer}", flush=True)
                if has_renewal:
                    self.assertEqual(answer["status"], "answered")
                    kept, = answer["claims"]
                    self.assertIn(f"18 months. {renewal}", kept["quote"])
                    self.assertIn(kept["quote"], passage)
                    self.assertEqual(kept, {**claim, "quote": kept["quote"]})
                else:
                    self.assertEqual((answer["status"], answer["claims"]), ("insufficient", []))
