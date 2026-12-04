"""Regression checks for citations and scoped answers without consuming Codex usage."""

import unittest
from unittest.mock import patch

from answering import Answer, answer_question
from tracing import Tracer


class AnswerTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        self.tracer = Tracer(Path("/dev/null"))
        self.tracer.client = None
        self.results = [{"chunk_id": "guide:0:1", "text": "The certificate is valid for 18 months."}]

    def generate(self, status="answered", passage=1, quote="18 months"):
        reply = Answer(status=status, claims=[{"statement": "It lasts 18 months.", "passage": passage,
                                              "quote": quote}], missing="")
        with patch("answering.codex_answer", return_value=reply):
            return answer_question("How long is it valid?", self.results, self.tracer)

    def test_claim_requires_a_real_quote_from_its_numbered_passage(self):
        self.assertEqual(self.generate()["claims"][0]["passage"], 1)
        for passage, quote in [(2, "18 months"), (1, "24 months"), (1, " ")]:
            with self.subTest(passage=passage, quote=quote):
                answer = self.generate(passage=passage, quote=quote)
                self.assertEqual(answer["status"], "insufficient")
                self.assertEqual(answer["claims"], [])

    def test_abstentions_discard_generated_claims(self):
        for status in ["insufficient", "off_topic"]:
            self.assertEqual(self.generate(status=status)["claims"], [])

    def test_partial_answer_must_identify_missing_information(self):
        with self.assertRaises(ValueError):
            self.generate(status="partial")

    def test_unique_quote_can_recover_a_wrong_passage_number(self):
        self.results.insert(0, {"chunk_id": "other", "text": "A different policy."})
        self.assertEqual(self.generate()["claims"][0]["passage"], 2)

    def test_ambiguous_quote_cannot_recover_a_wrong_passage_number(self):
        self.results.insert(0, {"chunk_id": "other", "text": "A different policy."})
        self.results.append({"chunk_id": "also", "text": "The other renewal period is 18 months."})
        self.assertEqual(self.generate()["status"], "insufficient")


class ReviewTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from unittest.mock import Mock
        self.tracer = Tracer(Path("/dev/null"))
        self.tracer.client = None
        self.sources = [{"chunk_id": "one", "text": "Valid for 18 months."}]
        self.draft = Answer(status="partial", claims=[{"passage": 1, "statement": "Valid for 18 months.",
                            "quote": "18 months"}], missing="Owner").model_dump()
        self.retrieve = Mock()

    def run_review(self, decision, final=None):
        from answering import review_answer
        with patch("answering.codex_structured", side_effect=[decision, final]) as calls:
            result = review_answer("How long and who owns it?", self.draft, self.sources, self.retrieve, self.tracer)
            self.assertTrue(all(c.args[-1] == "gpt-5.6-luna" for c in calls.call_args_list))
            self.assertTrue(all(c.args[0]["question"] == "How long and who owns it?" for c in calls.call_args_list))
            return result

    def test_accept_and_revise_without_search(self):
        from answering import Review
        accept = Review(action="accept", reason="Complete", query="", replacement=None)
        self.assertEqual(self.run_review(accept)[0], self.draft)
        revise = Review(action="revise", reason="Off topic", query="",
                        replacement=Answer(status="off_topic", missing="", claims=[]))
        self.assertEqual(self.run_review(revise)[0]["status"], "off_topic")
        self.retrieve.assert_not_called()

    def test_off_topic_skips_review_and_follow_up(self):
        from answering import review_answer
        draft = {"status": "off_topic", "claims": [], "missing": ""}
        with patch("answering.codex_structured") as model:
            answer, _, details = review_answer("Write a song", draft, self.sources, self.retrieve, self.tracer)
            model.assert_not_called()
        self.retrieve.assert_not_called()
        self.assertEqual(answer, draft)
        self.assertEqual(details["action"], "skip")

    def test_only_one_search_preserves_source_numbers(self):
        from answering import Review
        decision = Review(action="search", reason="Owner not found", query="certificate owner", replacement=self.draft)
        extra = {"chunk_id": "two", "text": "Owner is Pat."}
        self.retrieve.return_value = self.sources + [extra, extra]
        final = Answer(status="answered", claims=self.draft["claims"] + [
            {"passage": 2, "statement": "Pat owns it.", "quote": "Owner is Pat."}], missing="")
        answer, sources, details = self.run_review(decision, final)
        self.assertEqual(answer["claims"][-1]["passage"], 2)
        self.assertEqual(sources, self.sources + [extra])
        self.assertEqual(details["added_sources"], ["two"])
        self.retrieve.assert_called_once_with("certificate owner")

    def test_duplicate_search_results_keep_partial_without_regenerating(self):
        from answering import Review
        self.retrieve.return_value = self.sources
        decision = Review(action="search", reason="Missing owner", query="certificate owner", replacement=self.draft)
        answer, _, details = self.run_review(decision)
        self.assertEqual(answer, self.draft)
        self.assertEqual(details["added_sources"], [])

    def test_revised_citation_is_validated(self):
        from answering import Review
        invalid = Answer(status="answered", missing="", claims=[{"passage": 1, "statement": "Pat owns it.", "quote": "Pat"}])
        answer, _, details = self.run_review(Review(action="revise", reason="Added owner", query="", replacement=invalid))
        self.assertEqual(answer, self.draft)
        self.assertIn("citation", details["rejected_edit"])

    def test_review_rejects_rebinding_quote_from_another_project(self):
        from answering import Review
        self.sources = [
            {"chunk_id": "project-a", "text": "Project A. Retain backups for 24 hours."},
            {"chunk_id": "project-b", "text": "Project B. Retain backups for 48 hours."},
        ]
        self.draft = Answer(status="answered", missing="", claims=[{
            "passage": 1, "statement": "Project A retains backups for 24 hours.",
            "quote": "Retain backups for 24 hours.",
        }]).model_dump()
        edit = Answer(status="answered", missing="", claims=[{
            "passage": 1, "statement": "Project A retains backups for 48 hours.",
            "quote": "Retain backups for 48 hours.",
        }])
        decision = Review(action="revise", reason="Change retention window", query="", replacement=edit)
        answer, sources, details = self.run_review(decision)
        self.assertEqual(answer, self.draft)
        self.assertEqual(sources, self.sources)
        self.assertIn("citation", details["rejected_edit"])

    def test_final_rejects_rebinding_quote_after_second_search(self):
        from answering import Review
        decision = Review(action="search", reason="Missing owner", query="certificate owner", replacement=self.draft)
        extra = {"chunk_id": "two", "text": "The other certificate. Owner is Pat."}
        self.retrieve.return_value = [extra]
        final = Answer(status="answered", missing="", claims=self.draft["claims"] + [
            {"passage": 1, "statement": "Pat owns it.", "quote": "Owner is Pat."},
        ])
        answer, sources, details = self.run_review(decision, final)
        self.assertEqual(answer, self.draft)
        self.assertEqual(sources, self.sources + [extra])
        self.assertIn("citation", details["rejected_final"])
