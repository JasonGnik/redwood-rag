"""Regression checks for citations and scoped answers without consuming Codex usage."""

import unittest
from unittest.mock import patch

from answering import Answer, CitationSupport, InvalidAnswer, answer_question, claim_has_quote, supported_claims
from tracing import Tracer


def support_checks(*quotes):
    return CitationSupport(checks=[{"number": i, "supporting_quote": quote}
                                   for i, quote in enumerate(quotes, 1)])


class AnswerTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        self.tracer = Tracer(Path("/dev/null"))
        self.tracer.client = None
        self.results = [{"chunk_id": "guide:0:1", "text": "The certificate is valid for 18 months."}]

    def generate(self, status="answered", passage=1, quote="18 months."):
        reply = Answer(status=status, claims=[{"statement": "It lasts 18 months.", "passage": passage,
                                              "quote": quote}], missing="")
        with patch("answering.codex_answer", return_value=reply), patch(
            "answering.codex_structured", return_value=support_checks(quote)
        ):
            return answer_question("How long is it valid?", self.results, self.tracer)

    def test_claim_requires_a_real_quote_from_its_numbered_passage(self):
        self.assertEqual(self.generate()["claims"], [
            {"statement": "It lasts 18 months.", "passage": 1, "quote": "18 months."},
        ])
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

    def test_partial_draft_checks_missing_detail_before_discarding_a_claim(self):
        draft = Answer(status="partial", missing="  ", claims=[
            {"statement": "It lasts 18 months.", "quote": "18 months.", "passage": 1},
            {"statement": "It renews automatically.", "quote": "18 months.", "passage": 1},
        ])
        with patch("answering.codex_answer", return_value=draft), patch(
            "answering.supported_claims", wraps=supported_claims
        ) as support, patch("answering.codex_structured", return_value=support_checks("18 months.", None)):
            with self.assertRaisesRegex(InvalidAnswer, "incomplete"):
                answer_question("What are the terms and who owns it?", self.results, self.tracer)
            support.assert_not_called()

            draft.missing = "The owner is unknown."
            answer = answer_question("What are the terms and who owns it?", self.results, self.tracer)
        support.assert_called_once()
        self.assertEqual(answer["status"], "partial")
        self.assertEqual(answer["claims"], [draft.claims[0].model_dump()])
        self.assertEqual(answer["missing"], "The owner is unknown. Part of the requested answer lacked a verifiable citation.")

    def test_material_detail_requires_a_continuous_quote_from_the_same_passage(self):
        original = "18 months."
        full = "18 months. It renews automatically."
        draft = Answer(status="answered", missing="", claims=[{
            "statement": "The certificate lasts 18 months and renews automatically.",
            "passage": 1, "quote": original,
        }])
        # Even if another source contains a perfect repair, only source 1 can support this claim.
        self.results.append({"chunk_id": "other", "text": full})
        for suffix, proposed, expected in [
            ("", None, None),
            ("", full, None),
            (" It renews automatically.", full, full),
            (" Renewal follows approval. It renews automatically.", full, None),
            (" It renews automatically.", "It renews automatically.", None),
        ]:
            with self.subTest(suffix=suffix, proposed=proposed):
                self.results[0]["text"] = "The certificate is valid for 18 months." + suffix
                self.assertTrue(claim_has_quote(draft.claims[0], self.results))
                with patch("answering.codex_answer", return_value=draft), patch(
                    "answering.codex_structured", return_value=support_checks(proposed)
                ) as check:
                    answer = answer_question("How long, and how is it renewed?", self.results, self.tracer)
                self.assertEqual(check.call_args.args[0]["cited_passages"], {"1": self.results[0]["text"]})
                self.assertEqual(check.call_args.args[0]["claims"][0]["statement"], draft.claims[0].statement)
                if expected:
                    self.assertEqual(answer["status"], "answered")
                    self.assertEqual(answer["claims"], [{**draft.claims[0].model_dump(), "quote": expected}])
                else:
                    self.assertEqual((answer["status"], answer["claims"]), ("insufficient", []))

    def test_unsupported_detail_downgrades_mixed_answer_to_partial(self):
        draft = Answer(status="answered", missing="", claims=[
            {"statement": "It lasts 18 months.", "quote": "18 months.", "passage": 1},
            {"statement": "It automatically renews after 18 months.", "quote": "18 months.", "passage": 1},
        ])
        with patch("answering.codex_answer", return_value=draft), patch(
            "answering.codex_structured", return_value=support_checks("18 months.", None)
        ) as check:
            answer = answer_question("What are the terms?", self.results, self.tracer)
        check.assert_called_once()
        self.assertEqual((answer["status"], answer["claims"]), ("partial", [draft.claims[0].model_dump()]))
        self.assertTrue(answer["missing"])

    def test_missing_support_check_cannot_approve_a_claim(self):
        draft = Answer(status="answered", missing="", claims=[{
            "statement": "It lasts 18 months.", "quote": "18 months.", "passage": 1,
        }])
        with patch("answering.codex_answer", return_value=draft), patch(
            "answering.codex_structured", return_value=support_checks()
        ), self.assertRaisesRegex(ValueError, "omitted"):
            answer_question("How long?", self.results, self.tracer)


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

    def run_review(self, decision, final=None, *, support=None):
        from answering import review_answer

        def respond(payload, instructions, schema, model):
            if schema is CitationSupport:
                return support or support_checks(*(claim["quote"] for claim in payload["claims"]))
            return final if schema is Answer else decision

        with patch("answering.codex_structured", side_effect=respond) as calls:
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

    def test_missing_search_replacement_keeps_draft_and_runs_query(self):
        from answering import Review
        self.retrieve.return_value = self.sources
        decision = Review(action="search", reason="Missing owner", query="certificate owner", replacement=None)
        answer, _, details = self.run_review(decision)
        self.assertEqual(answer, self.draft)
        self.assertIn("omitted", details["rejected_edit"])
        self.retrieve.assert_called_once_with("certificate owner")

    def test_incomplete_partial_edit_keeps_draft_and_runs_query(self):
        from answering import Review
        self.retrieve.return_value = []
        partial = Answer(**{**self.draft, "missing": ""})
        decision = Review(action="search", reason="Missing owner", query="certificate owner", replacement=partial)
        with patch("answering.supported_claims", side_effect=ValueError("Codex timed out.")) as support:
            answer, _, details = self.run_review(decision)
        support.assert_not_called()
        self.assertEqual(answer, self.draft)
        self.assertIn("incomplete", details["rejected_edit"])
        self.retrieve.assert_called_once_with("certificate owner")

    def test_incomplete_final_keeps_verified_replacement(self):
        from answering import Review
        self.retrieve.return_value = [{"chunk_id": "two", "text": "Owner unknown."}]
        replacement = Answer(**{**self.draft, "missing": "Certificate owner"})
        decision = Review(action="search", reason="Missing owner", query="certificate owner", replacement=replacement)
        for final in [Answer(**{**self.draft, "missing": ""}), Answer(status="answered", claims=[], missing="")]:
            with self.subTest(final=final):
                answer, _, details = self.run_review(decision, final)
                self.assertEqual(answer, replacement.model_dump())
                self.assertIn("incomplete", details["rejected_final"])

    def test_revised_citation_is_validated(self):
        from answering import Review
        invalid = Answer(status="answered", missing="", claims=[{"passage": 1, "statement": "Pat owns it.", "quote": "Pat"}])
        answer, _, details = self.run_review(Review(action="revise", reason="Added owner", query="", replacement=invalid))
        self.assertEqual(answer, self.draft)
        self.assertIn("citation", details["rejected_edit"])

    def test_unsupported_review_and_final_keep_the_verified_draft(self):
        from answering import Review
        invalid = Answer(status="answered", missing="", claims=[{
            "passage": 1, "statement": "It renews automatically after 18 months.", "quote": "18 months",
        }])
        self.retrieve.return_value = [{"chunk_id": "two", "text": "It renews automatically."}]
        decision = Review(action="search", reason="Check renewal", query="renewal", replacement=invalid)
        answer, _, details = self.run_review(decision, invalid, support=support_checks(None))
        self.assertEqual(answer, self.draft)
        self.assertIn("citation", details["rejected_edit"])
        self.assertIn("citation", details["rejected_final"])

    def test_support_timeout_propagates_during_edit_and_final(self):
        from answering import Review, review_answer

        edit = Review(action="revise", reason="Check duration", query="", replacement=self.draft)
        search = Review(action="search", reason="Find owner", query="owner", replacement=self.draft)
        self.retrieve.return_value = [{"chunk_id": "two", "text": "Owner is Pat."}]
        final = Answer(status="answered", missing="", claims=[
            {"passage": 2, "statement": "Pat owns it.", "quote": "Owner is Pat."},
        ])
        for stage, replies in [
            ("edit", [edit]),
            ("final", [search, support_checks("18 months"), final]),
        ]:
            with self.subTest(stage=stage), patch(
                "answering.codex_structured", side_effect=[*replies, ValueError("Codex timed out.")]
            ), self.assertRaisesRegex(ValueError, "Codex timed out"):
                review_answer("Who owns it?", self.draft, self.sources, self.retrieve, self.tracer)
