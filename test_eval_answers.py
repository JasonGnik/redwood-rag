import unittest
from pathlib import Path
from unittest.mock import patch

from answering import CitationSupport, Review
from eval_answers import Grade, evaluate_question, grade_answer
from tracing import Tracer


class GradeTests(unittest.TestCase):
    def test_grader_receives_only_the_claims_cited_sources(self):
        question = {"question": "How long?", "gold_answer": "18 months", "answer_facts": ["18 months"]}
        answer = {"claims": [{"passage": 2, "statement": "18 months", "quote": "18 months"}]}
        results = [{"text": "other source"}, {"text": "The validity period is 18 months."}]
        grade = Grade(facts=[{"number": 1, "verdict": "covered", "reason": ""}],
                      citations=[{"number": 1, "verdict": "supported", "reason": ""}],
                      other_errors=[], summary="Correct duration.")
        with patch("eval_answers.codex_structured", return_value=grade) as call:
            grade_answer(question, answer, results)
            self.assertEqual(call.call_args.args[0]["cited_passages"], {"2": results[1]["text"]})
            grade.citations.clear()
            with self.assertRaisesRegex(ValueError, "omitted"):
                grade_answer(question, answer, results)


class PairedEvalTests(unittest.TestCase):
    def test_replay_attributes_quote_repair_and_time_to_verification(self):
        question = {"question_id": "q", "question": "What are the terms?", "gold_answer": "18 months, then renew.",
                    "answer_facts": ["18 months, then renew."], "expected_doc_ids": ["guide"]}
        full = "Valid for 18 months, then renew."
        sources = [{"doc_id": "guide", "chunk_id": "guide:1", "text": full}]
        claim = {"statement": full, "passage": 1, "quote": "18 months"}
        draft = {"status": "answered", "claims": [claim], "missing": ""}
        failed = Grade(facts=[{"number": 1, "verdict": "covered", "reason": ""}],
                       citations=[{"number": 1, "verdict": "unsupported", "reason": "Renewal is missing."}],
                       other_errors=[], summary="Renewal is missing.")
        prior = dict(answer=draft, results=sources, retrieval_ms=5, answer_ms=100, grade=failed.model_dump(),
                     grade_ms=45, correct=True, citations_supported=False, outcome="fail")
        verified = {**draft, "claims": [{**claim, "quote": full}]}
        tracer = Tracer(Path("/dev/null"))
        tracer.client = None
        now = 0

        def respond(payload, instructions, schema, model):
            nonlocal now
            if schema is CitationSupport:
                now += 2
                return CitationSupport(checks=[{"number": 1, "supporting_quote": full}])
            self.assertIs(schema, Review)
            self.assertEqual(payload["draft"], verified)
            now += 0.125
            return Review(action="accept", reason="Complete.", query="", replacement=None)

        def grade(q, answer, results):
            nonlocal now
            self.assertEqual(answer, verified)
            now += 4
            return Grade(facts=failed.facts, citations=[{"number": 1, "verdict": "supported", "reason": ""}],
                         other_errors=[], summary="Both terms are cited.")

        with patch("answering.codex_structured", side_effect=respond), patch(
            "eval_answers.grade_answer", side_effect=grade
        ) as grader, patch("eval_answers.time.monotonic", side_effect=lambda: now):
            row = evaluate_question(question, self.fail, tracer, prior)
        self.assertEqual(row["single_pass"], dict(answer=draft, answer_ms=100, outcome="fail", grade=failed.model_dump()))
        self.assertEqual(row["single_pass"]["answer"]["claims"][0]["quote"], "18 months")
        self.assertEqual(row["verified_draft"]["answer"], verified)
        self.assertEqual((row["verified_draft"]["outcome"], row["outcome"]), ("pass", "pass"))
        self.assertEqual(row["grade"], row["verified_draft"]["grade"])
        self.assertEqual(row["review"]["action"], "accept")
        self.assertTrue(row["reused_grade"])
        self.assertEqual((row["verification_ms"], row["review_ms"], row["answer_ms"]), (2000, 125, 2225))
        self.assertEqual((row["verified_draft"]["grade_ms"], row["grade_ms"]), (4000, 0))
        grader.assert_called_once()

    def test_unchanged_answer_reuses_grade_and_review_has_no_benchmark_labels(self):
        tracer = Tracer(Path("/dev/null"))
        tracer.client = None
        answer = {"status": "answered", "claims": [{"passage": 1, "statement": "18 months", "quote": "18 months"}],
                  "missing": ""}
        question = {"question_id": "q", "question": "How long?", "gold_answer": "benchmark only",
                    "answer_facts": ["benchmark fact"], "expected_doc_ids": ["guide"]}
        sources = [{"doc_id": "guide", "chunk_id": "guide:1", "text": "18 months"}]
        grade = Grade(facts=[{"number": 1, "verdict": "covered", "reason": ""}],
                      citations=[{"number": 1, "verdict": "supported", "reason": ""}],
                      other_errors=[], summary="Correct.")
        with patch("eval_answers.answer_question", return_value=answer), patch(
            "eval_answers.review_answer", return_value=(answer, sources, {"action": "accept"})
        ) as review, patch("eval_answers.grade_answer", return_value=grade) as grader:
            row = evaluate_question(question, lambda _: sources, tracer)
        self.assertEqual(row["outcome"], "pass")
        self.assertTrue(row["reused_grade"])
        self.assertEqual(row["single_pass"]["outcome"], "pass")
        self.assertEqual(row["matched_documents"], ["guide"])
        self.assertEqual(review.call_args.args[:3], ("How long?", answer, sources))
        grader.assert_called_once()

    def test_evidence_audit_maps_selected_lines_back_to_the_original_source(self):
        from eval_answers import EvidenceAudit, audit_sources
        tracer = Tracer(Path("/dev/null"))
        tracer.client = None
        q = {"question_id": "q", "question": "Who owns it?", "answer_facts": ["Pat owns it."]}
        sources = [{"text": "Policy\n\n  Owner: Pat"}]
        audit = EvidenceAudit(facts=[{"number": 1, "coverage": "full", "lines": [2], "reason": "Owner named."}])
        with patch("eval_answers.codex_structured", return_value=audit):
            self.assertEqual(audit_sources(q, sources, tracer)[0]["evidence"],
                             [{"passage": 1, "quote": "  Owner: Pat"}])
            audit.facts[0].lines = [3]
            with self.assertRaisesRegex(ValueError, "invalid source line"):
                audit_sources(q, sources, tracer)
