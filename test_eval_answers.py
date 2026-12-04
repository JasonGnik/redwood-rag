import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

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
    def test_saved_retrieval_uses_first_search_sources_and_generates_a_fresh_answer(self):
        tracer = Tracer(Path("/dev/null"))
        tracer.client = None
        question = {"question_id": "q", "question": "Duration?", "gold_answer": "18 months",
                    "answer_facts": ["18 months"], "expected_doc_ids": ["guide"]}
        sources = [{"doc_id": "guide", "chunk_id": "guide:1", "text": "18 months"},
                   {"doc_id": "other", "chunk_id": "other:1", "text": "Another policy."}]
        saved = {"results": sources, "initial_source_count": 1, "retrieval_ms": 10, "answer": "old answer"}
        answer = {"status": "answered", "claims": [{"passage": 1, "statement": "18 months",
                                                    "quote": "18 months"}], "missing": ""}
        grade = Grade(facts=[{"number": 1, "verdict": "covered", "reason": ""}],
                      citations=[{"number": 1, "verdict": "supported", "reason": ""}],
                      other_errors=[], summary="Correct.")
        with patch("eval_answers.answer_question", return_value=answer) as generate, patch(
            "eval_answers.review_answer", return_value=(answer, sources[:1], {"action": "accept"})
        ), patch("eval_answers.grade_answer", return_value=grade):
            row = evaluate_question(question, self.fail, tracer, saved_retrieval=saved)
        generate.assert_called_once_with(question["question"], sources[:1], tracer)
        self.assertEqual(row["outcome"], "pass")
        self.assertEqual(row["answer"], answer)

    def test_draft_grading_timeout_still_allows_review_and_final_grading(self):
        tracer = Tracer(Path("/dev/null"))
        tracer.client = None
        question = {"question_id": "q", "question": "Duration?", "gold_answer": "18 months",
                    "answer_facts": ["18 months"], "expected_doc_ids": ["guide"]}
        sources = [{"doc_id": "guide", "chunk_id": "guide:1", "text": "18 months"}]
        answer = {"status": "answered", "claims": [{"passage": 1, "statement": "18 months",
                                                    "quote": "18 months"}], "missing": ""}
        grade = Grade(facts=[{"number": 1, "verdict": "covered", "reason": ""}],
                      citations=[{"number": 1, "verdict": "supported", "reason": ""}],
                      other_errors=[], summary="Correct.")
        for error in (ValueError("timed out"), OSError("output unavailable")):
            with self.subTest(error=error), patch(
                "eval_answers.answer_question", return_value=answer
            ), patch("eval_answers.review_answer", return_value=(answer, sources, {"action": "accept"})) as review, patch(
                "eval_answers.grade_answer", side_effect=[error, grade]
            ) as grader:
                row = evaluate_question(question, lambda _: sources, tracer)
                self.assertEqual(row["outcome"], "pass")
                self.assertEqual(row["single_pass"]["outcome"], "error")
                self.assertIn(str(error), row["single_pass"]["error"])
                review.assert_called_once()
                self.assertEqual(grader.call_count, 2)

        from contextlib import contextmanager

        class FailingGradeTrace:
            recorded_failure = False

            @contextmanager
            def span(self, name, _inputs):
                yield {}
                if name == "citation-and-answer-grading" and not self.recorded_failure:
                    self.recorded_failure = True
                    raise OSError("grade trace unavailable")

        with patch("eval_answers.answer_question", return_value=answer), patch(
            "eval_answers.review_answer", return_value=(answer, sources, {"action": "accept"})
        ), patch("eval_answers.grade_answer", return_value=grade) as grader:
            row = evaluate_question(question, lambda _: sources, FailingGradeTrace())
        self.assertEqual(row["outcome"], "pass")
        self.assertNotIn("grade", row["single_pass"])
        self.assertEqual(grader.call_count, 2)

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
        self.assertEqual(row["initial_matched_documents"], ["guide"])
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


class SavedAnswerEvaluationTests(unittest.TestCase):
    def test_reports_render_when_draft_grading_is_unavailable(self):
        grade = {"facts": [], "citations": [], "other_errors": [], "summary": "Correct."}
        baseline = {"outcome": "error", "error": "Grading timed out."}
        row = {"question_id": "q", "question": "Duration?", "gold_answer": "18 months",
               "answer_facts": [], "results": [], "retrieval_ms": 0,
               "outcome": "pass", "grade": grade, "correct": True, "citations_supported": True}
        manifest = {"full_corpus": True}
        report = {"index": manifest, "answer_model": "draft", "grader_model": "grader",
                  "created_at": "fixture", "reasoning_effort": "low", "top_k": 5, "vector_weight": 0.25,
                  "question_ids": ["q"]}
        paired = {**row, "single_pass": baseline, "review_ms": 1, "review": {"action": "accept", "reason": "Complete."}}
        quote_first = {**row, "baseline": baseline,
                       "parts": [{"requested_detail": "Duration", "evidence": []}]}
        cases = [
            (dict(report, rows=[paired]), "1 of those answers passed after review."),
            (dict(report, experiment="quote-first", rows=[quote_first]), "Grading timed out."),
        ]
        for saved, expected in cases:
            with tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                (folder / "report.json").write_text(json.dumps(saved))
                with patch("answer_evaluation_ui.REPORT_DIR", folder):
                    app = AppTest.from_string(
                        "from answer_evaluation_ui import render_answer_evaluation\n"
                        "render_answer_evaluation('local', {'full_corpus': True}, None)\n"
                    ).run()
                    app.radio[0].set_value("All questions").run()
            self.assertFalse(app.exception)
            self.assertTrue(any(expected in element.value for element in [*app.caption, *app.markdown]))

    def test_execution_error_without_final_document_coverage_renders(self):
        def failed_retrieval(_):
            raise ValueError("Retrieval unavailable")

        manifest = {"full_corpus": True}
        question = {
            "question_id": "failed-retrieval", "question": "Where is the runbook?",
            "gold_answer": "See the operations guide.", "answer_facts": [],
            "expected_doc_ids": ["operations-guide"],
        }
        tracer = Tracer(Path("/dev/null"))
        tracer.client = None
        row = evaluate_question(question, failed_retrieval, tracer)
        self.assertEqual(row["expected_documents"], ["operations-guide"])
        self.assertNotIn("matched_documents", row)
        report = {
            "index": manifest, "answer_model": "draft", "grader_model": "grader",
            "created_at": "fixture", "reasoning_effort": "low", "top_k": 5, "vector_weight": 0.25,
            "question_ids": [row["question_id"]], "rows": [row],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "failed.json").write_text(json.dumps(report))
            with patch("answer_evaluation_ui.REPORT_DIR", path):
                app = AppTest.from_string(
                    "from answer_evaluation_ui import render_answer_evaluation\n"
                    "render_answer_evaluation('local', {'full_corpus': True}, None)\n"
                ).run()

        self.assertFalse(app.exception)
        self.assertEqual([element.value for element in app.error], ["initial retrieval: Retrieval unavailable"])
        self.assertIn(question["gold_answer"], [element.value for element in app.markdown])
        self.assertFalse(any("Expected sources retrieved:" in element.value for element in app.caption))
