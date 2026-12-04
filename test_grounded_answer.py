import unittest
from pathlib import Path
from unittest.mock import patch

from answering import ANSWER_MODEL, PARENT_ANSWER_MODEL, Answer, answer_question
from grounded_answer import GroundedAnswer, grounded_answer
from tracing import Tracer


class GroundedAnswerTests(unittest.TestCase):
    def test_parent_answer_uses_luna_if_primary_generation_fails(self):
        tracer = Tracer(Path("/dev/null"))
        tracer.client = None
        source = {"chunk_id": "policy:1:full", "text": "Rotate tokens quarterly."}
        draft = Answer(status="answered", missing="", claims=[
            {"statement": "Rotate quarterly.", "passage": 1, "quote": "Rotate tokens quarterly."},
        ])
        empty_answer = Answer(status="answered", claims=[], missing="")
        for unusable in (ValueError("timeout"), empty_answer):
            with self.subTest(unusable=unusable):
                metadata = {}
                with patch("grounded_answer.grounded_answer", side_effect=[unusable, draft]) as generate:
                    answer = answer_question("How often?", [source], tracer, source_spans=True, metadata=metadata)
                self.assertEqual([call.kwargs["model"] for call in generate.call_args_list],
                                 [PARENT_ANSWER_MODEL, ANSWER_MODEL])
                self.assertEqual(answer, draft.model_dump())
                self.assertEqual(metadata["answer_model_used"], ANSWER_MODEL)

    def test_source_span_copies_original_text_across_lines(self):
        source = {"text": "Rotation Policy\n\nRotate tokens quarterly.\nRecord the rotation date."}
        draft = GroundedAnswer(status="answered", missing="", claims=[
            {"statement": "Rotate quarterly and record the date.",
             "passage": 1, "first_line": 2, "last_line": 3},
        ])
        with patch("answering.codex_structured", side_effect=[draft, ValueError("unavailable")]):
            answer = grounded_answer("How do I rotate tokens?", [source])
        self.assertEqual(answer.claims[0].quote, "Rotate tokens quarterly.\nRecord the rotation date.")

    def test_invalid_revision_leaves_the_valid_draft(self):
        source = {"text": "Rotate tokens quarterly."}
        draft = GroundedAnswer(status="answered", missing="", claims=[
            {"statement": "Rotate quarterly.", "passage": 1, "first_line": 1, "last_line": 1},
        ])
        invalid = draft.model_copy(deep=True)
        invalid.claims[0].last_line = 2
        with patch("answering.codex_structured", side_effect=[draft, invalid]):
            answer = grounded_answer("How often?", [source])
        self.assertEqual(answer.claims[0].quote, source["text"])

    def test_partial_revision_without_missing_detail_leaves_the_valid_draft(self):
        source = {"text": "Rotate tokens quarterly."}
        draft = GroundedAnswer(status="answered", missing="", claims=[
            {"statement": "Rotate quarterly.", "passage": 1, "first_line": 1, "last_line": 1},
        ])
        invalid = draft.model_copy(update={"status": "partial"})
        with patch("answering.codex_structured", side_effect=[draft, invalid]):
            answer = grounded_answer("How often?", [source])
        self.assertEqual(answer.status, "answered")
