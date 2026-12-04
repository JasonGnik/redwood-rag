import unittest
from unittest.mock import patch

from grounded_answer import GroundedAnswer, grounded_answer


class GroundedAnswerTests(unittest.TestCase):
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
