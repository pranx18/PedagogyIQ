"""Regression checks for stepwise tutoring content quality and source cleanup."""

import unittest
from unittest.mock import Mock, patch

import lesson_generation
from rag_pipeline import clean_learning_material, split_learning_material


ARRAY_SOURCE = (
    "Arrays keep a group of related marks in an ordered collection. The first position is zero. "
    "A learner may access an item by its position and append another value. "
    "The source is intentionally different from the authored teaching explanation."
)


def good_arrays_explanation():
    return (
        "An array is an ordered collection that groups related values under one name. "
        "Think of a row of numbered lockers: each position helps you find one item. "
        "Here is a small example from a class score tracker:\n\n"
        "```python\nmarks = [82, 76, 91]\nsecond_mark = marks[1]\nprint(second_mark)\n```\n"
        "The list is created first, then the program looks up the value at position one and displays it. "
        "Python starts counting positions at zero, so position one points to the second item. "
        "This is useful because a program can keep a changing group of related scores together instead of "
        "creating a separate variable for every score. It also makes it straightforward to process the values "
        "one at a time later. Follow the example by noticing what is stored and which position is selected [S1]. "
        "Does this make sense so far?"
    )


class StepwiseQualityTests(unittest.TestCase):
    def test_arrays_fallback_is_a_real_teaching_turn_for_no_knowledge_flow(self):
        reply = lesson_generation.stepwise_curated_fallback("Arrays", 2, "initial")
        self.assertTrue(reply.startswith("An array is"))
        self.assertRegex(reply.lower(), r"think of|like a")
        self.assertIn("```python", reply)
        self.assertTrue(reply.endswith("Does this make sense so far?"))
        self.assertNotIn("Your study material says", reply)
        self.assertGreaterEqual(len(reply.split()), 120)
        self.assertIsNone(lesson_generation.validate_stepwise_reply(reply, "Arrays", ARRAY_SOURCE, 2, "initial"))

    def test_arrays_reexplanation_uses_a_different_complete_teaching_example(self):
        reply = lesson_generation.stepwise_curated_fallback("Arrays", 2, "reexplain", previous_explanation="scores")
        self.assertIn("temperatures =", reply)
        self.assertIn("```python", reply)
        self.assertTrue(reply.endswith("Does this make sense so far?"))
        self.assertGreaterEqual(len(reply.split()), 105)
        self.assertIsNone(lesson_generation.validate_stepwise_reply(reply, "Arrays", ARRAY_SOURCE, 2, "reexplain"))

    def test_question_or_restatement_does_not_advance_step_two(self):
        from tutor_state_machine import classify_reply_rules, transition_step

        message = "So an array is like a list?"
        self.assertEqual(classify_reply_rules(message), "question")
        result = transition_step(2, {"2": 0}, "question")
        self.assertEqual(result["current_step"], 2)
        self.assertEqual(result["action"], "respond_and_check")

        step_four = transition_step(4, {"4": 0}, "question")
        self.assertEqual(step_four["current_step"], 4)
        self.assertEqual(step_four["action"], "respond_and_check")

    def test_step_four_reexplanation_is_a_complete_different_example(self):
        reply = lesson_generation.stepwise_curated_fallback("Arrays", 4, "reexplain")
        self.assertIn("weather =", reply)
        self.assertIn("```python", reply)
        self.assertTrue(reply.endswith("Did this example make sense?"))
        self.assertGreaterEqual(len(reply.split()), 105)
        self.assertIsNone(lesson_generation.validate_stepwise_reply(reply, "Arrays", "", 4, "reexplain"))

    def test_step_four_confusion_retries_in_place_and_offers_choice_after_three(self):
        from tutor_state_machine import transition_step

        counts = {"4": 0}
        for retry in range(1, 4):
            transition = transition_step(4, counts, "confused")
            counts = transition["retry_counts"]
            self.assertEqual(transition["action"], "reexplain")
            self.assertEqual(transition["current_step"], 4)
            self.assertEqual(counts["4"], retry)
        self.assertTrue(transition["awaiting_choice"])

    def test_source_copy_and_bad_latex_are_rejected(self):
        copied = good_arrays_explanation().replace(
            "An array is an ordered collection that groups related values under one name.",
            "Arrays keep a group of related marks in an ordered collection.",
        )
        self.assertIn("copies a long phrase", lesson_generation.validate_stepwise_reply(
            copied, "Arrays", ARRAY_SOURCE, 2, "initial"
        ))
        self.assertIn("LaTeX", lesson_generation.validate_stepwise_reply(
            "The matrix is shown as \\[ A = \\begin{bmatri", "Arrays", ARRAY_SOURCE, 1, "initial"
        ))

    def test_invalid_model_output_retries_with_exact_reason_then_falls_back(self):
        bad = "Your study material says the array contains many values."
        responses = []
        for content in (bad, bad):
            response = Mock()
            response.json.return_value = {"message": {"content": content}}
            response.raise_for_status.return_value = None
            responses.append(response)
        with patch.object(lesson_generation.requests, "post", side_effect=responses) as post:
            reply = lesson_generation.generate_stepwise_tutor_reply(
                "Arrays", "Lecture", {}, f"[S1] Source: notes\n{ARRAY_SOURCE}", 2,
            )
        self.assertIn("```python", reply)
        self.assertNotIn("Your study material says", reply)
        self.assertEqual(post.call_count, 2)
        self.assertIn("it refers to or echoes the study material", post.call_args_list[1].kwargs["json"]["messages"][1]["content"])

    def test_code_linebreaks_survive_and_truncated_latex_is_removed(self):
        material = "Notes:\n```python\nmarks = [80, 75, 90]\nprint(marks[2])\nmarks.append(88)\n```\n\\[ A = \\begin{bmatri"
        cleaned = clean_learning_material(material)
        self.assertIn("print(marks[2])\nmarks.append(88)", cleaned)
        self.assertNotIn("bmatri", cleaned)
        chunks = split_learning_material(material)
        self.assertTrue(any("print(marks[2])\nmarks.append(88)" in chunk for chunk in chunks))

    def test_retry_accepts_validated_teaching_response(self):
        response = Mock()
        response.json.return_value = {"message": {"content": good_arrays_explanation()}}
        response.raise_for_status.return_value = None
        with patch.object(lesson_generation.requests, "post", return_value=response) as post:
            reply = lesson_generation.generate_stepwise_tutor_reply(
                "Arrays", "Lecture", {"AR": 0.5, "SI": 0.5},
                f"[S1] Source: notes\n{ARRAY_SOURCE}", 2,
            )
        self.assertEqual(reply, good_arrays_explanation())
        self.assertEqual(post.call_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
