"""Focused integration checks for the existing interactive lesson flow.

Run from this directory with:
    python -m unittest test_interactive_lessons -v

Ollama calls are mocked so the checks are fast and deterministic. The app's
SQLite session persistence is exercised against a temporary database.
"""

import unittest
from unittest.mock import patch, Mock

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from fastapi import HTTPException

import main
from models import Base
from lesson_generation import (
    INTERACTIVE_STYLES,
    SUPPORTED_TEACHING_STYLES,
    generate_interactive_lesson_turn,
)
from content_generator import TeachingStyle


PROFILE = {
    "AR": 0.82,
    "SI": 0.45,
    "VV": 0.91,
    "SG": 0.64,
}
PROFILE_LABELS = "Active-Sensing-Visual-Sequential"
SOURCE_TEXT = (
    "A for loop visits each item in a sequence. The loop body runs once for each item. "
    "The range function produces a sequence of numbers up to, but not including, its stop value."
)


class InteractiveLessonTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=self.engine)
        self.test_session_factory = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.old_session_factory = main.SessionLocal
        self.old_rag_pipeline = main.rag_pipeline
        main.SessionLocal = self.test_session_factory
        main.rag_pipeline = main.RAGPipeline()

    def tearDown(self):
        main.SessionLocal = self.old_session_factory
        main.rag_pipeline = self.old_rag_pipeline
        self.engine.dispose()

    def test_only_lecture_and_project_methods_are_available(self):
        self.assertEqual(
            set(SUPPORTED_TEACHING_STYLES),
            {"Lecture", "Project Method"},
        )
        self.assertEqual(
            set(INTERACTIVE_STYLES),
            {"Lecture", "Project Method"},
        )

    def test_lecture_rag_drops_weak_subject_level_chunks(self):
        topic_chunks = [{"content": "User notes about variables", "relevance_score": 0.99}]
        subject_chunks = [
            {"content": "Python variables are assigned values", "relevance_score": 0.63},
            {"content": "Python functions use def", "relevance_score": 0.17},
        ]
        merged = main._merge_lesson_context(topic_chunks, subject_chunks)
        self.assertEqual([item["content"] for item in merged], [
            "User notes about variables", "Python variables are assigned values"
        ])

    def test_method_prompts_are_distinct_profile_aware_and_grounded(self):
        prompts = {}
        for style in sorted(INTERACTIVE_STYLES):
            response = Mock()
            response.raise_for_status.return_value = None
            response.json.return_value = {
                "message": {
                    "content": (
                        '{"reply":"Try the next step. [S1]","evaluation":"correct",'
                        '"misconception":"","confidence":0.9,"next_milestone":"Next step"}'
                    )
                }
            }
            with patch("lesson_generation.requests.post", return_value=response) as post:
                result = generate_interactive_lesson_turn(
                    topic="Loops",
                    teaching_style=style,
                    fs_profile=PROFILE,
                    rag_context="[S1] Source: Course notes\n" + SOURCE_TEXT,
                    conversation=[{"role": "assistant", "content": "Opening prompt"}],
                    learner_message="I think it prints three times.",
                    progress={"understanding_level": "developing", "evaluated_answers": 1},
                    structured=True,
                )
            self.assertEqual(result["evaluation"], "correct")
            payload = post.call_args.kwargs["json"]
            system = payload["messages"][0]["content"]
            self.assertIn("strongly Active", system)
            self.assertIn("Source: Course notes", system)
            self.assertIn("Return one JSON object only", system)
            prompts[style] = system
        self.assertEqual(len(set(prompts.values())), 2)

    def test_lecture_uses_learner_example_to_teach_instead_of_requesting_another(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"message": {"content": (
            '{"reply":"Variables bind a name to a value. Assignment lets a program update that value.",'
            '"evaluation":"correct","misconception":"","confidence":0.9,"next_milestone":"Assignment"}'
        )}}
        with patch("lesson_generation.requests.post", return_value=response) as post, \
             patch("lesson_generation.generate_lesson", return_value="## Variables\nA variable binds a name to a value.") as lesson:
            result = generate_interactive_lesson_turn(
                topic="Variables", teaching_style="Lecture", fs_profile=PROFILE,
                rag_context="[S1] Variables associate names with values.", conversation=[],
                learner_message="For example, score = 10", progress={"understanding_level": "developing"},
                structured=True,
            )
        self.assertIn("A variable binds a name to a value", result["reply"])
        self.assertNotIn("new example", result["reply"].lower())
        self.assertFalse(result["reply"].rstrip().endswith("?"))
        self.assertIn("## Variables", result["reply"])
        lesson.assert_called_once_with(
            "Variables", "Lecture", PROFILE, "[S1] Variables associate names with values.",
            learner_example="For example, score = 10",
        )
        prompt = post.call_args.kwargs["json"]["messages"][-1]["content"]
        self.assertIn("teach me the relevant lesson", prompt)
        self.assertIn("Do not ask me for another example", prompt)

    def test_uncited_opening_is_replaced_with_a_cited_source_extract(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"message": {"content": (
            "Welcome to Python basics. Today we will also cover functions and loops."
        )}}
        source = (
            "[S1] Source: Variables notes | relevance: 0.90\n"
            "Python has no command for declaring a variable. A variable is created the moment you first assign a value to it using the assignment operator (=)."
        )
        with patch("lesson_generation.requests.post", return_value=response):
            lesson = generate_interactive_lesson_turn(
                topic="Variables", teaching_style="Lecture", fs_profile=PROFILE,
                rag_context=source, conversation=[], learner_message="",
            )
        self.assertIn("Python has no command for declaring a variable.", lesson)
        self.assertIn("[S1]", lesson)
        self.assertIn("Variables", lesson)
        self.assertNotIn("functions", lesson.lower())
        self.assertNotIn("loops", lesson.lower())

    def test_opening_keeps_a_source_cited_response(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"message": {"content": (
            "Python creates a variable when a value is first assigned. [S1] What does assignment do?"
        )}}
        source = "[S1] Source: Variables notes | relevance: 0.90\nA variable is created when you first assign a value to it."
        with patch("lesson_generation.requests.post", return_value=response):
            lesson = generate_interactive_lesson_turn(
                topic="Variables", teaching_style="Lecture", fs_profile=PROFILE,
                rag_context=source, conversation=[], learner_message="",
            )
        self.assertIn("Python creates a variable", lesson)
        self.assertIn("[S1]", lesson)

    def test_uncited_lecture_chat_claims_are_replaced_with_source_material(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"message": {"content": (
            '{"reply":"Your example also shows how functions work.","evaluation":"correct",'
            '"misconception":"","confidence":0.9,"next_milestone":"Assignment"}'
        )}}
        source = (
            "[S1] Source: Variables notes | relevance: 0.90\n"
            "A variable is created the moment you first assign a value to it using the assignment operator (=)."
        )
        with patch("lesson_generation.requests.post", return_value=response), \
             patch("lesson_generation.generate_lesson", return_value="Functions let code run repeatedly."):
            result = generate_interactive_lesson_turn(
                topic="Variables", teaching_style="Lecture", fs_profile=PROFILE,
                rag_context=source, conversation=[], learner_message="For example, score = 10",
                structured=True,
            )
        self.assertIn("A variable is created", result["reply"])
        self.assertIn("[S1]", result["reply"])
        self.assertIn("You're close", result["reply"])
        self.assertNotIn("functions", result["reply"].lower())
        self.assertFalse(result["reply"].rstrip().endswith("?"))
        self.assertEqual(result["evaluation"], "partial")

    def test_uncited_follow_up_responds_to_answer_and_advances_without_repeating_opening(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"message": {"content": (
            "{\"reply\":\"Let's keep this tied to your study material.\",\"evaluation\":\"partial\","
            '"misconception":"","confidence":0.7,"next_milestone":"Assignment"}'
        )}}
        source = (
            "[S1] Source: Variables notes | relevance: 0.90\n"
            "Python is dynamically typed, meaning you do not need to specify the data type of a variable before assigning a value. "
            "The data type is automatically inferred, and a variable can even change types during execution. "
            "Python has no command for declaring a variable. "
            "A variable is created the moment you first assign a value to it using the assignment operator (=)."
        )
        opening = "Python is dynamically typed, meaning you do not need to state what type of data a variable will hold. [S1]"
        with patch("lesson_generation.requests.post", return_value=response):
            result = generate_interactive_lesson_turn(
                topic="Variables", teaching_style="Lecture", fs_profile=PROFILE,
                rag_context=source, conversation=[{"role": "assistant", "content": opening}],
                learner_message="A variable is a container that holds the value of a data type.",
                progress={"turn_count": 0}, structured=True,
            )
        self.assertIn("You're close", result["reply"])
        self.assertIn("created the moment you first assign", result["reply"])
        self.assertIn("[S1]", result["reply"])
        self.assertNotIn("In your own words, what does this source explain", result["reply"])
        self.assertNotEqual(result["reply"], opening)

    def test_both_chat_methods_persist_turns_progress_and_summary(self):
        for style in sorted(INTERACTIVE_STYLES):
            with self.subTest(style=style):
                def fake_tutor_turn(**kwargs):
                    if kwargs.get("structured"):
                        self.assertEqual(kwargs["teaching_style"], style)
                        self.assertIn(SOURCE_TEXT[:30], kwargs["rag_context"])
                        self.assertEqual(kwargs["fs_profile"], PROFILE)
                        return {
                            "reply": "Good prediction. Now try the next small step. [S1]",
                            "evaluation": "correct",
                            "misconception": "",
                            "confidence": 0.9,
                            "next_milestone": "Apply the idea",
                        }
                    return "Let's work through one step. What do you predict?"

                with patch.object(main, "generate_interactive_lesson_turn", side_effect=fake_tutor_turn):
                    generated = main.generate_lesson(main.LessonGenerateRequest(
                        topic="Loops",
                        style=style,
                        profile=PROFILE_LABELS,
                        source_text=SOURCE_TEXT,
                        fs_profile=PROFILE,
                    ))
                    self.assertTrue(generated["interactive"])
                    self.assertTrue(generated["chat_session_id"])
                    self.assertEqual(generated["chat_status"], "active")

                    turn = main.continue_interactive_lesson(main.LessonChatRequest(
                        session_id=generated["chat_session_id"],
                        message="It should print the value three times.",
                    ))
                    self.assertEqual(turn["evaluation"], "correct")
                    self.assertEqual(turn["progress"]["correct_answers"], 1)
                    self.assertEqual(len(turn["messages"]), 3)
                    self.assertTrue(turn["sources"])

                    resumed = main.get_interactive_lesson_session(generated["chat_session_id"])
                    self.assertEqual(resumed["messages"], turn["messages"])
                    self.assertEqual(resumed["lesson"]["style"], style)

                    finished = main.finish_interactive_lesson_session(
                        generated["chat_session_id"], main.ChatSessionActionRequest()
                    )
                    self.assertEqual(finished["status"], "completed")
                    self.assertEqual(finished["summary"]["questions_attempted"], 1)
                    self.assertTrue(finished["summary"]["recommended_next_activity"])

    def test_excluded_style_is_rejected(self):
        with self.assertRaises(HTTPException) as error:
            main.generate_lesson(main.LessonGenerateRequest(
                topic="Loops", style="Collaborative", profile=PROFILE_LABELS
            ))
        self.assertEqual(error.exception.status_code, 422)

    def test_invalid_chat_session_is_rejected(self):
        with self.assertRaises(HTTPException) as error:
            main.continue_interactive_lesson(main.LessonChatRequest(
                session_id="chat-does-not-exist", message="Continue"
            ))
        self.assertEqual(error.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
