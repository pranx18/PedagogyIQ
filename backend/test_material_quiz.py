"""Acceptance checks for quizzes grounded exclusively in persisted learner material."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from requests import Timeout

import main
from models import Base, DocumentChunk, User
from quiz_generator import QuizGenerator


class TestJobs:
    def enqueue(self, *_): return True
    def cancel(self, *_): return None


class MaterialQuizAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=self.engine)
        self.factory = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.old_factory = main.SessionLocal
        self.old_generator = main.quiz_generator
        self.old_jobs = main.generation_jobs
        main.SessionLocal = self.factory
        main.quiz_generator = QuizGenerator()
        main.generation_jobs = TestJobs()
        with self.factory() as db:
            db.add(User(id=912, email="material-quiz@example.invalid", name="Material Quiz"))
            db.commit()

    def tearDown(self):
        main.SessionLocal = self.old_factory
        main.quiz_generator = self.old_generator
        main.generation_jobs = self.old_jobs
        self.engine.dispose()

    @staticmethod
    def finish_job(result):
        if result.get("quiz_id"):
            main._generate_quiz_job(result["quiz_id"])
            return main.get_generated_quiz(result["quiz_id"])
        return result

    def add_chunk(self, topic, text, material_id="material-a", index=0):
        with self.factory() as db:
            chunk = DocumentChunk(
                learner_id=912, material_id=material_id, is_user_supplied=True,
                topic_name=topic, source_name="learner-notes.txt", chunk_index=index,
                chunk_text=text,
            )
            db.add(chunk)
            db.commit()
            db.refresh(chunk)
            return chunk.id

    @staticmethod
    def valid_question(quote="A variable stores a value under a name."):
        return json.dumps({
            "question": "What stores a value under a name?",
            "options": ["A variable", "A loop", "A comment", "A module"],
            "correct_answer": "A variable",
            "explanation": "A variable stores a value under a name.",
            "supporting_quote": quote,
        })

    def request(self, **overrides):
        data = {
            "lesson": "LESSON ONLY: a unique invented statement must never enter the quiz.",
            "topic": "Concept A", "concept": "Concept A", "subject": "Python Programming",
            "count": 1, "user_id": 912, "lesson_id": None, "profile": "Visual-Sensing",
        }
        data.update(overrides)
        return main.QuizGenerateRequest(**data)

    def test_quiz_uses_selected_learners_topic_material_not_lesson_or_other_topic(self):
        source_a = "A variable stores a value under a name. Assignment connects a name with its value in Python."
        source_b = "A loop repeats a group of instructions while a condition remains true in a program."
        chunk_a = self.add_chunk("Concept A", source_a)
        self.add_chunk("Concept B", source_b, material_id="material-b")
        main.quiz_generator.material_llm.generate = Mock(return_value=self.valid_question())

        result = main.generate_quiz(self.request())
        result = self.finish_job(result)

        with self.factory() as db:
            saved = db.get(main.GeneratedQuiz, result["quiz_id"])
        self.assertEqual(result["count"], 1)
        self.assertEqual(saved.questions[0]["source_chunk_id"], chunk_a)
        self.assertIn(saved.questions[0]["evidence"].casefold(), source_a.casefold())
        self.assertNotIn("invented statement", main.quiz_generator.material_llm.generate.call_args.args[0].casefold())
        self.assertNotIn(source_b, main.quiz_generator.material_llm.generate.call_args.args[0])

    def test_no_material_returns_explicit_status_even_when_request_has_lesson_text(self):
        result = main.generate_quiz(self.request())
        result = self.finish_job(result)
        self.assertEqual(result["status"], "no_material")
        self.assertEqual(result["questions"], [])
        self.assertIn("No learner-supplied material", result["generation_notice"])

    def test_bad_model_quote_is_retried_then_fallback_quote_is_verified(self):
        text = "Python creates a variable when a value is first assigned using the assignment operator."
        chunk_id = self.add_chunk("Concept A", text)
        main.quiz_generator.material_llm.generate = Mock(return_value=self.valid_question("Invented quote."))

        result = main.generate_quiz(self.request())
        result = self.finish_job(result)

        with self.factory() as db:
            saved = db.get(main.GeneratedQuiz, result["quiz_id"])
        question = saved.questions[0]
        self.assertEqual(main.quiz_generator.material_llm.generate.call_count, 2)
        self.assertEqual(question["source_chunk_id"], chunk_id)
        self.assertEqual(question["generation_source"], "rule_fallback")
        self.assertIn(question["evidence"].casefold(), text.casefold())
        self.assertEqual(len(question["options"]), 4)

    def test_ollama_timeout_uses_verified_rule_fallback_without_server_error(self):
        text = "Python creates a variable when a value is first assigned using the assignment operator."
        self.add_chunk("Concept A", text)
        main.quiz_generator.material_llm.generate = Mock(side_effect=Timeout("Ollama is unavailable"))

        result = main.generate_quiz(self.request())
        result = self.finish_job(result)

        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["generation_mode"], "rule_fallback")
        self.assertIn("verified questions", result["generation_notice"])

    def test_repeated_submission_for_same_material_is_idempotent(self):
        first = "A variable stores a value under a name and programs can access that value later."
        second = "Assignment creates a variable when Python first receives a value with the equals operator."
        self.add_chunk("Concept A", first, material_id="material-a", index=0)
        self.add_chunk("Concept A", second, material_id="material-a", index=1)
        main.quiz_generator.material_llm.generate = Mock(return_value="not valid JSON")

        result_one = main.generate_quiz(self.request())
        result_one = self.finish_job(result_one)
        call_count = main.quiz_generator.material_llm.generate.call_count
        result_two = main.generate_quiz(self.request())
        self.assertEqual(result_one["quiz_id"], result_two["quiz_id"])
        self.assertEqual(result_two["status"], "ready")
        self.assertEqual(main.quiz_generator.material_llm.generate.call_count, call_count)

    def test_saved_material_and_quizzes_work_after_database_connection_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "restart.sqlite"
            engine = create_engine(f"sqlite:///{database_path}")
            Base.metadata.create_all(bind=engine)
            factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
            with factory() as db:
                db.add(User(id=913, email="restart@example.invalid", name="Restart Test"))
                db.commit()
            main.SessionLocal = factory
            main._persist_learner_material(
                913, "Concept A",
                "A variable stores a value under a name. Assignment connects the name to that stored value.",
                source_name="notes.txt",
            )
            engine.dispose()
            restarted_engine = create_engine(f"sqlite:///{database_path}")
            main.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=restarted_engine)
            main.quiz_generator.material_llm.generate = Mock(return_value=self.valid_question())
            result = main.generate_quiz(self.request(user_id=913))
            result = self.finish_job(result)
            self.assertEqual(result["status"], "ready")
            restarted_engine.dispose()


if __name__ == "__main__":
    unittest.main()
