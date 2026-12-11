"""Focused validation tests for source-grounded adaptive quiz generation."""

import json
import os
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import main
from models import Base, ConceptMastery, DocumentChunk, GeneratedQuiz, QuizAttempt, User
from quiz_generator import QuizGenerator, QuizGenerationError, QuizQuestion


LESSON = (
    "A variable stores a value under a name. Assignment associates a name with a value. "
    "The print function displays a value in the console. A program can read a variable later."
)


class QuizGenerationTests(unittest.TestCase):
    def setUp(self):
        self.generator = QuizGenerator()

    def test_material_quiz_model_default_and_override(self):
        with patch.dict(os.environ):
            os.environ.pop("LLM_MODEL_QUIZ", None)
            self.assertEqual(QuizGenerator().material_llm.model, "qwen2.5:3b")
            os.environ["LLM_MODEL_QUIZ"] = "qwen2.5:0.5b-instruct"
            self.assertEqual(QuizGenerator().material_llm.model, "qwen2.5:0.5b-instruct")

    def test_api_persists_generated_quiz_scores_saved_key_and_prevents_duplicate_submission(self):
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
        factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        old_factory, old_rag, old_jobs = main.SessionLocal, main.rag_pipeline, main.generation_jobs
        main.generation_jobs = type("TestJobs", (), {"enqueue": lambda *_: True, "cancel": lambda *_: None})()
        old_llm = main.quiz_generator.llm
        old_material_llm = main.quiz_generator.material_llm
        main.SessionLocal = factory
        main.rag_pipeline = Mock()
        main.rag_pipeline.retrieve_context.return_value = []
        main.quiz_generator.llm = Mock()
        main.quiz_generator.llm.generate.return_value = json.dumps({"questions": [{
            "question": "What stores a value under a name?", "learning_objective": "Recognize variables",
            "question_type": "multiple_choice", "options": ["A variable", "A loop", "A comment", "A module"],
            "correct_answer": "A variable", "explanation": "A variable stores a value under a name.",
            "evidence": "A variable stores a value under a name.", "difficulty": "easy",
        }]})
        try:
            with factory() as db:
                db.add(User(id=81, email="quiz-test@example.invalid", name="Quiz Test"))
                db.add(DocumentChunk(
                    learner_id=81, material_id="quiz-test-material", is_user_supplied=True,
                    topic_name="Variables", source_name="notes.txt", chunk_index=0,
                    chunk_text=LESSON,
                ))
                db.commit()
            main.quiz_generator.material_llm = Mock()
            main.quiz_generator.material_llm.generate.return_value = json.dumps({
                "question": "What stores a value under a name?", "options": ["A variable", "A loop", "A comment", "A module"],
                "correct_answer": "A variable", "explanation": "A variable stores a value under a name.",
                "supporting_quote": "A variable stores a value under a name.",
            })
            generated = main.generate_quiz(main.QuizGenerateRequest(
                lesson="This generated lesson contains a unique claim that must not appear in the quiz.",
                topic="Variables", concept="Variables", subject="Python Programming",
                count=1, user_id=81,
            ))
            main._generate_quiz_job(generated["quiz_id"])
            generated = main.get_generated_quiz(generated["quiz_id"], user_id=81)
            saved_id = generated["quiz_id"]
            with factory() as db:
                persisted = db.get(GeneratedQuiz, saved_id)
                self.assertIsNotNone(persisted)
                self.assertEqual(persisted.questions[0]["source_chunk_id"], 1)
                self.assertIn(persisted.questions[0]["evidence"], LESSON)
                correct_index = persisted.questions[0]["correct_option"]
                wrong_index = (correct_index + 1) % len(persisted.questions[0]["options"])
            submitted = main.submit_quiz(main.QuizSubmitRequest(
                quiz_id=saved_id, answers={str(generated["questions"][0]["id"]): correct_index},
                user_id=81, topic="Variables", style="Lecture",
            ))
            self.assertEqual(submitted["score"], 100)
            self.assertTrue(submitted["answer_review"][0]["is_correct"])
            self.assertIn("evidence", submitted["answer_review"][0])
            graph = main.select_topic(main.TopicSelectRequest(subject="Python Programming", user_id=81))
            graph_mastery = {node["label"]: node["mastery"] for node in graph["graph"]["nodes"]}
            self.assertEqual(graph_mastery["Variables"], 1.0)
            self.assertNotEqual(graph["topic"], "Variables")
            with factory() as db:
                attempt = db.query(QuizAttempt).filter_by(quiz_id=saved_id).one()
                self.assertEqual(attempt.score, 100)
                mastery = db.query(ConceptMastery).filter_by(user_id=81).one()
                self.assertEqual(mastery.attempts, 1)
                self.assertEqual(mastery.correct_attempts, 1)
            with self.assertRaises(HTTPException) as duplicate:
                main.submit_quiz(main.QuizSubmitRequest(
                    quiz_id=saved_id, answers={str(generated["questions"][0]["id"]): wrong_index}, user_id=81,
                ))
            self.assertEqual(duplicate.exception.status_code, 409)
        finally:
            main.SessionLocal, main.rag_pipeline, main.generation_jobs = old_factory, old_rag, old_jobs
            main.quiz_generator.llm = old_llm
            main.quiz_generator.material_llm = old_material_llm
            engine.dispose()

    def test_difficulty_plan_has_exact_requested_size_and_progression(self):
        for count in range(1, 11):
            plan = self.generator._difficulty_plan(count)
            self.assertEqual(len(plan), count)
            self.assertEqual(plan, sorted(plan, key={"easy": 0, "medium": 1, "hard": 2}.get))

    def test_parser_accepts_schema_object_and_markdown_fence(self):
        data = '{"questions":[{"question":"What stores a value?"}]}'
        self.assertEqual(self.generator._parse_json_response(data)[0]["question"], "What stores a value?")
        self.assertEqual(self.generator._parse_json_response(f"```json\n{data}\n```"), self.generator._parse_json_response(data))

    def test_validator_rejects_incorrect_keys_missing_evidence_and_duplicate_questions(self):
        base = {
            "question": "What does a variable do?", "learning_objective": "Identify variable purpose",
            "question_type": "multiple_choice", "options": ["Stores a value", "Prints text", "Ends a loop", "Creates a file"],
            "correct_answer": "Stores a value", "explanation": "A variable stores a value under a name.",
            "evidence": "A variable stores a value under a name.", "difficulty": "easy",
        }
        invalid = dict(base, correct_answer="Prints text")
        self.assertEqual(self.generator._validate_questions([invalid], "Variables", "Variables", .5, 1, LESSON), [])
        invalid = dict(base, evidence="Lists are mutable.")
        self.assertEqual(self.generator._validate_questions([invalid], "Variables", "Variables", .5, 1, LESSON), [])
        self.assertEqual(self.generator._validate_questions([base, dict(base)], "Variables", "Variables", .5, 2, LESSON), [])

    def test_llm_generation_retries_invalid_output_then_returns_validated_quiz(self):
        valid = {
            "questions": [{
                "question": "What associates a name with a value?", "learning_objective": "Recognize assignment",
                "question_type": "multiple_choice", "options": ["Assignment", "Printing", "Iteration", "Comparison"],
                "correct_answer": "Assignment", "explanation": "Assignment associates a name with a value.",
                "evidence": "Assignment associates a name with a value.", "difficulty": "easy",
            }]
        }
        self.generator.llm.generate = Mock(side_effect=['{"questions":[]}', json.dumps(valid)])
        questions = self.generator.generate_quiz("Variables", "Variables", count=1, lesson_content=LESSON)
        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0].generation_source, "ollama")
        self.assertEqual(self.generator.llm.generate.call_count, 2)

    def test_fallback_is_explicit_source_grounded_and_has_mixed_answer_keys(self):
        self.generator.llm.generate = Mock(return_value="not valid output")
        questions = self.generator.generate_quiz("Variables", "Variables", count=4, lesson_content=LESSON)
        self.assertEqual(len(questions), 4)
        self.assertTrue(all(q.generation_source == "lesson_fallback" for q in questions))
        self.assertEqual({q.correct_option for q in questions}, {0, 1})
        self.assertTrue(all(q.evidence in LESSON for q in questions))

    def test_generation_fails_instead_of_inventing_quiz_when_context_is_insufficient(self):
        self.generator.llm.generate = Mock(return_value="invalid")
        with self.assertRaises(QuizGenerationError):
            self.generator.generate_quiz("Variables", "Variables", count=2, lesson_content="A variable stores a value.")

    def test_evaluation_returns_score_and_per_question_explanations(self):
        questions = [
            QuizQuestion(1, "Q1", ["A", "B"], 0, "First explanation", .25, "Variables", "Variables", "true_false"),
            QuizQuestion(2, "Q2", ["A", "B"], 1, "Second explanation", .5, "Variables", "Variables", "true_false"),
        ]
        result = self.generator.evaluate_answers(questions, [0, 0])
        self.assertEqual(result["score"], 50)
        self.assertEqual(result["correct_count"], 1)
        self.assertEqual(result["feedback"][1]["correct_answer"], "B")
        self.assertEqual(result["feedback"][1]["explanation"], "Second explanation")


if __name__ == "__main__":
    unittest.main()
