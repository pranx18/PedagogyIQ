import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import main
from llm_service import _PriorityCallQueue, task_config
from models import Base, DocumentChunk, GeneratedQuiz, User
from quiz_generator import QuizQuestion


class RecordingJobs:
    def __init__(self):
        self.enqueued = []
        self.cancelled = []
        self.seen = set()

    def enqueue(self, kind, job_id):
        if (kind, job_id) in self.seen:
            return False
        self.seen.add((kind, job_id))
        self.enqueued.append((kind, job_id))
        return True

    def cancel(self, kind, job_id):
        self.cancelled.append((kind, job_id))


class BackgroundGenerationTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.old_factory = main.SessionLocal
        self.old_jobs = main.generation_jobs
        main.SessionLocal = self.factory
        self.jobs = RecordingJobs()
        main.generation_jobs = self.jobs
        with self.factory() as db:
            db.add(User(id=1, name="Learner", email="learner@example.test"))
            db.add(DocumentChunk(learner_id=1, material_id="m1", is_user_supplied=True,
                topic_name="Arrays", source_name="notes.txt", chunk_index=0,
                chunk_text="Arrays store ordered values so programs can access each item by its position and update values as needed."))
            db.commit()

    def tearDown(self):
        main.SessionLocal = self.old_factory
        main.generation_jobs = self.old_jobs
        self.engine.dispose()

    def test_same_material_schedules_exactly_one_job(self):
        request = main.QuizGenerateRequest(topic="Arrays", concept="Arrays", subject="Python Programming", user_id=1)
        first = main.schedule_material_quiz(request)
        second = main.schedule_material_quiz(request)
        self.assertEqual(first["quiz_id"], second["quiz_id"])
        self.assertEqual(self.jobs.enqueued, [("quiz", first["quiz_id"])])

    def test_material_submission_queues_quiz_before_first_tutor_turn(self):
        request = main.StepwiseTutorMessageRequest(
            learner_id=1, topic="Arrays", style="Lecture", message="",
            source_text="Arrays store ordered values so programs can access items by position and update them efficiently.",
            subject="Python Programming",
        )
        with patch.object(main, "_generate_stepwise_reply", return_value="What do you already know about arrays?"):
            response = main.stepwise_tutor_message(request)
        self.assertTrue(response["quiz_id"])
        self.assertEqual(self.jobs.enqueued, [("quiz", response["quiz_id"])])

    def test_material_change_marks_saved_quiz_outdated_and_cancels(self):
        with self.factory() as db:
            old = GeneratedQuiz(id="old-quiz", user_id=1, topic_name="Arrays", questions=[], status="generating", material_fingerprint="old")
            db.add(old)
            db.commit()
        main._persist_learner_material(1, "Arrays", "A new passage explains that arrays can represent tables, matrices, and vectors in numerical programs.")
        with self.factory() as db:
            self.assertTrue(db.get(GeneratedQuiz, "old-quiz").is_outdated)
        self.assertIn(("quiz", "old-quiz"), self.jobs.cancelled)

    def test_ready_poll_does_not_schedule_and_generating_poll_reports_progress(self):
        with self.factory() as db:
            db.add(GeneratedQuiz(id="ready", user_id=1, topic_name="Arrays", questions=[], status="ready", generation_progress={"requested_count": 4}))
            db.add(GeneratedQuiz(id="running", user_id=1, topic_name="Arrays", questions=[], status="generating", generation_progress={"requested_count": 4}))
            db.commit()
        ready = main.get_generated_quiz("ready", user_id=1)
        running = main.get_generated_quiz("running", user_id=1)
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(running["status"], "generating")
        self.assertIn("0 of 4", running["generation_notice"])
        self.assertEqual(self.jobs.enqueued, [("quiz", "running")])

    def test_restarted_job_uses_completed_chunk_checkpoint(self):
        chunks = [
            {"id": 12, "material_id": "m", "chunk_index": 0, "content": "first chunk long enough"},
            {"id": 13, "material_id": "m", "chunk_index": 1, "content": "second chunk long enough"},
        ]
        saved_question = QuizQuestion(1, "Saved question?", ["A", "B", "C", "D"], 0, "evidence", .5, "Arrays", "Arrays", "multiple_choice", source_chunk_id=12)
        new_question = QuizQuestion(2, "Second question?", ["A", "B", "C", "D"], 1, "evidence", .5, "Arrays", "Arrays", "multiple_choice", source_chunk_id=13)
        with self.factory() as db:
            db.add(GeneratedQuiz(id="resume", user_id=1, topic_name="Arrays", questions=[main.asdict(saved_question)], status="generating",
                generation_progress={"requested_count": 2, "selected_chunks": chunks, "completed_chunk_ids": [12]},
                generation_config={"count": 2, "subject": "Python Programming"}))
            db.commit()
        seen = []
        def fake_generate(**kwargs):
            seen.append(kwargs["chunk_id"])
            return new_question
        with patch.object(main.quiz_generator, "_difficulty_plan", return_value=["easy", "medium"]), \
             patch.object(main.quiz_generator, "_calculate_target_difficulty", return_value=.5), \
             patch.object(main.quiz_generator, "generate_from_material_chunk", side_effect=fake_generate):
            main._generate_quiz_job("resume")
        self.assertEqual(seen, [13])
        with self.factory() as db:
            saved = db.get(GeneratedQuiz, "resume")
            self.assertEqual(saved.status, "ready")
            self.assertEqual(len(saved.questions), 2)

    def test_priority_queue_runs_tutor_before_next_quiz_question(self):
        calls = _PriorityCallQueue()
        running = threading.Event()
        release = threading.Event()
        order = []
        def current_question():
            order.append("quiz-1-start")
            running.set()
            release.wait(3)
            order.append("quiz-1-end")
            return 1
        with ThreadPoolExecutor(max_workers=3) as pool:
            first = pool.submit(calls.submit, 1, current_question)
            self.assertTrue(running.wait(2))
            second = pool.submit(calls.submit, 1, lambda: order.append("quiz-2") or 2)
            time.sleep(.05)
            tutor = pool.submit(calls.submit, 10, lambda: order.append("tutor") or 3)
            time.sleep(.05)
            release.set()
            first.result(2); tutor.result(2); second.result(2)
        self.assertEqual(order, ["quiz-1-start", "quiz-1-end", "tutor", "quiz-2"])

    def test_quiz_model_override_changes_only_quiz_task(self):
        with patch.dict(os.environ, {"LLM_MODEL_QUIZ": "small-quiz-model"}, clear=False):
            self.assertEqual(task_config("quiz")[0], "small-quiz-model")
            self.assertEqual(task_config("tutor")[0], os.getenv("LLM_MODEL_TUTOR", "qwen2.5:3b"))


if __name__ == "__main__":
    unittest.main()
