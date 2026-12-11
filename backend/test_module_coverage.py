"""Deterministic coverage for modules without focused tests and API integrations."""

import json
import asyncio
import threading
import unittest
from unittest.mock import Mock, patch

import networkx as nx
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import main
from content_generator import ContentGenerator
from feedback_loop import AdaptationEngine, ContinuousImprovementEngine, LearningFeedback
from generation_jobs import BackgroundGenerationQueue, job_fingerprint_key
from knowledge_graph import KnowledgeGraph
from learner_profiling import ILSProfiler
from models import Base, ConceptMastery, ConceptNode
from quiz_generator import QuizGenerator
from rag_pipeline import RAGPipeline
from rl_agent import StyleSelector


PROFILE_A = "Active-Sensing-Visual-Sequential"
SOURCE = (
    "A variable stores a value under a name. Assignment connects a name with its value in Python. "
    "A program can read the stored value later by referring to the variable name."
)
QUESTION_JSON = json.dumps({
    "question": "What stores a value under a name?",
    "options": ["A variable", "A loop", "A comment", "A module"],
    "correct_answer": "A variable",
    "explanation": "A variable stores a value under a name.",
    "supporting_quote": "A variable stores a value under a name.",
})


class LearnerProfilingCoverageTests(unittest.TestCase):
    def test_all_a_answers_return_active_side_profile(self):
        profile = ILSProfiler.calculate_profile([0] * 44)
        self.assertEqual((profile.ar, profile.si, profile.vv, profile.sg), (-11, -11, -11, -11))
        self.assertEqual(profile.get_profile_string(), PROFILE_A)

    def test_incomplete_answer_list_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Expected 44 answers, got 43"):
            ILSProfiler.calculate_profile([0] * 43)


class KnowledgeGraphCoverageTests(unittest.TestCase):
    def test_python_prerequisites_are_returned(self):
        graph = KnowledgeGraph("Python Programming")
        self.assertEqual(graph.get_prerequisites("Loops"), ["Conditionals"])
        self.assertEqual(set(graph.get_all_prerequisites("Loops")), {"Variables", "Conditionals"})

    def test_learning_path_orders_prerequisites_before_target(self):
        graph = KnowledgeGraph("Python Programming")
        self.assertEqual(graph.get_learning_path("Loops"), ["Variables", "Conditionals", "Loops"])

    def test_unknown_concept_lookup_raises_networkx_error(self):
        graph = KnowledgeGraph("Python Programming")
        with self.assertRaises(nx.NetworkXError):
            graph.get_prerequisites("Not a concept")


class RAGPipelineCoverageTests(unittest.TestCase):
    def test_retrieves_matching_user_material_with_source_metadata(self):
        rag = RAGPipeline()
        rag.add_source_text("Variables", SOURCE, source="learner notes")
        results = rag.retrieve_context("variable assignment stored value", topic="Variables")
        self.assertEqual(len(results), 1)
        self.assertIn("A variable stores a value", results[0]["content"])
        self.assertEqual(results[0]["source"], "learner notes")

    def test_unrelated_query_returns_no_context(self):
        rag = RAGPipeline()
        rag.add_source_text("Variables", SOURCE, source="learner notes")
        self.assertEqual(rag.retrieve_context("quantum astrophysics", topic="Variables"), [])


class RLAgentCoverageTests(unittest.TestCase):
    def test_active_sensing_profile_prefers_project_method_without_exploration(self):
        selector = StyleSelector()
        with patch("rl_agent.random.random", return_value=1.0):
            selected = selector.select_style_for_learner(PROFILE_A, "Variables")
        self.assertEqual(selector.get_compatibility_scores(PROFILE_A), {"Lecture": 1 / 3, "Project Method": 1.0})
        self.assertEqual(selected, "Project Method")

    def test_feedback_updates_selected_style_statistics(self):
        selector = StyleSelector()
        with patch("rl_agent.random.random", return_value=1.0):
            selector.select_style_for_learner(PROFILE_A, "Variables")
        selector.record_session_feedback("Project Method", 0.8, 30, 1, 5)
        stats = selector.bandit.get_style_statistics()["Project Method"]
        self.assertEqual(stats["total_pulls"], 1)
        self.assertGreater(stats["average_reward"], 0)
        self.assertGreaterEqual(stats["confidence_score"], stats["average_reward"])

    def test_malformed_profile_compatibility_scores_stay_in_documented_range(self):
        scores = StyleSelector().get_compatibility_scores("Active-Active-Active-Active")
        self.assertTrue(all(0.0 <= score <= 1.0 for score in scores.values()), scores)


class FeedbackLoopCoverageTests(unittest.TestCase):
    def test_low_score_and_dissatisfaction_recommend_adaptation(self):
        engine = AdaptationEngine()
        result = engine.process_feedback(
            LearningFeedback(quiz_score=0.4, time_on_task=5, re_reads=4, satisfaction_rating=2),
            "Lecture", "Variables",
        )
        self.assertEqual(result["difficulty_adjustment"], "decrease")
        self.assertEqual(result["pacing_adjustment"], "slower")
        self.assertEqual(result["next_style"], "Project Method")
        self.assertIn("Review prerequisites", result["content_adjustments"])

    def test_empty_health_report_is_no_data(self):
        self.assertEqual(ContinuousImprovementEngine().get_system_health(), {"status": "no_data"})


class ContentGeneratorCoverageTests(unittest.TestCase):
    def test_local_model_disabled_uses_source_grounded_lecture_fallback(self):
        generator = ContentGenerator(use_local_llm=False)
        result = generator.generate_lesson("Python", "Variables", "Lecture", PROFILE_A, SOURCE)
        self.assertEqual(result["style"], "Lecture")
        self.assertIn("A variable stores a value under a name", result["lesson"])
        self.assertIn("local language model is unavailable", result["lesson"])

    def test_empty_source_is_explicit_in_fallback(self):
        generator = ContentGenerator(use_local_llm=False)
        result = generator.generate_lesson("Python", "Variables", "Lecture", "", "")
        self.assertIn("No source material was provided.", result["lesson"])


class GenerationJobsCoverageTests(unittest.TestCase):
    def test_fingerprint_normalizes_learner_and_topic(self):
        self.assertEqual(job_fingerprint_key(None, " Arrays ", "abc"), ("anonymous", "arrays", "abc"))

    def test_duplicate_active_job_is_not_enqueued_twice(self):
        entered = threading.Event()
        release = threading.Event()
        completed = threading.Event()
        calls = []

        def handler(kind, job_id):
            calls.append((kind, job_id))
            entered.set()
            release.wait(2)
            completed.set()

        jobs = BackgroundGenerationQueue(handler)
        try:
            self.assertTrue(jobs.enqueue("quiz", "job-1"))
            self.assertTrue(entered.wait(2), "background handler did not start")
            self.assertFalse(jobs.enqueue("quiz", "job-1"))
        finally:
            release.set()
        self.assertTrue(completed.wait(2), "background handler did not finish")
        self.assertEqual(calls, [("quiz", "job-1")])


class IsolatedMainApiTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=self.engine)
        self.factory = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.old_factory = main.SessionLocal
        self.old_jobs = main.generation_jobs
        self.old_rag = main.rag_pipeline
        self.old_quiz_generator = main.quiz_generator
        self.old_graphs = dict(main.knowledge_graphs)
        self.old_trackers = dict(main.mastery_trackers)
        main.SessionLocal = self.factory
        main.generation_jobs = _NoopJobs()
        main.rag_pipeline = RAGPipeline()
        main.quiz_generator = QuizGenerator()
        main.quiz_generator.material_llm.generate = Mock(return_value=QUESTION_JSON)
        main.knowledge_graphs.clear()
        main.mastery_trackers.clear()
        self.warmup_patch = patch("main.LLMService.warmup", return_value=False)
        self.warmup_patch.start()
        self.style_patch = patch.object(main.style_selector, "select_style_for_learner", return_value="Lecture")
        self.style_patch.start()
        self.client = _AsgiApiClient(main.app)

    def tearDown(self):
        self.style_patch.stop()
        self.warmup_patch.stop()
        main.SessionLocal = self.old_factory
        main.generation_jobs = self.old_jobs
        main.rag_pipeline = self.old_rag
        main.quiz_generator = self.old_quiz_generator
        main.knowledge_graphs.clear()
        main.knowledge_graphs.update(self.old_graphs)
        main.mastery_trackers.clear()
        main.mastery_trackers.update(self.old_trackers)
        self.engine.dispose()

    def create_learner_and_profile(self):
        user = self.client.post("/api/users/test", json={"name": "Integration Learner"})
        self.assertEqual(user.status_code, 200)
        user_id = user.json()["user_id"]
        profile = self.client.post("/api/ils/profile", json={"answers": [0] * 44, "user_id": user_id})
        self.assertEqual(profile.status_code, 200)
        return user_id, profile.json()

    def generate_lesson(self, user_id, topic="Variables"):
        with patch("main.generate_interactive_lesson_turn", return_value="A variable stores a value under a name. [S1]?"), patch(
            "main.generate_style_specific_lesson", return_value="A variable stores a value under a name. [S1]",
        ):
            return self.client.post("/api/lesson/generate", json={
                "topic": topic, "style": "Lecture", "profile": PROFILE_A,
                "source_text": SOURCE, "user_id": user_id,
            })

    def generate_ready_quiz(self, user_id, lesson_id, topic="Variables"):
        queued = self.client.post("/api/quiz/generate", json={
            "lesson": "ignored", "topic": topic, "concept": topic,
            "subject": "Python Programming", "profile": PROFILE_A,
            "teaching_style": "Lecture", "count": 1, "user_id": user_id,
            "lesson_id": lesson_id,
        })
        self.assertEqual(queued.status_code, 200)
        quiz_id = queued.json()["quiz_id"]
        main._generate_quiz_job(quiz_id)
        ready = self.client.get(f"/api/quiz/{quiz_id}")
        self.assertEqual(ready.status_code, 200)
        self.assertEqual(ready.json()["status"], "ready")
        return quiz_id, ready.json()

    def test_health_and_user_creation_use_isolated_sqlite_schema(self):
        health = self.client.get("/api/health")
        user = self.client.post("/api/users/test", json={"name": "Temp DB Learner"})
        self.assertEqual(health.json()["status"], "ok")
        self.assertEqual(user.status_code, 200)
        self.assertEqual(user.json()["name"], "Temp DB Learner")
        self.assertFalse(user.json()["existing"])

    def test_invalid_ils_payload_returns_400(self):
        response = self.client.post("/api/ils/profile", json={"answers": [0] * 43})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Expected 44 answers using 0=A and 1=B")

    def test_ils_to_topic_style_and_lesson_integration(self):
        user_id, profile = self.create_learner_and_profile()
        topic = self.client.post("/api/topic/select", json={"subject": "Python Programming", "user_id": user_id})
        self.assertEqual(topic.status_code, 200)
        selected = topic.json()["topic"]
        style = self.client.post("/api/style/select", json={"profile": profile["profile"], "topic": selected})
        self.assertEqual(style.status_code, 200)
        self.assertEqual(style.json()["style"], "Lecture")
        lesson = self.generate_lesson(user_id, selected)
        self.assertEqual(lesson.status_code, 200)
        self.assertEqual(lesson.json()["topic"], selected)
        self.assertGreaterEqual(lesson.json()["retrieved_chunks"], 1)

    def test_material_to_quiz_to_feedback_updates_mastery(self):
        user_id, _ = self.create_learner_and_profile()
        lesson = self.generate_lesson(user_id)
        self.assertEqual(lesson.status_code, 200)
        quiz_id, ready = self.generate_ready_quiz(user_id, lesson.json()["lesson_id"])
        feedback = self.client.post("/api/feedback", json={
            "profile": PROFILE_A, "style": "Lecture", "topic": "Variables",
            "quiz_score": 0, "time_on_task": 20, "re_reads": 0,
            "satisfaction_rating": 4, "quiz_id": quiz_id, "answers": {"1": 0},
            "user_id": user_id,
        })
        self.assertEqual(feedback.status_code, 200)
        result = feedback.json()
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["quiz_score"], 1.0)
        self.assertEqual(result["mastery"], 1.0)
        with self.factory() as db:
            node = db.query(ConceptNode).filter_by(topic_name="Python Programming", concept_name="Variables").one()
            mastery = db.query(ConceptMastery).filter_by(user_id=user_id, concept_id=node.id).one()
            self.assertEqual(mastery.correct_attempts, 1)

    def test_system_api_flow_profile_lesson_quiz_and_feedback(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        user_id, profile = self.create_learner_and_profile()
        topic_response = self.client.post("/api/topic/select", json={"subject": "Python Programming", "user_id": user_id})
        self.assertEqual(topic_response.status_code, 200)
        topic = topic_response.json()["topic"]
        style = self.client.post("/api/style/select", json={"profile": profile["profile"], "topic": topic})
        self.assertEqual(style.status_code, 200)
        lesson = self.generate_lesson(user_id, topic)
        self.assertEqual(lesson.status_code, 200)
        quiz_id, _ = self.generate_ready_quiz(user_id, lesson.json()["lesson_id"], topic)
        feedback = self.client.post("/api/feedback", json={
            "profile": profile["profile"], "style": "Lecture", "topic": topic,
            "quiz_score": 0, "time_on_task": 20, "re_reads": 0,
            "satisfaction_rating": 4, "quiz_id": quiz_id, "answers": {"1": 0},
            "user_id": user_id,
        })
        self.assertEqual(feedback.status_code, 200)
        self.assertEqual(feedback.json()["mastery"], 1.0)


class _NoopJobs:
    def enqueue(self, *_args):
        return True

    def cancel(self, *_args):
        return None


class _AsgiResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        return json.loads(self._body.decode("utf-8"))


class _AsgiApiClient:
    """Small synchronous ASGI harness; exercises FastAPI routes without TestClient/httpx."""

    def __init__(self, app):
        self.app = app

    def get(self, path):
        return self._request("GET", path, None)

    def post(self, path, json=None):
        return self._request("POST", path, json)

    def _request(self, method, path, payload):
        request_body = b"" if payload is None else json_module_dumps(payload)
        messages = [{"type": "http.request", "body": request_body, "more_body": False}]
        response_messages = []

        async def receive():
            if messages:
                return messages.pop(0)
            return {"type": "http.disconnect"}

        async def send(message):
            response_messages.append(message)

        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1", "method": method, "scheme": "http",
            "path": path, "raw_path": path.encode("utf-8"), "query_string": b"",
            "root_path": "", "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 12345), "server": ("testserver", 80),
        }
        asyncio.run(self.app(scope, receive, send))
        start = next(message for message in response_messages if message["type"] == "http.response.start")
        body = b"".join(message.get("body", b"") for message in response_messages if message["type"] == "http.response.body")
        return _AsgiResponse(start["status"], body)


def json_module_dumps(payload):
    return json.dumps(payload).encode("utf-8")


if __name__ == "__main__":
    unittest.main(verbosity=2)
