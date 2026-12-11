"""Credential-safe tests for Gemini dry-run and failure handling."""

import logging
import os
import tempfile
import unittest
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import Mock, patch

import requests
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import llm_service
import main
from llm_service import GeminiProvider, OllamaProvider
from models import Base, DocumentChunk, User
from quiz_generator import QuizGenerator


class QuietJobs:
    def enqueue(self, *_): return True
    def cancel(self, *_): return None


def fake_key():
    # Deliberately constructed at runtime so no credential-shaped literal is committed.
    return "AIza" + "TestValueOnly_not_a_real_credential_0123456789"


@contextmanager
def isolated_provider_environment(values):
    """Set test-only values without ever copying/reading a pre-existing key."""
    old_nonsecret = {name: os.environ.get(name) for name in values if name != "GEMINI_API_KEY"}
    for name, value in values.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    try:
        yield
    finally:
        os.environ.pop("GEMINI_API_KEY", None)
        for name, value in old_nonsecret.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class GeminiProviderTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.old_factory = main.SessionLocal
        self.old_jobs = main.generation_jobs
        self.old_generator = main.quiz_generator
        main.SessionLocal = self.factory
        main.generation_jobs = QuietJobs()
        main.quiz_generator = QuizGenerator()
        with self.factory() as db:
            db.add(User(id=41, email="gemini-test@example.test", name="Private test"))
            db.add(DocumentChunk(
                learner_id=41, material_id="private-material", is_user_supplied=True,
                topic_name="Variables", source_name="sample notes", chunk_index=0,
                chunk_text="A variable stores a value under a name. Python creates a variable when a value is first assigned.",
            ))
            db.commit()

    def tearDown(self):
        main.SessionLocal = self.old_factory
        main.generation_jobs = self.old_jobs
        main.quiz_generator = self.old_generator
        self.engine.dispose()

    def test_dry_run_logs_prompt_without_credentials_and_uses_ollama_fallback(self):
        secret = fake_key()
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "dryrun_prompts.log"
            messages = [
                {"role": "system", "content": "Use only supplied study material."},
                {"role": "user", "content": f"GIVEN TEXT:\nA variable stores a value. Accidental token {secret}"},
            ]
            with patch.object(llm_service, "DRY_RUN_PROMPT_PATH", log_path), \
                 isolated_provider_environment({"LLM_DRY_RUN": "1", "GEMINI_API_KEY": secret}), \
                 patch("llm_service.requests.post", side_effect=AssertionError("Gemini network must not be called")) as post, \
                 patch.object(OllamaProvider, "generate_chat", return_value="normal local fallback") as fallback:
                result = GeminiProvider().generate_chat("gemini-test-model", messages, task_name="quiz", timeout=2)

            record = log_path.read_text(encoding="utf-8")
            self.assertEqual(result, "normal local fallback")
            post.assert_not_called()
            fallback.assert_called_once()
            self.assertIn("Use only supplied study material", record)
            self.assertIn("A variable stores a value", record)
            self.assertFalse(secret in record, "Credential-like material leaked to dry-run log")
            self.assertNotIn("x-goog-api-key", record)
            self.assertNotIn("Authorization", record)
            self.assertNotIn("?key=", record)

    def test_auto_without_key_uses_ollama_without_network_call(self):
        with isolated_provider_environment({
            "LLM_PROVIDER_QUIZ": "auto", "LLM_MODEL_QUIZ": None, "GEMINI_API_KEY": None,
        }), patch("llm_service.requests.post", side_effect=AssertionError("No HTTP request expected")) as post, \
             patch.object(OllamaProvider, "generate", return_value="ollama quiz result") as ollama:
            model, provider = llm_service.task_config("quiz")
            result = llm_service.LLMService(task="quiz").generate("sample quiz prompt")

        self.assertEqual((model, provider), (llm_service.DEFAULT_MODEL, "ollama"))
        self.assertEqual(result, "ollama quiz result")
        post.assert_not_called()
        ollama.assert_called_once()

    def test_auto_with_key_uses_gemini(self):
        secret = fake_key()
        response = Mock()
        response.json.return_value = {"candidates": [{"content": {"parts": [{"text": "gemini quiz result"}]}}]}
        with isolated_provider_environment({
            "LLM_PROVIDER_QUIZ": "auto", "LLM_MODEL_QUIZ": None, "GEMINI_API_KEY": secret,
        }), patch("llm_service.requests.post", return_value=response) as post, \
             patch.object(OllamaProvider, "generate", side_effect=AssertionError("Ollama should not be used")), \
             self.assertLogs("uvicorn.error", level="INFO") as provider_logs:
            model, provider = llm_service.task_config("quiz")
            result = llm_service.LLMService(task="quiz").generate("sample quiz prompt")

        self.assertEqual((model, provider), (llm_service.DEFAULT_GEMINI_QUIZ_MODEL, "gemini"))
        self.assertEqual(result, "gemini quiz result")
        post.assert_called_once()
        self.assertTrue(any("Quiz generation provider used: gemini" in line for line in provider_logs.output))

    def test_gemini_error_falls_back_to_ollama(self):
        secret = fake_key()
        with isolated_provider_environment({
            "LLM_PROVIDER_QUIZ": "gemini", "LLM_MODEL_QUIZ": "gemini-test-model", "GEMINI_API_KEY": secret,
        }), patch("llm_service.requests.post", side_effect=requests.Timeout("private timeout")) as post, \
             patch.object(OllamaProvider, "generate", return_value="ollama fallback result") as ollama:
            providers = []
            result = llm_service.LLMService(task="quiz").generate(
                "sample quiz prompt", provider_callback=providers.append,
            )

        self.assertEqual(result, "ollama fallback result")
        self.assertEqual(providers, ["gemini", "ollama"])
        post.assert_called_once()
        ollama.assert_called_once()

    def test_forced_ollama_ignores_available_key(self):
        secret = fake_key()
        with isolated_provider_environment({
            "LLM_PROVIDER_QUIZ": "ollama", "LLM_MODEL_QUIZ": None, "GEMINI_API_KEY": secret,
        }), patch("llm_service.requests.post", side_effect=AssertionError("Gemini must not be called")) as post, \
             patch.object(OllamaProvider, "generate", return_value="forced ollama result") as ollama:
            model, provider = llm_service.task_config("quiz")
            result = llm_service.LLMService(task="quiz").generate("sample quiz prompt")

        self.assertEqual((model, provider), (llm_service.DEFAULT_MODEL, "ollama"))
        self.assertEqual(result, "forced ollama result")
        post.assert_not_called()
        ollama.assert_called_once()

    def test_forced_gemini_error_redacts_logs_errors_and_quiz_api_response(self):
        secret = fake_key()
        noisy_error = requests.Timeout(f"timeout URL ?key={secret}; x-goog-api-key: {secret}; Authorization: Bearer {secret}")
        with isolated_provider_environment({
            "LLM_DRY_RUN": "0", "LLM_PROVIDER_QUIZ": "gemini",
            "LLM_MODEL_QUIZ": "gemini-test-model", "GEMINI_API_KEY": secret,
        }), \
             patch("llm_service.requests.post", side_effect=noisy_error) as post, \
         patch.object(OllamaProvider, "generate_chat", return_value="safe local fallback"), \
             self.assertLogs(level="WARNING") as captured:
            fallback_reply = GeminiProvider().generate_chat(
                "gemini-test-model", [{"role": "user", "content": "test"}], task_name="quiz"
            )
            self.assertEqual(fallback_reply, "safe local fallback")

            started = main.schedule_material_quiz(main.QuizGenerateRequest(
                topic="Variables", concept="Variables", subject="Python Programming", count=1,
                user_id=41, teaching_style="Lecture",
            ))
            main._generate_quiz_job(started["quiz_id"])
            response = main.get_generated_quiz(started["quiz_id"], user_id=41)

        post.assert_called()
        emitted = "\n".join(captured.output)
        api_text = str(response)
        self.assertFalse(secret in emitted, "Credential leaked to application logs")
        self.assertFalse(secret in api_text, "Credential leaked to quiz API response")
        for forbidden in ("x-goog-api-key", "Authorization", "?key="):
            self.assertNotIn(forbidden, emitted)
            self.assertNotIn(forbidden, api_text)
        self.assertEqual(response["status"], "ready")
        self.assertEqual(response["generation_mode"], "rule_fallback")


if __name__ == "__main__":
    unittest.main(verbosity=2)
