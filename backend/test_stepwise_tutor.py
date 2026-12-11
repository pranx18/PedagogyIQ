"""Acceptance tests for the persisted four-step tutor flow."""

import unittest
from unittest.mock import Mock, patch

import requests
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import main
from models import Base, StepwiseTutorSession
from tutor_state_machine import classify_reply_rules


SOURCE = (
    "A variable is created when you first assign a value to it. "
    "Python does not require you to declare a variable before assigning a value. "
    "A variable can be assigned a different kind of value later."
)


class StepwiseTutorAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=self.engine)
        self.factory = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.old_session_factory = main.SessionLocal
        self.old_rag_pipeline = main.rag_pipeline
        self.old_generation_jobs = main.generation_jobs
        main.SessionLocal = self.factory
        main.rag_pipeline = main.RAGPipeline()
        main.generation_jobs = type("TestJobs", (), {"enqueue": lambda *_: True, "cancel": lambda *_: None})()
        self.generated = []

        def generate(**kwargs):
            self.generated.append(kwargs)
            return f"Step {kwargs['step']} {kwargs['mode']} explanation. [S1]"

        self.generator_patch = patch("main.generate_stepwise_tutor_reply", side_effect=generate)
        self.generator_patch.start()

    def tearDown(self):
        self.generator_patch.stop()
        main.SessionLocal = self.old_session_factory
        main.rag_pipeline = self.old_rag_pipeline
        main.generation_jobs = self.old_generation_jobs
        self.engine.dispose()

    def start(self):
        return main.stepwise_tutor_message(main.StepwiseTutorMessageRequest(
            learner_id=None, topic="Variables", style="Lecture", message="", source_text=SOURCE,
            profile="Active-Sensing-Visual-Sequential",
            fs_profile={"AR": 0.5, "SI": 0.8, "VV": 0.4, "SG": 0.5},
        ))

    def send(self, state, message):
        return main.stepwise_tutor_message(main.StepwiseTutorMessageRequest(
            session_id=state["session_id"], lesson_id=state["lesson_id"], learner_id=None,
            topic="Variables", style="Lecture", message=message,
        ))

    def test_happy_path_advances_in_order_and_finishes(self):
        state = self.start()
        self.assertEqual(state["current_step"], 1)
        state = self.send(state, "I know variables can store values.")
        self.assertEqual(state["current_step"], 2)
        self.assertEqual(self.generated[-1]["mode"], "step1_to_step2")
        state = self.send(state, "Yes, that makes sense.")
        self.assertEqual(state["current_step"], 3)
        state = self.send(state, "A variable named age can be assigned 20.")
        self.assertEqual(state["current_step"], 4)
        self.assertEqual(self.generated[-1]["learner_example"], "A variable named age can be assigned 20.")
        state = self.send(state, "Yes, that made sense.")
        self.assertTrue(state["finished"])
        self.assertEqual(state["current_step"], 4)
        self.assertEqual(state["status"], "completed")

    def test_no_at_step_one_skips_evaluation_and_goes_to_step_two(self):
        state = self.start()
        state = self.send(state, "No, I don't know yet.")
        self.assertEqual(state["current_step"], 2)
        self.assertEqual(self.generated[-1]["mode"], "initial")
        self.assertEqual(self.generated[-1]["learner_message"], "")

    def test_confusion_at_step_two_reexplains_without_advancing(self):
        state = self.send(self.start(), "I already know assignment creates the variable.")
        self.assertEqual(state["current_step"], 2)
        state = self.send(state, "I didn't understand.")
        self.assertEqual(state["current_step"], 2)
        self.assertEqual(state["retry_count"], 1)
        self.assertEqual(self.generated[-1]["mode"], "reexplain")
        self.assertTrue(self.generated[-1]["previous_explanation"])

    def test_step_two_question_is_answered_without_advancing(self):
        state = self.send(self.start(), "I don't know anything please explain")
        self.assertEqual(state["current_step"], 2)
        state = self.send(state, "So an array is like a list?")
        self.assertEqual(state["current_step"], 2)
        self.assertEqual(self.generated[-1]["mode"], "respond_and_check")
        self.assertEqual(self.generated[-1]["learner_message"], "So an array is like a list?")
        state = self.send(state, "Yes, that makes sense.")
        self.assertEqual(state["current_step"], 3)

    def test_step_three_question_is_answered_without_advancing(self):
        state = self.send(self.start(), "I don't know")
        state = self.send(state, "Yes, that makes sense.")
        self.assertEqual(state["current_step"], 3)
        state = self.send(state, "What does position mean?")
        self.assertEqual(state["current_step"], 3)
        self.assertEqual(self.generated[-1]["mode"], "respond_and_check")

    def test_three_reexplanations_offer_continue_or_go_back(self):
        state = self.send(self.start(), "I know that assignment gives a variable its value.")
        for expected_retry in range(1, 4):
            state = self.send(state, "I still don't understand; explain again.")
            self.assertEqual(state["current_step"], 2)
            self.assertEqual(state["retry_count"], expected_retry)
        self.assertTrue(state["awaiting_choice"])
        self.assertIn("continue", state["reply"].lower())
        state = self.send(state, "continue")
        self.assertEqual(state["current_step"], 3)
        self.assertFalse(state["awaiting_choice"])

    def test_step_three_cant_example_gets_hint_and_stays_on_step(self):
        state = self.send(self.start(), "Variables can be assigned values.")
        state = self.send(state, "Yes, I understand.")
        self.assertEqual(state["current_step"], 3)
        state = self.send(state, "I can't think of one.")
        self.assertEqual(state["current_step"], 3)
        self.assertEqual(state["retry_count"], 1)
        self.assertEqual(self.generated[-1]["mode"], "hint_example")

    def test_step_three_discards_a_model_example_and_prompts_the_learner(self):
        state = self.send(self.start(), "I know variables are assigned values.")
        state = self.send(state, "Yes, that is clear.")
        with patch("main.generate_stepwise_tutor_reply", return_value=(
            'For example, write `name = "Alice"` to create a variable.'
        )):
            state = self.send(state, "I can't think of one.")
        self.assertEqual(state["current_step"], 3)
        self.assertIn("your own example", state["reply"].lower())
        self.assertNotIn("Alice", state["reply"])

    def test_reload_reads_step_retry_counts_and_history_from_sqlite(self):
        state = self.send(self.start(), "Variables are names assigned to values.")
        state = self.send(state, "I didn't get it.")
        resumed = main.get_stepwise_tutor_session(state["session_id"])
        self.assertEqual(resumed["current_step"], 2)
        self.assertEqual(resumed["retry_count"], 1)
        self.assertEqual(resumed["messages"], state["messages"])

    def test_reload_repairs_legacy_material_dump_and_preserves_step_and_learner_reply(self):
        state = self.start()
        db = self.factory()
        session = db.get(StepwiseTutorSession, state["session_id"])
        session.current_step = 2
        session.messages = [
            {"role": "assistant", "content": "What do you already understand about Arrays?", "step": 1},
            {"role": "user", "content": "I don't know anything", "step": 1},
            {"role": "assistant", "content": "Your study material says: broken copied notes. Which part would you like to explain in your own words?", "step": 2},
        ]
        db.commit()
        db.close()

        resumed = main.get_stepwise_tutor_session(state["session_id"])
        self.assertEqual(resumed["current_step"], 2)
        self.assertEqual(resumed["messages"][1]["content"], "I don't know anything")
        self.assertNotIn("Your study material says", resumed["messages"][2]["content"])
        self.assertIn("```python", resumed["messages"][2]["content"])

    def test_ollama_failure_uses_content_generator_template_without_500(self):
        with patch("main.generate_stepwise_tutor_reply", side_effect=requests.Timeout("Ollama timed out")):
            state = self.start()
        self.assertEqual(state["current_step"], 1)
        self.assertIn("what do you already understand", state["reply"].lower())
        self.assertEqual(state["status"], "active")

    def test_step_one_enforces_prior_understanding_question(self):
        with patch("main.generate_stepwise_tutor_reply", return_value="Can you give an example of Variables?"):
            state = self.start()
        self.assertIn("what do you already understand", state["reply"].lower())

    def test_classifier_covers_common_yes_no_confusion_and_example_phrases(self):
        self.assertEqual(classify_reply_rules("nope"), "no")
        self.assertEqual(classify_reply_rules("not sure"), "no")
        self.assertEqual(classify_reply_rules("I don't know"), "no")
        self.assertEqual(classify_reply_rules("I didn't get it"), "confused")
        self.assertEqual(classify_reply_rules("I'm confused"), "confused")
        self.assertEqual(classify_reply_rules("yes, I understand"), "yes")
        self.assertEqual(classify_reply_rules("I can't think of one"), "cannot_example")


if __name__ == "__main__":
    unittest.main(verbosity=2)
