"""Fast deterministic tests for Project Method coding practice."""

import json
import io
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import main
from coding_practice import (
    SandboxUnavailable, _REFERENCE_CASE_RUNNER, _json_object, _normalize_generated_case,
    _validate_cases, generate_concept_guide, generate_questions, run_test_cases,
)
from models import Base, ConceptMastery, ConceptNode, User


def question():
    return {
        "id": "q1", "title": "Double a value", "problem_statement": "Return twice n.",
        "requirements": ["Write double_value(n)."], "function_name": "double_value",
        "input_format": "A JSON integer", "output_format": "The doubled integer",
        "sample_input": "2", "expected_output": "4", "constraints": [],
        "difficulty": "easy", "concept_tag": "functions", "starter_code": "def double_value(n):\n    return n * 2\n",
        "hints": ["Use multiplication.", "Multiply n by 2.", "Return n * 2."],
        "public_tests": [{"input": "2", "expected_output": "4"}, {"input": "3", "expected_output": "6"}],
        "hidden_tests": [{"input": "4", "expected_output": "8"}, {"input": "0", "expected_output": "0"}],
    }


class CodingPracticeTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=self.engine)
        self.factory = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.old_factory = main.SessionLocal
        self.old_rag = main.rag_pipeline
        self.old_knowledge_graphs = main.knowledge_graphs
        self.old_mastery_trackers = main.mastery_trackers
        self.old_generation_jobs = main.generation_jobs
        main.SessionLocal = self.factory
        main.rag_pipeline = main.RAGPipeline()
        main.knowledge_graphs = {}
        main.mastery_trackers = {}
        main.generation_jobs = type("TestJobs", (), {"enqueue": lambda *_: True, "cancel": lambda *_: None})()

    def tearDown(self):
        main.SessionLocal = self.old_factory
        main.rag_pipeline = self.old_rag
        main.knowledge_graphs = self.old_knowledge_graphs
        main.mastery_trackers = self.old_mastery_trackers
        main.generation_jobs = self.old_generation_jobs
        self.engine.dispose()

    def test_question_json_and_test_case_validation(self):
        self.assertEqual(_json_object('{"questions": []}')['questions'], [])
        with self.assertRaises(ValueError):
            _validate_cases([{"input": "0"}], "hidden_tests")

    def test_execution_status_distinguishes_syntax_runtime_and_timeout(self):
        self.assertEqual(main._run_status({"results": [{"return_code": 1, "stderr": "SyntaxError: invalid syntax"}]})["status"], "Compilation Error")
        self.assertEqual(main._run_status({"results": [{"return_code": 1, "stderr": "ValueError"}]})["status"], "Runtime Error")
        self.assertEqual(main._run_status({"results": [{"return_code": None, "timeout": True}]})["status"], "Time Limit Exceeded")

    def test_docker_runner_fails_closed_and_applies_container_limits(self):
        with patch("coding_practice.shutil.which", return_value=None):
            with self.assertRaises(SandboxUnavailable):
                run_test_cases("def f(): return 1", [{"input": "[]", "expected_output": "1"}], "f")

        fake_process = Mock()
        fake_process.stdout = io.StringIO("2\n")
        fake_process.stderr = io.StringIO("")
        fake_process.wait.return_value = 0
        fake_process.poll.return_value = 0
        with patch("coding_practice.shutil.which", return_value="docker"), \
             patch("coding_practice.subprocess.Popen", return_value=fake_process) as runner, \
             patch("coding_practice.subprocess.run", return_value=Mock(returncode=0, stdout="", stderr="")):
            run_test_cases("def f(): return 2", [{"input": "[]", "expected_output": "2"}], "f")
        command = runner.call_args.args[0]
        for expected_flag in ("--network=none", "--read-only", "--memory=128m", "--cpus=0.50", "--pids-limit=32", "--cap-drop=ALL"):
            self.assertIn(expected_flag, command)
        self.assertNotIn("--mount", command)
        fake_process.stdin.write.assert_called_once_with("def f(): return 2")

    def test_infinite_loop_reference_is_killed_by_case_timeout(self):
        fake_process = Mock()
        fake_process.stdout = io.StringIO("")
        fake_process.stderr = io.StringIO("")
        fake_process.wait.side_effect = [__import__("subprocess").TimeoutExpired("docker", 10), 0]
        fake_process.poll.return_value = 0
        with patch("coding_practice.shutil.which", return_value="docker"), \
             patch("coding_practice.subprocess.Popen", return_value=fake_process), \
             patch("coding_practice.subprocess.run", return_value=Mock(returncode=0, stdout="", stderr="")):
            result = run_test_cases("def loop_forever(value):\n    while True:\n        pass\n", [{"input": "[0]", "expected_output": "null"}], "loop_forever", case_timeout=0.1)
        self.assertTrue(result["results"][0]["timeout"])
        fake_process.kill.assert_called_once()

    def test_question_generator_includes_source_profile_and_structured_tests(self):
        questions = [{"title": f"Exercise {index}"} for index in range(5)]
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"message": {"content": json.dumps({"questions": questions})}}
        with patch("coding_practice.requests.post", return_value=response) as post, \
             patch("coding_practice._validate_generated_question", side_effect=[{"title": f"Exercise {index}"} for index in range(5)]):
            result = generate_questions("Python", "Functions", "Active-Sensing-Visual-Sequential",
                                        {"AR": 0.8, "SI": 0.4, "VV": 0.9, "SG": 0.6},
                                        "[S1] Course notes: functions return values.")
        self.assertEqual(len(result), 5)
        prompt = post.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertIn("[S1] Course notes", prompt)
        self.assertIn("strongly Active", prompt)
        schema = post.call_args.kwargs["json"]["format"]
        self.assertIn("reference_solution", schema["properties"]["questions"]["items"]["required"])
        self.assertEqual(schema["properties"]["questions"]["items"]["properties"]["test_cases"]["maxItems"], 4)
        self.assertEqual(post.call_args.kwargs["json"]["model"], "qwen2.5:3b")
        self.assertEqual(post.call_args.kwargs["json"]["options"]["num_predict"], 4500)
        self.assertEqual(post.call_args.kwargs["json"]["options"]["num_ctx"], 6144)

    def test_generated_wrong_argument_count_case_is_dropped_with_case_detail(self):
        candidate = {
            "title": "Add two values", "problem_statement": "Return the sum.",
            "requirements": ["Write add_values(left, right)."], "function_name": "add_values",
            "parameters": ["left", "right"], "input_format": "Two numbers", "output_format": "One sum",
            "constraints": [], "concept_tag": "Arrays", "starter_code": "def add_values(left, right):\n    pass\n",
            "reference_solution": "def add_values(left, right):\n    return left + right\n",
            "hints": ["Use addition.", "Add the two inputs.", "Return left + right."],
            "test_cases": [
                {"args": [1, 2], "expected_output": "wrong"},
                {"args": [3], "expected_output": "wrong"},
                {"args": [4, 5], "expected_output": "wrong"},
            ],
        }
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"message": {"content": json.dumps({"questions": [candidate]})}}
        reference_results = {"results": [
            {"stdout": "3\n", "stderr": "", "return_code": 0},
            {"stdout": json.dumps({"__pedagogy_bind_error": "missing a required argument: 'right'", "signature": "(left, right)", "positional_count": 1, "required_positional_count": 2}), "stderr": "", "return_code": 0},
            {"stdout": "9\n", "stderr": "", "return_code": 0},
        ]}
        starter_results = {"results": [
            {"stdout": "null\n", "stderr": "", "return_code": 0},
            {"stdout": "null\n", "stderr": "", "return_code": 0},
        ]}
        with patch("coding_practice.requests.post", return_value=response), \
             patch("coding_practice.run_test_cases", side_effect=[reference_results, starter_results]) as run:
            generated = generate_questions("Python Programming", "Arrays", "Active-Sensing-Visual-Sequential", {}, "", count=1)
        self.assertEqual(len(generated[0]["public_tests"]), 2)
        self.assertEqual([case["expected_output"] for case in generated[0]["public_tests"]], ["3", "9"])
        self.assertEqual(run.call_args_list[0].kwargs["runner"], _REFERENCE_CASE_RUNNER)

    def test_malformed_model_starter_is_rebuilt_without_an_llm_retry(self):
        newline = chr(10)
        candidate = {
            "title": "Add two values", "problem_statement": "Return their sum.",
            "requirements": ["Write add_values(left, right)."], "function_name": "add_values",
            "parameters": ["left", "right"], "input_format": "Two numbers", "output_format": "Their sum",
            "constraints": [], "concept_tag": "Functions", "starter_code": "def add_values(left, right):" + newline + "pass",
            "reference_solution": "def add_values(left, right):" + newline + "    return left + right" + newline,
            "hints": ["Read both inputs.", "Add the values.", "Return their sum."],
            "test_cases": [{"args": [1, 2]}, {"args": [3, 4]}],
        }
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"message": {"content": json.dumps({"questions": [candidate]})}}
        results = [
            {"results": [
                {"stdout": "3" + newline, "stderr": "", "return_code": 0},
                {"stdout": "7" + newline, "stderr": "", "return_code": 0},
            ]},
            {"results": [
                {"stdout": "null" + newline, "stderr": "", "return_code": 0},
                {"stdout": "null" + newline, "stderr": "", "return_code": 0},
            ]},
        ]
        with patch("coding_practice.requests.post", return_value=response) as post, patch("coding_practice.run_test_cases", side_effect=results):
            generated = generate_questions("Python", "Functions", "Active-Sensing-Visual-Sequential", {}, "", count=1)
        post.assert_called_once()
        self.assertEqual(generated[0]["starter_code"], "def add_values(left, right):" + newline + "    pass" + newline)

    def test_single_list_argument_is_preserved_as_one_argument(self):
        case = _normalize_generated_case({"args": [[1, 2, 3]]}, ["values"], 1)
        self.assertEqual(json.loads(case["input"]), {"args": [[1, 2, 3]], "kwargs": {}})
        flattened = _normalize_generated_case({"args": [1, 2, 3]}, ["values"], 2)
        self.assertEqual(json.loads(flattened["input"]), {"args": [[1, 2, 3]], "kwargs": {}})

    def test_retry_prompt_includes_the_exact_case_binding_error(self):
        invalid = {
            "title": "Add values", "problem_statement": "Return their sum.",
            "requirements": ["Write add_values(left, right)."], "function_name": "add_values",
            "parameters": ["left", "right"], "input_format": "Two numbers", "output_format": "One number",
            "constraints": [], "concept_tag": "Arrays", "starter_code": "def add_values(left, right):\n    pass\n",
            "reference_solution": "def add_values(left, right):\n    return left + right\n",
            "hints": ["Use addition.", "Add both numbers.", "Return the sum."], "test_cases": [{"args": [2]}],
        }
        valid = {**invalid, "test_cases": [{"args": [2, 3]}, {"args": [5, 7]}]}
        responses = []
        for item in (invalid, valid):
            response = Mock()
            response.raise_for_status.return_value = None
            response.json.return_value = {"message": {"content": json.dumps({"questions": [item]})}}
            responses.append(response)
        bind_failure = {"stdout": json.dumps({"__pedagogy_bind_error": "missing a required argument: 'right'", "signature": "(left, right)", "positional_count": 1, "required_positional_count": 2}), "stderr": "", "return_code": 0}
        with patch("coding_practice.requests.post", side_effect=responses) as post, \
             patch("coding_practice.run_test_cases", side_effect=[
                 {"results": [bind_failure]},
                 {"results": [{"stdout": "5\n", "stderr": "", "return_code": 0}, {"stdout": "12\n", "stderr": "", "return_code": 0}]},
                 {"results": [{"stdout": "null\n", "stderr": "", "return_code": 0}, {"stdout": "null\n", "stderr": "", "return_code": 0}]},
             ]):
            result = generate_questions("Python Programming", "Arrays", "Active-Sensing-Visual-Sequential", {}, "", count=1)
        retry_prompt = post.call_args_list[1].kwargs["json"]["messages"][1]["content"]
        self.assertIn("test case 1 passes 1 positional argument(s), but function add_values takes 2", retry_prompt)
        self.assertEqual(result[0]["public_tests"][0]["expected_output"], "5")

    def test_expected_output_is_derived_from_reference_execution(self):
        candidate = {
            "title": "Sum values", "problem_statement": "Return the sum of the list.",
            "requirements": ["Write sum_values(values)."], "function_name": "sum_values",
            "parameters": ["values"], "input_format": "One list", "output_format": "One number",
            "constraints": [], "concept_tag": "Arrays", "starter_code": "def sum_values(values):\n    pass\n",
            "reference_solution": "def sum_values(values):\n    return sum(values)\n",
            "hints": ["Look at every item.", "Add them.", "Return their total."],
            "test_cases": [{"args": [[1, 2, 3]], "expected_output": "999"}, {"args": [[4, 5]], "expected_output": "-1"}],
        }
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"message": {"content": json.dumps({"questions": [candidate]})}}
        with patch("coding_practice.requests.post", return_value=response), \
             patch("coding_practice.run_test_cases", side_effect=[
                 {"results": [{"stdout": "6\n", "stderr": "", "return_code": 0}, {"stdout": "9\n", "stderr": "", "return_code": 0}]},
                 {"results": [{"stdout": "null\n", "stderr": "", "return_code": 0}, {"stdout": "null\n", "stderr": "", "return_code": 0}]},
             ]):
            generated = generate_questions("Python Programming", "Arrays", "Active-Sensing-Visual-Sequential", {}, "", count=1)
        self.assertEqual(generated[0]["public_tests"][0]["expected_output"], "6")
        self.assertEqual(generated[0]["public_tests"][1]["expected_output"], "9")

    def test_three_model_failures_return_curated_arrays_bank(self):
        with patch("coding_practice.requests.post", side_effect=__import__("requests").ConnectionError("offline")) as post:
            questions = generate_questions("Python Programming", "Arrays", "Active-Sensing-Visual-Sequential", {}, "", count=5)
        self.assertEqual(post.call_count, 3)
        self.assertEqual(len(questions), 5)
        self.assertTrue(all(item["generation_source"] == "curated_fallback" for item in questions))
        self.assertEqual(len(questions[0]["public_tests"]), 2)

    def test_variables_generator_builds_concept_matched_exercises(self):
        result = generate_questions("Python", "Variables", "Reflective-Intuitive-Verbal-Global", {}, "")
        self.assertEqual(len(result), 5)
        self.assertEqual([item["difficulty"] for item in result], ["easy", "easy", "medium", "medium", "challenging"])
        self.assertTrue(all(item["concept_tag"] == "Variables" for item in result))
        self.assertTrue(all(item["public_tests"] and item["hidden_tests"] for item in result))
        self.assertTrue(all("pass" in item["starter_code"] for item in result))

    def test_concept_guide_uses_profile_rag_and_keeps_example_distinct(self):
        guide = {
            "concept_introduction": "A variable gives a value a name.", "purpose": "Names make values reusable.",
            "example_code": 'city = "Oslo"\nprint(city)\n', "expected_output": "Oslo",
            "explanation_steps": ["Assign the string.", "Print reads the name."],
            "why_this_output": "print displays the string stored in city.",
        }
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"message": {"content": json.dumps(guide)}}
        challenge = question()
        with patch("coding_practice.requests.post", return_value=response) as post, \
             patch("coding_practice._execute_worked_example", return_value="Oslo"):
            result = generate_concept_guide("Python", "Variables", "Reflective-Verbal", {"VV": 0.8},
                                            "[S1] Notes about variable assignment.", challenge)
        self.assertEqual(result["expected_output"], "Oslo")
        prompt = post.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertIn("Reflective-Verbal", prompt)
        self.assertIn("[S1] Notes", prompt)
        self.assertIn("Double a value", prompt)

    def test_concept_guide_endpoint_caches_per_question(self):
        generated = [question() for _ in range(5)]
        with patch.object(main, "generate_coding_questions", return_value=generated):
            created = main.create_coding_practice_session(main.CodingSessionCreateRequest(
                subject="Python", topic="Variables", profile="Reflective-Verbal", source_text="Variable notes"
            ))
            main._generate_coding_job(created["session_id"])
        expected = {"concept_introduction": "Variables introduce named values."}
        with patch.object(main, "generate_concept_guide", return_value=expected) as generate:
            first = main.get_coding_concept_guide(created["session_id"], 0, main.CodingSessionActionRequest())
            second = main.get_coding_concept_guide(created["session_id"], 0, main.CodingSessionActionRequest())
        self.assertEqual(first["guide"], expected)
        self.assertEqual(second["guide"], expected)
        generate.assert_called_once()

    def test_variables_example_adds_display_and_uses_verified_stdout(self):
        guide = {
            "concept_introduction": "A variable names a value.", "purpose": "Names make values reusable.",
            "example_code": "first = 4\nsecond = 9\n", "expected_output": "first = 4\\nsecond = 9",
            "explanation_steps": ["Assign values.", "Read names."], "why_this_output": "The values are shown.",
        }
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"message": {"content": json.dumps(guide)}}
        with patch("coding_practice.requests.post", return_value=response), \
             patch("coding_practice._execute_worked_example", return_value="4\n9") as execute:
            result = generate_concept_guide("Python", "Variables", "Reflective", {}, "", question())
        self.assertIn("print(first)", result["example_code"])
        self.assertIn("print(second)", result["example_code"])
        self.assertEqual(result["expected_output"], "4\n9")
        execute.assert_called_once()

    def test_persisted_project_session_grading_hints_and_report(self):
        generated = [question() for _ in range(5)]
        with patch.object(main, "generate_coding_questions", return_value=generated) as generate:
            created = main.create_coding_practice_session(main.CodingSessionCreateRequest(
                subject="Python", topic="Functions", profile="Active-Sensing-Visual-Sequential",
                source_text="A function accepts inputs and returns a value.",
            ))
            main._generate_coding_job(created["session_id"])
            created = main.get_coding_practice_session(created["session_id"])
        self.assertEqual(generate.call_args.kwargs["count"], 4)
        self.assertEqual(len(created["questions"]), 5)
        self.assertNotIn("hidden_tests", created["questions"][0])
        session_id = created["session_id"]

        hint = main.request_coding_hint(session_id, 0, main.CodingHintRequest(source_code="def double_value(n): return n * 2"))
        self.assertEqual(hint["hint_level"], 1)

        result = {"elapsed_ms": 10, "results": [
            {"stdout": case["expected_output"] + "\n", "stderr": "", "return_code": 0}
            for case in generated[0]["public_tests"] + generated[0]["hidden_tests"]
        ]}
        with patch.object(main, "run_test_cases", return_value=result):
            submitted = main.submit_coding_solution(session_id, 0, main.CodingRunRequest(
                source_code="def double_value(n): return n * 2", elapsed_seconds=12,
            ))
        self.assertEqual(submitted["status"], "Accepted")
        self.assertEqual(submitted["hidden_results"], {"passed": 2, "total": 2})
        advanced = main.advance_coding_question(session_id, main.CodingSessionActionRequest())
        self.assertEqual(advanced["question_index"], 1)
        report = main.finish_coding_practice_session(session_id, main.CodingSessionActionRequest())
        self.assertEqual(report["report"]["questions_completed"], 1)
        self.assertEqual(report["report"]["test_case_success_rate"], 1.0)

    def test_project_completion_updates_persisted_learner_graph_mastery(self):
        with self.factory() as db:
            db.add(User(id=93, email="graph-project@example.invalid", name="Graph Project"))
            db.commit()
        generated = [question() for _ in range(5)]
        with patch.object(main, "generate_coding_questions", return_value=generated):
            created = main.create_coding_practice_session(main.CodingSessionCreateRequest(
                subject="Python Programming", topic="Functions", user_id=93,
            ))
            main._generate_coding_job(created["session_id"])
        accepted_result = {"elapsed_ms": 8, "results": [
            {"stdout": case["expected_output"] + "\n", "stderr": "", "return_code": 0}
            for case in generated[0]["public_tests"] + generated[0]["hidden_tests"]
        ]}
        with patch.object(main, "run_test_cases", return_value=accepted_result):
            main.submit_coding_solution(created["session_id"], 0, main.CodingRunRequest(
                source_code="def double_value(n): return n * 2", user_id=93,
            ))
        main.finish_coding_practice_session(created["session_id"], main.CodingSessionActionRequest(user_id=93))

        with self.factory() as db:
            concept = db.query(ConceptNode).filter_by(
                topic_name="Python Programming", concept_name="Functions",
            ).one()
            mastery = db.query(ConceptMastery).filter_by(user_id=93, concept_id=concept.id).one()
            self.assertEqual(mastery.mastery_score, 1.0)
            self.assertEqual(mastery.attempts, 1)
        graph = main.select_topic(main.TopicSelectRequest(subject="Python Programming", user_id=93))
        graph_mastery = {node["label"]: node["mastery"] for node in graph["graph"]["nodes"]}
        self.assertEqual(graph_mastery["Functions"], 1.0)

    def test_next_question_is_gated_after_failure(self):
        generated = [question() for _ in range(5)]
        with patch.object(main, "generate_coding_questions", return_value=generated):
            created = main.create_coding_practice_session(main.CodingSessionCreateRequest(subject="Python", topic="Functions"))
            main._generate_coding_job(created["session_id"])
        with self.assertRaises(HTTPException) as error:
            main.advance_coding_question(created["session_id"], main.CodingSessionActionRequest())
        self.assertEqual(error.exception.status_code, 409)

    def test_repeated_wrong_answers_keep_question_and_recommend_review(self):
        generated = [question() for _ in range(5)]
        with patch.object(main, "generate_coding_questions", return_value=generated):
            created = main.create_coding_practice_session(main.CodingSessionCreateRequest(subject="Python", topic="Functions"))
            main._generate_coding_job(created["session_id"])
        wrong = {"elapsed_ms": 2, "results": [
            {"stdout": "-1\n", "stderr": "", "return_code": 0} for _ in range(4)
        ]}
        with patch.object(main, "run_test_cases", return_value=wrong):
            first = main.submit_coding_solution(created["session_id"], 0, main.CodingRunRequest(source_code="def f(): pass"))
            second = main.submit_coding_solution(created["session_id"], 0, main.CodingRunRequest(source_code="def f(): pass"))
        self.assertEqual(first["status"], "Wrong Answer")
        self.assertEqual(second["progress"]["current_index"], 0)
        self.assertEqual(second["progress"]["support_exercise_recommended"], "functions")


if __name__ == "__main__":
    unittest.main(verbosity=2)
