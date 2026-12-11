"""Opt-in local CPU benchmarks for one streamed tutor reply and a four-question quiz.

Run manually with the selected backend interpreter from this directory. This file
is deliberately not named test_*.py so normal unittest discovery stays mocked and fast.
"""

from __future__ import annotations

import os
import statistics
import time


MODEL = "qwen2.5:3b"
RUNS = 3
QUIZ_CHUNKS = [
    "Python variables store values under names, and assignment binds a name to a value that programs can read later.",
    "Python lists keep related items in an ordered sequence, and each item can be accessed by its zero-based index.",
    "Python conditionals evaluate a Boolean condition and execute the indented branch when the condition is true.",
    "Python loops repeat an indented body while iteration proceeds through items or until a condition changes.",
]


def main() -> None:
    os.environ["LLM_PROVIDER_TUTOR"] = "ollama"
    os.environ["LLM_MODEL_TUTOR"] = MODEL
    os.environ["LLM_PROVIDER_QUIZ"] = "ollama"
    os.environ["LLM_MODEL_QUIZ"] = MODEL
    os.environ.pop("LLM_DRY_RUN", None)

    from llm_service import LLMService
    from quiz_generator import QuizGenerator

    tutor = LLMService(task="tutor")
    quiz = QuizGenerator()
    print(f"model={MODEL}; provider=ollama; runs={RUNS}; quiz_questions_per_run=4")
    print("warmup=one local tutor generation, excluded from measurements")
    tutor.warmup()

    first_text_seconds = []
    tutor_total_seconds = []
    tutor_lengths = []
    for run in range(1, RUNS + 1):
        start = time.perf_counter()
        first_chunk_at = None
        pieces = []

        def on_chunk(piece: str) -> None:
            nonlocal first_chunk_at
            if first_chunk_at is None and piece:
                first_chunk_at = time.perf_counter()
            pieces.append(piece)

        result = tutor.generate_chat_stream(
            [
                {"role": "system", "content": "You are a concise tutor. Answer using only the supplied fact."},
                {"role": "user", "content": "A variable stores a value under a name. In one short sentence, explain what a variable stores."},
            ],
            on_chunk,
            task="tutor",
            priority="high",
            num_predict=80,
            timeout=240,
            temperature=0.2,
            num_ctx=2048,
            keep_alive="30m",
        )
        total = time.perf_counter() - start
        if not result.strip() or first_chunk_at is None:
            raise RuntimeError(f"Tutor benchmark run {run} returned no text.")
        first_text_seconds.append(first_chunk_at - start)
        tutor_total_seconds.append(total)
        tutor_lengths.append(len(result))
        print(f"tutor_run_{run}: first_text_s={first_text_seconds[-1]!r}; total_s={total!r}; chars={len(result)}")

    quiz_seconds = []
    quiz_question_counts = []
    for run in range(1, RUNS + 1):
        start = time.perf_counter()
        questions = []
        for chunk_index, chunk in enumerate(QUIZ_CHUNKS, start=1):
            question = quiz.generate_from_material_chunk(
                chunk_id=chunk_index,
                chunk_text=chunk,
                topic="Python basics",
                concept="Python basics",
                difficulty=0.5,
                difficulty_band="medium",
                learner_profile="Active-Sensing-Visual-Sequential",
                teaching_style="Lecture",
                previous_questions=[item.question for item in questions],
            )
            if question is not None:
                questions.append(question)
        elapsed = time.perf_counter() - start
        quiz_seconds.append(elapsed)
        quiz_question_counts.append(len(questions))
        print(f"quiz_run_{run}: questions={len(questions)}; total_s={elapsed!r}")

    print(f"tutor_first_text_mean_s={statistics.mean(first_text_seconds)!r}")
    print(f"tutor_total_mean_s={statistics.mean(tutor_total_seconds)!r}")
    print(f"tutor_chars_per_run={tutor_lengths!r}")
    print(f"quiz_total_mean_s={statistics.mean(quiz_seconds)!r}")
    print(f"quiz_question_counts={quiz_question_counts!r}")
    print(f"quiz_seconds_per_run={quiz_seconds!r}")


if __name__ == "__main__":
    main()
