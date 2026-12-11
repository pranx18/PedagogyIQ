"""Smoke-check the local style-specific lesson endpoint.

Run the FastAPI app in another terminal, then execute:
    python test_lesson.py
"""

import requests


API_URL = "http://127.0.0.1:8000/lesson"
PAYLOAD = {
    "topic": "Recursion",
    "teaching_style": "Lecture",
    "fs_profile": {"AR": 0.82, "SI": 0.45, "VV": 0.91, "SG": 0.64},
    "rag_context": (
        "A recursive function calls itself to solve a smaller instance of a problem. "
        "A recursive solution needs a base case that stops further calls and a recursive "
        "case that makes progress toward that base case."
    ),
}


def main():
    try:
        response = requests.post(API_URL, json=PAYLOAD, timeout=360)
    except requests.RequestException as exc:
        raise SystemExit(
            f"Could not connect to {API_URL}. Start FastAPI and Ollama first. Details: {exc}"
        )

    if not response.ok:
        raise SystemExit(f"Lesson endpoint returned HTTP {response.status_code}: {response.text}")

    result = response.json()
    lesson = result.get("lesson", "").strip()
    if not lesson:
        raise SystemExit(f"Endpoint returned no lesson text: {result}")

    print(f"Teaching style: {result.get('teaching_style')}")
    print("\nGenerated lesson:\n")
    print(lesson)
    print("\nLesson endpoint smoke check passed.")


if __name__ == "__main__":
    main()
