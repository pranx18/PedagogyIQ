"""Generate held-out lessons from the base and fine-tuned Ollama models."""

import argparse
import json
from pathlib import Path
import sys
import time

import requests

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "backend"))
from lesson_generation import build_lesson_prompt  # noqa: E402

TESTS = ROOT / "evaluation" / "style_heldout.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=[
        "qwen2.5:0.5b-instruct",
        "pedagogyiq-qwen25-0.5b-style",
        "pedagogyiq-qwen25-0.5b-style-v2",
    ])
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / "results_v2.jsonl")
    args = parser.parse_args()

    cases = [json.loads(line) for line in TESTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for model in args.models:
            for index, case in enumerate(cases, start=1):
                prompt = build_lesson_prompt(
                    case["topic"], case["teaching_style"], case["fs_profile"], case["rag_context"]
                )
                try:
                    response = requests.post(
                        "http://localhost:11434/api/generate",
                        json={
                            "model": model,
                            "system": prompt["system"],
                            "prompt": prompt["user"],
                            "stream": False,
                            "options": {"temperature": 0.1, "num_predict": 240, "seed": 42},
                        },
                        timeout=300,
                    )
                    response.raise_for_status()
                    result = {"model": model, "case": index, **case,
                              "lesson": response.json().get("response", "").strip()}
                except Exception as exc:
                    result = {"model": model, "case": index, **case, "error": str(exc)}
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{model}: {index}/{len(cases)} ({case['teaching_style']})", flush=True)
                time.sleep(0.1)
    print(f"Saved held-out generations to {args.output.resolve()}")


if __name__ == "__main__":
    main()
