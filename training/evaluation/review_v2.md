# Held-out review: v2

## Run

- Training examples: 53 total, with 5–6 examples per method.
- Training: 39 optimizer steps, 384-token maximum, CPU, approximately 12.5 minutes.
- Final training loss: 1.486. This is a training metric only, not evidence of lesson quality.
- Evaluation: ten separate topics, run through the same `build_lesson_prompt` used by the backend against the base model, v1 adapter, and v2 adapter.
- Raw model outputs: `results_v2.jsonl`.

## Observed v2 failures

- **Demonstration:** In the dictionary example, the model says `print(d)` shows a value and describes adding a new key as updating the value. This misinterprets the source and code.
- **Lecture:** The heading says “Preserved and Presumed Order,” contradicting the source that says set order is not guaranteed. The rest mostly repeats the source as questions, not a structured lecture.
- **Inquiry-Based:** It includes direct explanations and repeats the same question/task instead of using questions only.
- **Flipped Classroom:** It has a summary and challenge, but asks for the meaning of “sorted data,” which the supplied source does not define.
- **Problem-Solving:** The separator hint changes `","` to `", "`, which alters the problem. The worked reasoning then switches to a different separator.
- **Collaborative:** It does not produce a dialogue between two students.
- **Project Method:** It includes milestones, but reverses the contact-book key/value roles: the contact name should be the key for looking up its value.
- **Experiential:** It asks for a simulation but does not give the learner concrete steps to perform it.

The v2 outputs are often more focused on the topic than the base model's outputs, but they still contain factual mistakes, missing citations, and method-format failures. **Do not switch PedagogyIQ to v2 yet.** The backend remains on `qwen2.5:0.5b-instruct`; the v1 and v2 Ollama models remain available for further testing.

## Next data improvement

The added examples are useful for checking the pipeline, but 5–6 examples per method is still too small. Expand each method with multiple reviewed topics and profiles, particularly with examples that teach the model to avoid unsupported claims and follow the exact method format. Keep evaluation topics out of the training set, then rerun `evaluate_styles.py` and review the new output before changing the backend default.
