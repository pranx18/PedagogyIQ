"""Deterministic turn classification and state transitions for guided lessons."""

import re
from typing import Dict


_CONFUSED = re.compile(
    r"\b(?:didn['’]?t understand|did not understand|don['’]?t understand|do not understand|"
    r"didn['’]?t get (?:it|this|that|the example|the explanation)|did not get (?:it|this|that|the example|the explanation)|"
    r"don['’]?t get (?:it|this|that|the example|the explanation)|do not get (?:it|this|that|the example|the explanation)|"
    r"haven['’]?t understood|have not understood|"
    r"not clear|confused|explain again|say that again|repeat that|"
    r"doesn['’]?t make sense|does not make sense|didn['’]?t make sense|lost)\b",
    re.I,
)
_NO = re.compile(
    r"^(?:no|nope|nah|not really|not sure|i['’]?m not sure|unsure|i don['’]?t know|i do not know|"
    r"i don['’]?t really know|i have no idea|no clue|i know nothing|don['’]?t know|do not know|never learned|nothing yet)(?:\b|[.!?,])",
    re.I,
)
_CANNOT_EXAMPLE = re.compile(
    r"(?:can['’]?t|cannot|couldn['’]?t|could not)\s+(?:think of|come up with)\s+(?:an?\s+)?(?:example|one)|"
    r"no idea.{0,30}example|nothing comes to mind|i have no example|i can['’]?t give an example",
    re.I,
)
_YES = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|got it|i understand|understood|i get it|"
    r"that makes sense|it makes sense|makes sense|clear now)(?:\b|[.!?,])",
    re.I,
)
_CONTINUE = re.compile(r"^(?:continue|keep going|go on|move on|next|continue to the next step)(?:\b|[.!?,])", re.I)
_GO_BACK = re.compile(r"^(?:go back|back|previous step|return to the previous step)(?:\b|[.!?,])", re.I)
_CONTENT_QUESTION = re.compile(r"\?|\b(?:what|why|how|when|where|which|can you explain|does that mean)\b", re.I)
_RESTATEMENT = re.compile(r"\b(?:so|i think|it means|in other words|does that mean|is it like|for example|because)\b", re.I)


def classify_reply_rules(message: str) -> str | None:
    """Classify clear replies cheaply; return None only for genuinely ambiguous short replies."""
    text = (message or "").strip()
    if not text:
        return "no"
    if _CANNOT_EXAMPLE.search(text):
        return "cannot_example"
    if _GO_BACK.search(text):
        return "go_back"
    if _CONTINUE.search(text):
        return "continue"
    if _CONFUSED.search(text):
        return "confused"
    if _NO.search(text):
        return "no"
    if _YES.search(text):
        return "yes"
    if _CONTENT_QUESTION.search(text):
        return "question"
    if _RESTATEMENT.search(text):
        return "restatement"
    if len(text.split()) <= 2 and text.casefold().strip(" .!?,") in {
        "maybe", "i think so", "kind of", "sort of", "not exactly", "okay", "ok"
    }:
        return None
    return "substantive"


def transition_step(
    current_step: int,
    retry_counts: Dict[str, int],
    classification: str,
    awaiting_choice: bool = False,
) -> Dict[str, object]:
    """Return a pure state transition; model output never controls the lesson flow."""
    step = max(1, min(4, int(current_step)))
    counts = {str(i): int((retry_counts or {}).get(str(i), 0)) for i in range(1, 5)}

    if awaiting_choice:
        if classification == "continue":
            next_step = step + 1 if step < 4 else 4
            finished = step == 4
            return {"action": "finish" if finished else "advance", "current_step": next_step,
                    "retry_counts": counts, "awaiting_choice": False, "finished": finished}
        if classification == "go_back":
            previous_step = max(1, step - 1)
            return {"action": "go_back", "current_step": previous_step, "retry_counts": counts,
                    "awaiting_choice": False, "finished": False}
        return {"action": "offer_choice", "current_step": step, "retry_counts": counts,
                "awaiting_choice": True, "finished": False}

    if step == 1:
        return {"action": "step1_to_step2", "current_step": 2, "retry_counts": counts,
                "awaiting_choice": False, "finished": False,
                "evaluate_step1": classification not in {"no", "confused"}}

    if step == 2:
        if classification in {"no", "confused"}:
            counts["2"] += 1
            return {"action": "reexplain", "current_step": 2, "retry_counts": counts,
                    "awaiting_choice": counts["2"] >= 3, "finished": False,
                    "offer_choice": counts["2"] >= 3}
        if classification in {"yes", "understood"}:
            return {"action": "advance", "current_step": 3, "retry_counts": counts,
                    "awaiting_choice": False, "finished": False}
        return {"action": "respond_and_check", "current_step": 2, "retry_counts": counts,
                "awaiting_choice": False, "finished": False}

    if step == 3:
        if classification in {"no", "confused", "cannot_example"}:
            counts["3"] += 1
            return {"action": "hint_example", "current_step": 3, "retry_counts": counts,
                    "awaiting_choice": False, "finished": False}
        if classification == "yes":
            return {"action": "ask_for_example", "current_step": 3, "retry_counts": counts,
                    "awaiting_choice": False, "finished": False}
        if classification in {"question", "off_topic", "substantive", "restatement"}:
            return {"action": "respond_and_check", "current_step": 3, "retry_counts": counts,
                    "awaiting_choice": False, "finished": False}
        return {"action": "advance", "current_step": 4, "retry_counts": counts,
                "awaiting_choice": False, "finished": False}

    if classification == "yes":
        return {"action": "finish", "current_step": 4, "retry_counts": counts,
                "awaiting_choice": False, "finished": True}
    if classification in {"no", "confused"}:
        counts["4"] += 1
        return {"action": "reexplain", "current_step": 4, "retry_counts": counts,
                "awaiting_choice": counts["4"] >= 3, "finished": False,
                "offer_choice": counts["4"] >= 3}
    return {"action": "respond_and_check", "current_step": 4, "retry_counts": counts,
            "awaiting_choice": False, "finished": False}
