"""
Quiz Generator Module
Generates adaptive quizzes based on learned concepts and difficulty levels.
"""

import json
import logging
import os
import re
from typing import Any, Callable, List, Dict, Optional
from dataclasses import dataclass

from llm_service import LLMService


@dataclass
class QuizQuestion:
    """Represents a generated quiz question."""

    id: int
    question: str
    options: List[str]
    correct_option: int
    explanation: str
    difficulty: float
    topic: str
    concept: str
    question_type: str
    difficulty_band: str = "medium"
    evidence: str = ""
    generation_source: str = "ollama"
    objective: str = ""
    source_chunk_id: Optional[int] = None


class QuizGenerationError(RuntimeError):
    """Raised when no complete, source-grounded quiz can be produced."""


class QuizGenerator:
    """
    Adaptive quiz generator for PedagogyIQ.

    Quiz generation follows:

        Adaptive Lesson
              ↓
        Learner Profile
              ↓
        Teaching Style
              ↓
        Current Mastery
              ↓
        Local LLM
              ↓
        Validated Quiz
    """

    def __init__(self):
        self.question_id_counter = 1000
        self.use_local_llm = True
        self.llm = LLMService(task="quiz")
        self.material_llm = LLMService(task="quiz")

    def generate_from_material_chunk(
        self,
        chunk_id: int,
        chunk_text: str,
        topic: str,
        concept: str,
        difficulty: float,
        difficulty_band: str,
        learner_profile: str = "",
        teaching_style: str = "",
        previous_questions: Optional[List[str]] = None,
        provider_callback: Optional[Callable[[str], None]] = None,
    ) -> Optional[QuizQuestion]:
        """Generate one four-option question grounded and quote-verified against one learner chunk."""
        text = (chunk_text or "").strip()
        if len(text) < 70 or len(text.split()) < 12:
            return None
        schema = {
            "type": "object", "additionalProperties": False,
            "properties": {
                "question": {"type": "string"},
                "options": {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 4},
                "correct_answer": {"type": "string"},
                "explanation": {"type": "string"},
                "supporting_quote": {"type": "string"},
            },
            "required": ["question", "options", "correct_answer", "explanation", "supporting_quote"],
        }
        history = [str(item).strip()[:240] for item in (previous_questions or []) if str(item).strip()]
        prompt = f"""Write exactly one multiple-choice quiz question for the selected concept.
Use only the given text. Do not use outside knowledge. Do not mention or refer to any lesson, tutor, or conversation.
The question must have exactly four distinct options, one correct answer matching one option exactly, a one-line explanation, and a short exact supporting quote copied from the text.
The supporting quote must appear verbatim in the text (case-insensitive). Do not ask a question already listed in PREVIOUS QUESTIONS. Keep the question and explanation concise.

SELECTED TOPIC: {topic}
SELECTED CONCEPT: {concept}
LEARNER PRESENTATION PREFERENCE: {learner_profile or 'Not specified'}
TEACHING STYLE: {teaching_style or 'Not specified'}
DIFFICULTY: {difficulty_band} ({difficulty:.2f})
PREVIOUS QUESTIONS FROM THIS CHUNK: {json.dumps(history, ensure_ascii=False)}

GIVEN TEXT:
{text[:5000]}

Return only JSON matching the supplied schema."""

        for attempt in range(2):
            call_providers: List[str] = []
            def record_provider(provider: str) -> None:
                call_providers.append(provider)
                if provider_callback:
                    provider_callback(provider)
            try:
                raw = self.material_llm.generate(
                    prompt, num_predict=180, format_schema=schema,
                    provider_callback=record_provider,
                )
                candidate = self._parse_single_material_question(raw)
                validated = self._validate_material_question(candidate, text, history)
                if validated:
                    return self._material_question(
                        validated, chunk_id, topic, concept, difficulty, difficulty_band,
                        call_providers[-1] if call_providers else "ollama",
                    )
                prompt += "\nThe previous response failed validation. Return a corrected JSON object with a verbatim quote and exactly four distinct options."
            except Exception as exc:
                logging.warning(
                    "Material quiz question attempt %s failed (%s); retrying with source material.",
                    attempt + 1, type(exc).__name__,
                )
                prompt += "\nThe previous response failed. Return a valid JSON object with an exact supporting quote from the given text."

        fallback = self._material_question_fallback(text, history)
        if not fallback:
            return None
        return self._material_question(
            fallback, chunk_id, topic, concept, difficulty, difficulty_band, "rule_fallback"
        )

    @staticmethod
    def _parse_single_material_question(raw: str) -> Dict[str, Any]:
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.I)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict) and isinstance(parsed.get("questions"), list):
            return parsed["questions"][0] if parsed["questions"] else {}
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _validate_material_question(item: Dict[str, Any], chunk_text: str, history: List[str]) -> Optional[Dict[str, Any]]:
        if not isinstance(item, dict):
            return None
        question = str(item.get("question", "")).strip()
        options = item.get("options")
        answer = str(item.get("correct_answer", "")).strip()
        explanation = " ".join(str(item.get("explanation", "")).split())
        quote = str(item.get("supporting_quote", item.get("evidence", ""))).strip()
        if not question or not explanation or not quote or quote.casefold() not in chunk_text.casefold():
            return None
        if not isinstance(options, list) or len(options) != 4:
            return None
        options = [str(option).strip() for option in options]
        normalized = [re.sub(r"\s+", " ", option).casefold() for option in options]
        if any(not option for option in options) or len(set(normalized)) != 4:
            return None
        if sum(option == answer.casefold() for option in normalized) != 1:
            return None
        question_key = re.sub(r"\W+", " ", question.casefold()).strip()
        if question_key in {re.sub(r"\W+", " ", old.casefold()).strip() for old in history}:
            return None
        return {
            "question": question, "options": options,
            "correct_option": normalized.index(answer.casefold()),
            "explanation": explanation, "evidence": quote,
        }

    @staticmethod
    def _material_question_fallback(chunk_text: str, history: List[str]) -> Optional[Dict[str, Any]]:
        sentences = [
            re.sub(r"\s+", " ", sentence).strip()
            for sentence in re.split(r"(?<=[.!?])\s+", chunk_text.strip())
            if len(sentence.split()) >= 8
        ]
        old_keys = {re.sub(r"\W+", " ", old.casefold()).strip() for old in history}
        stop_words = {"about", "after", "again", "also", "because", "before", "being", "between", "could", "does", "during", "from", "have", "into", "more", "most", "only", "other", "should", "that", "their", "there", "these", "they", "this", "through", "using", "when", "which", "with", "would"}
        for sentence in sentences:
            masked_sentence = re.sub(r"\W+", " ", sentence.casefold()).strip()
            question_key = re.sub(r"\W+", " ", f"Complete the statement: {sentence}").casefold().strip()
            if question_key in old_keys:
                continue
            words = re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{2,}\b", sentence)
            answer = next((word for word in reversed(words) if word.casefold() not in stop_words), None)
            if not answer:
                continue
            distractors = []
            for word in words:
                if word.casefold() != answer.casefold() and word.casefold() not in stop_words and word.casefold() not in {d.casefold() for d in distractors}:
                    distractors.append(word)
                if len(distractors) == 3:
                    break
            if len(distractors) < 3:
                for value in ("not stated", "unrelated", "unknown"):
                    if value.casefold() != answer.casefold() and value.casefold() not in {d.casefold() for d in distractors}:
                        distractors.append(value)
                    if len(distractors) == 3:
                        break
            masked = re.sub(rf"\b{re.escape(answer)}\b", "_____", sentence, count=1, flags=re.I)
            options = [answer, *distractors]
            return {
                "question": f"Complete the statement from your material: {masked}",
                "options": options, "correct_option": 0,
                "explanation": f"The material states that {answer}.",
                "evidence": sentence,
            }
        return None

    def _material_question(
        self, item: Dict[str, Any], chunk_id: int, topic: str, concept: str,
        difficulty: float, difficulty_band: str, generation_source: str,
    ) -> QuizQuestion:
        question_id = self.question_id_counter
        self.question_id_counter += 1
        return QuizQuestion(
            id=question_id, question=item["question"], options=item["options"],
            correct_option=item["correct_option"], explanation=item["explanation"],
            difficulty=difficulty, topic=topic, concept=concept,
            question_type="multiple_choice", difficulty_band=difficulty_band,
            evidence=item["evidence"], generation_source=generation_source,
            objective=f"Understand {concept} from learner-supplied material.",
            source_chunk_id=chunk_id,
        )

    # ============================================================
    # PUBLIC QUIZ GENERATION
    # ============================================================

    def generate_quiz(
        self,
        topic: str,
        concept: str,
        count: int = 5,
        difficulty: float = 0.5,
        learner_level: Optional[float] = None,
        lesson_content: str = "",
        learner_profile: str = "",
        teaching_style: str = "",
        performance_context: str = "",
        subject: str = ""
    ) -> List[QuizQuestion]:
        """
        Generate a quiz directly from the adaptive lesson.

        The lesson is the primary source of truth.
        """

        if count < 1 or count > 10:
            raise ValueError("Quiz count must be between 1 and 10.")
        if not lesson_content.strip():
            raise QuizGenerationError("A lesson or retrieved study source is required to generate a quiz.")
        if learner_level is not None:
            difficulty = self._calculate_target_difficulty(learner_level)
        difficulty = max(0.0, min(1.0, difficulty))
        return self._generate_llm_quiz(
            topic=topic, concept=concept, count=count, difficulty=difficulty,
            lesson_content=lesson_content, learner_profile=learner_profile,
            teaching_style=teaching_style, performance_context=performance_context, subject=subject,
        )

    # ============================================================
    # TARGET DIFFICULTY
    # ============================================================

    @staticmethod
    def _calculate_target_difficulty(
        learner_mastery: float
    ) -> float:
        """
        Set quiz difficulty slightly above current mastery.

        0.0 = very easy
        1.0 = very difficult
        """

        learner_mastery = max(
            0.0,
            min(1.0, learner_mastery)
        )

        return min(
            0.9,
            learner_mastery + 0.15
        )

    # ============================================================
    # ADAPTATION INSTRUCTIONS
    # ============================================================

    @staticmethod
    def _get_quiz_adaptation(
        learner_profile: str,
        teaching_style: str
    ) -> str:
        """
        Convert the ILS profile and selected teaching style into
        practical quiz-generation instructions.
        """

        instructions = []

        profile = learner_profile or ""
        style = teaching_style or ""

        # --------------------------------------------------------
        # ILS dimensions
        # --------------------------------------------------------

        if "Visual" in profile:
            instructions.append(
                "Use code traces, tables, visual representations, "
                "or structured examples when useful."
            )

        if "Verbal" in profile:
            instructions.append(
                "Use clear textual explanations and precise wording."
            )

        if "Active" in profile:
            instructions.append(
                "Prefer application-based questions that require "
                "the learner to do or predict something."
            )

        if "Reflective" in profile:
            instructions.append(
                "Include questions that require reasoning about "
                "why an answer is correct."
            )

        if "Sensing" in profile:
            instructions.append(
                "Prefer concrete examples and practical situations."
            )

        if "Intuitive" in profile:
            instructions.append(
                "Include conceptual relationships, patterns, "
                "and underlying ideas where appropriate."
            )

        if "Sequential" in profile:
            instructions.append(
                "Include step-by-step reasoning or ordered processes "
                "where appropriate."
            )

        if "Global" in profile:
            instructions.append(
                "Include questions connecting the concept to its "
                "broader purpose or related ideas."
            )

        # --------------------------------------------------------
        # Teaching style
        # --------------------------------------------------------

        style_lower = style.lower()

        if "demonstration" in style_lower:
            instructions.append(
                "Include questions based on the demonstrated "
                "example or execution sequence."
            )

        elif "problem-solving" in style_lower:
            instructions.append(
                "Prefer practical problems where the learner "
                "must determine the correct solution."
            )

        elif "project" in style_lower:
            instructions.append(
                "Use questions based on applying the concept "
                "inside a small practical task."
            )

        elif "inquiry" in style_lower:
            instructions.append(
                "Use reasoning and discovery-oriented questions."
            )

        elif "experiential" in style_lower:
            instructions.append(
                "Use realistic scenarios and application questions."
            )

        elif "flipped" in style_lower:
            instructions.append(
                "Test whether the learner can apply the pre-learned "
                "concept rather than only recall definitions."
            )

        elif "blended" in style_lower:
            instructions.append(
                "Mix conceptual, visual, and application-oriented "
                "questions where supported by the lesson."
            )

        return "\n".join(
            f"- {instruction}"
            for instruction in instructions
        )

    @staticmethod
    def _difficulty_plan(count: int) -> List[str]:
        """Return a balanced easy-to-hard sequence for the requested quiz size."""
        if count == 1:
            return ["easy"]
        if count == 2:
            return ["easy", "hard"]
        easy_count = max(1, round(count * 0.35))
        hard_count = max(1, round(count * 0.25))
        medium_count = count - easy_count - hard_count
        if medium_count < 1:
            medium_count = 1
            easy_count = count - medium_count - hard_count
        return ["easy"] * easy_count + ["medium"] * medium_count + ["hard"] * hard_count

    # ============================================================
    # LLM QUIZ GENERATION
    # ============================================================

    def _generate_llm_quiz(
        self,
        topic: str,
        concept: str,
        count: int,
        difficulty: float,
        lesson_content: str,
        learner_profile: str = "",
        teaching_style: str = "",
        performance_context: str = "",
        subject: str = "",
    ) -> List[QuizQuestion]:
        adaptation = self._get_quiz_adaptation(learner_profile, teaching_style)
        bands = self._difficulty_plan(count)
        schema = {
            "type": "object", "additionalProperties": False,
            "properties": {
                "questions": {"type": "array", "minItems": count, "maxItems": count, "items": {
                    "type": "object", "additionalProperties": False,
                    "properties": {
                        "question": {"type": "string"},
                        "learning_objective": {"type": "string"},
                        "question_type": {"type": "string", "enum": ["multiple_choice", "true_false", "conceptual", "code_based"]},
                        "options": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4},
                        "correct_answer": {"type": "string"}, "explanation": {"type": "string"},
                        "evidence": {"type": "string"}, "difficulty": {"type": "string", "enum": ["easy", "medium", "hard"]},
                    },
                    "required": ["question", "learning_objective", "question_type", "options", "correct_answer", "explanation", "evidence", "difficulty"],
                }},
            },
            "required": ["questions"],
        }
        prompt = f"""You generate a source-grounded quiz for PedagogyIQ.

SUBJECT: {subject or topic}
SELECTED TOPIC: {topic}
SELECTED CONCEPT: {concept}
LEARNER ILS PREFERENCE (presentation only; not ability): {learner_profile or 'Not specified'}
TEACHING METHOD: {teaching_style or 'Not specified'}
TARGET DIFFICULTY: {difficulty:.2f}
RECENT PERFORMANCE: {performance_context or 'No previous assessment is available.'}
PREFERENCE GUIDANCE: {adaptation or 'Use clear language and concept-focused questions.'}

STUDY MATERIAL (the only factual source):
{lesson_content[:18000]}

Create exactly {count} distinct questions with these difficulty labels in this order: {', '.join(bands)}.
Use mostly multiple_choice. A multiple_choice, conceptual, or code_based question must have exactly four unique options. A true_false question must have exactly the options ["True", "False"].
Use conceptual questions to test understanding and practical application. Use code_based questions only when the study material itself contains code needed to answer; include a short code snippet in the question. Do not invent code or outside facts.
For every question, quote a short exact evidence excerpt from STUDY MATERIAL. The correct_answer must match exactly one option. Explanations must explain why it is correct using the evidence. Include one clear learning objective per question. Do not repeat or paraphrase another question. Make distractors plausible but clearly contradicted by or unsupported by the material. Avoid wording that gives away the answer.
Return only an object with a questions array matching the supplied structured schema. Do not return fewer questions."""

        errors = ""
        for attempt in range(2):
            try:
                retry_prompt = prompt
                if errors:
                    retry_prompt += f"\n\nREPAIR THE PREVIOUS FAILURE: regenerate the entire quiz. Validation errors: {errors}"
                response = self.llm.generate(retry_prompt, num_predict=max(900, count * 260), format_schema=schema)
                data = self._parse_json_response(response)
                questions = self._validate_questions(
                    data=data, topic=topic, concept=concept, difficulty=difficulty,
                    count=count, lesson_content=lesson_content, difficulty_bands=bands,
                )
                if len(questions) == count:
                    return questions
                errors = f"Expected {count} valid questions; received {len(questions)} after structure, evidence, uniqueness, answer, and difficulty validation."
            except Exception as exc:
                errors = f"Model generation or parsing failed: {type(exc).__name__}."
                logging.warning("Quiz generation attempt %s failed: %s", attempt + 1, errors)

        fallback = self._generate_lesson_based_fallback(
            topic=topic, concept=concept, count=count, difficulty=difficulty,
            lesson_content=lesson_content, difficulty_bands=bands,
        )
        if len(fallback) == count:
            return fallback
        raise QuizGenerationError(
            f"Quiz generation failed validation twice, and the lesson does not contain enough distinct verifiable statements for a {count}-question fallback."
        )

    # ============================================================
    # JSON PARSING
    # ============================================================

    @staticmethod
    def _parse_json_response(
        response: str
    ) -> List[Dict]:
        if not response:
            return []
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.strip(), flags=re.I)
        try:
            data = json.loads(text)
            if isinstance(data, list):
                return data
            if isinstance(data, dict) and isinstance(data.get("questions"), list):
                return data["questions"]
        except json.JSONDecodeError:
            pass
        start = text.find("[")
        end = text.rfind("]")
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start:end + 1])
                return data.get("questions", []) if isinstance(data, dict) else data if isinstance(data, list) else []
            except json.JSONDecodeError:
                pass
        decoder, cursor, items = json.JSONDecoder(), start + 1, []
        while start >= 0 and cursor < len(text):
            while cursor < len(text) and text[cursor] in " \t\r\n,":
                cursor += 1
            if cursor >= len(text) or text[cursor] != "{":
                break
            try:
                item, consumed = decoder.raw_decode(text[cursor:])
            except json.JSONDecodeError:
                break
            if isinstance(item, dict):
                items.append(item)
            cursor += consumed
        return items

    # ============================================================
    # VALIDATION
    # ============================================================

    def _validate_questions(
        self,
        data: List[Dict],
        topic: str,
        concept: str,
        difficulty: float,
        count: int,
        lesson_content: str = "",
        difficulty_bands: Optional[List[str]] = None,
    ) -> List[QuizQuestion]:
        if not isinstance(data, list) or len(data) != count:
            return []
        difficulty_bands = difficulty_bands or self._difficulty_plan(count)
        normalized_lesson = re.sub(r"\s+", " ", re.sub(r"[`*_#>]", "", lesson_content)).casefold().strip()
        valid = []
        seen_questions = set()
        band_values = {"easy": 0.25, "medium": max(0.35, min(0.65, difficulty)), "hard": 0.8}
        for index, item in enumerate(data[:count]):
            if not isinstance(item, dict):
                return []
            question = str(item.get("question", "")).strip()
            explanation = str(item.get("explanation", "")).strip()
            evidence = str(item.get("evidence", "")).strip()
            question_type = str(item.get("question_type", "multiple_choice")).strip().lower()
            band = str(item.get("difficulty", "")).strip().lower()
            options = item.get("options")
            objective = str(item.get("learning_objective", "")).strip()
            if (not question or not objective or not explanation or not evidence or not isinstance(options, list)
                    or question_type not in {"multiple_choice", "true_false", "conceptual", "code_based"}
                    or index >= len(difficulty_bands) or band != difficulty_bands[index]):
                return []
            question_key = re.sub(r"\W+", " ", question.casefold()).strip()
            if question_key in seen_questions:
                return []
            seen_questions.add(question_key)
            evidence_norm = re.sub(r"\s+", " ", re.sub(r"[`*_#>]", "", evidence)).casefold().strip()
            if not evidence_norm or evidence_norm not in normalized_lesson:
                return []
            options = [option.strip() if isinstance(option, str) else "" for option in options]
            expected_count = 2 if question_type == "true_false" else 4
            normalized_options = {re.sub(r"\s+", " ", option).casefold() for option in options}
            if len(options) != expected_count or any(not option for option in options) or len(normalized_options) != expected_count:
                return []
            if question_type == "true_false" and {option.casefold() for option in options} != {"true", "false"}:
                return []
            correct_answer = item.get("correct_answer")
            if isinstance(correct_answer, str):
                matched = [i for i, option in enumerate(options) if option.casefold() == correct_answer.strip().casefold()]
                if len(matched) != 1:
                    return []
                correct_option = matched[0]
                if "correct_option" in item and item["correct_option"] != correct_option:
                    return []
            else:
                correct_option = item.get("correct_option")
                if not isinstance(correct_option, int) or isinstance(correct_option, bool) or not 0 <= correct_option < expected_count:
                    return []
            selected_answer = options[correct_option].casefold()
            explanation_norm = re.sub(r"\s+", " ", explanation).casefold()
            if selected_answer not in explanation_norm and selected_answer not in evidence_norm:
                return []
            valid.append({
                "question": question, "options": options, "correct_option": correct_option,
                "explanation": explanation, "evidence": evidence, "question_type": question_type,
                "difficulty_band": band, "objective": objective,
            })
        if len(valid) != count:
            return []
        questions = [
            QuizQuestion(
                id=self.question_id_counter + index, question=item["question"], options=item["options"],
                correct_option=item["correct_option"], explanation=item["explanation"],
                difficulty=band_values[item["difficulty_band"]], topic=topic, concept=concept,
                question_type=item["question_type"], difficulty_band=item["difficulty_band"],
                evidence=item["evidence"], generation_source="ollama", objective=item["objective"],
            ) for index, item in enumerate(valid)
        ]
        self.question_id_counter += len(questions)
        return questions

    # ============================================================
    # LESSON-BASED FALLBACK
    # ============================================================

    def _generate_lesson_based_fallback(
        self,
        topic: str,
        concept: str,
        count: int,
        difficulty: float,
        lesson_content: str,
        difficulty_bands: Optional[List[str]] = None,
    ) -> List[QuizQuestion]:
        """Create a clearly identified extractive true/false fallback from lesson facts."""
        difficulty_bands = difficulty_bands or self._difficulty_plan(count)
        text_only = re.sub(r"```[\s\S]*?```", " ", lesson_content)
        text_only = re.sub(r"[#*_`>-]", " ", text_only)
        statements, seen = [], set()
        for sentence in re.split(r"(?<=[.!?])\s+", text_only):
            statement = re.sub(r"\s+", " ", sentence).strip()
            normalized = re.sub(r"\W+", " ", statement.casefold()).strip()
            if len(statement) < 30 or normalized in seen:
                continue
            seen.add(normalized)
            statements.append(statement)
        if len(statements) < count:
            return []
        bands = {"easy": 0.25, "medium": max(0.35, min(0.65, difficulty)), "hard": 0.8}
        questions = []
        for index, statement in enumerate(statements[:count]):
            is_supported = index % 2 == 0
            prompt_statement = (
                statement if is_supported
                else f"The lesson states the opposite of this fact: {statement}"
            )
            questions.append(QuizQuestion(
                id=self.question_id_counter + index,
                question=f"According to the lesson, is this statement accurate?\n\n{prompt_statement}",
                options=["True", "False"], correct_option=0 if is_supported else 1,
                explanation=(
                    f"The lesson supports this statement: {statement}"
                    if is_supported else
                    f"The lesson states the opposite: {statement}"
                ),
                difficulty=bands[difficulty_bands[index]], topic=topic, concept=concept,
                question_type="true_false", difficulty_band=difficulty_bands[index],
                evidence=statement, generation_source="lesson_fallback",
                objective=f"Recognize lesson-supported facts about {concept}.",
            ))
        self.question_id_counter += len(questions)
        return questions

    # ============================================================
    # MINIMAL FALLBACK
    # ============================================================

    def _generate_minimal_fallback(
        self,
        topic: str,
        concept: str,
        count: int,
        difficulty: float
    ) -> List[QuizQuestion]:
        """
        Last-resort fallback.

        This is only used when neither the LLM nor lesson-based
        generation is available.
        """

        questions = []

        for _ in range(count):

            questions.append(
                QuizQuestion(
                    id=self.question_id_counter,
                    question=(
                        f"What is the main purpose of "
                        f"{concept} in {topic}?"
                    ),
                    options=[
                        f"To work with {concept}",
                        "To perform an unrelated operation",
                        "To replace the entire program",
                        "None of the above"
                    ],
                    correct_option=0,
                    explanation=(
                        f"This fallback question concerns "
                        f"the purpose of {concept}. "
                        f"Review the lesson for the specific answer."
                    ),
                    difficulty=difficulty,
                    topic=topic,
                    concept=concept,
                    question_type="multiple_choice"
                )
            )

            self.question_id_counter += 1

        return questions

    # ============================================================
    # ANSWER EVALUATION
    # ============================================================

    def evaluate_answers(
        self,
        questions: List[QuizQuestion],
        answers: List[int]
    ) -> Dict:
        """
        Evaluate learner answers.
        """

        if len(answers) != len(questions):
            raise ValueError(
                "Number of answers must match "
                "number of questions"
            )

        correct_count = 0
        feedback = []

        for question, answer in zip(
            questions,
            answers
        ):

            is_correct = (
                answer == question.correct_option
            )

            if is_correct:
                correct_count += 1

            student_answer = (
                question.options[answer]
                if 0 <= answer < len(question.options)
                else "Invalid"
            )

            correct_answer = (
                question.options[
                    question.correct_option
                ]
            )

            feedback.append(
                {
                    "question_id": question.id,
                    "question": question.question,
                    "student_answer": student_answer,
                    "correct_answer": correct_answer,
                    "is_correct": is_correct,
                    "explanation": question.explanation,
                    "question_type": question.question_type,
                    "difficulty_band": question.difficulty_band,
                    "topic": question.topic,
                    "concept": question.concept,
                    "evidence": question.evidence,
                    "source_chunk_id": question.source_chunk_id,
                }
            )

        if not questions:
            score_percentage = 0.0
        else:
            score_percentage = (
                correct_count /
                len(questions)
            ) * 100

        return {
            "score": score_percentage,
            "correct_count": correct_count,
            "total_count": len(questions),
            "feedback": feedback,
            "passed": score_percentage >= 70
        }

    # ============================================================
    # DIFFICULTY ADAPTATION
    # ============================================================

    def get_difficulty_level(
        self,
        score: float
    ) -> float:
        """
        Determine the next quiz difficulty from the previous score.
        """

        score = max(
            0.0,
            min(100.0, score)
        )

        if score < 50:
            return max(
                0.0,
                score / 100 - 0.2
            )

        elif score < 70:
            return score / 100

        elif score < 90:
            return min(
                1.0,
                score / 100 + 0.1
            )

        else:
            return min(
                1.0,
                score / 100 + 0.2
            )

    # ============================================================
    # ADAPTIVE QUIZ
    # ============================================================

    def generate_adaptive_quiz(
        self,
        topic: str,
        concept: str,
        learner_mastery: float,
        count: int = 5,
        lesson_content: str = "",
        learner_profile: str = "",
        teaching_style: str = ""
    ) -> List[QuizQuestion]:
        """
        Generate a quiz based on current learner mastery.
        """

        target_difficulty = (
            self._calculate_target_difficulty(
                learner_mastery
            )
        )

        return self.generate_quiz(
            topic=topic,
            concept=concept,
            count=count,
            difficulty=target_difficulty,
            learner_level=learner_mastery,
            lesson_content=lesson_content,
            learner_profile=learner_profile,
            teaching_style=teaching_style
        )


class AssessmentAnalyzer:
    """
    Analyzes quiz performance for learning insights.
    """

    @staticmethod
    def identify_weak_areas(
        feedback: List[Dict]
    ) -> List[str]:
        """
        Identify questions the learner answered incorrectly.
        """

        weak_areas = []

        for item in feedback:

            if not item.get("is_correct", False):

                weak_areas.append(
                    item.get(
                        "question",
                        ""
                    )
                )

        return weak_areas

    @staticmethod
    def generate_recommendations(
        score: float,
        weak_areas: List[str]
    ) -> Dict:
        """
        Generate a recommendation based on quiz performance.
        """

        if score >= 90:

            recommendation = (
                "Excellent understanding. "
                "The learner can progress to a more "
                "challenging concept."
            )

            next_action = (
                "Move to next concept"
            )

        elif score >= 70:

            recommendation = (
                "Good understanding. "
                "Review incorrect areas before progressing."
            )

            next_action = (
                "Practice weak areas"
            )

        elif score >= 50:

            recommendation = (
                "Partial understanding. "
                "Review the lesson and reinforce the weak areas."
            )

            next_action = (
                "Review lesson and retry"
            )

        else:

            recommendation = (
                "The learner needs additional support "
                "with the current concept."
            )

            next_action = (
                "Re-teach concept using an adapted strategy"
            )

        return {
            "recommendation": recommendation,
            "next_action": next_action,
            "weak_areas": weak_areas,
            "score": score
        }
