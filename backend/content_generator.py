"""
LLM Content Generator (Pedagogical Adapter)
Generates adaptive learning content tailored to learner profiles and teaching styles.
"""

"""
PedagogyIQ Adaptive Content Generator

Generates lessons by combining:

    RAG source material
          +
    ILS learner profile
          +
    RL-selected teaching style
          +
    Local LLM

The goal is to personalize HOW the learner is taught,
while keeping the retrieved source material as the
primary factual basis.
"""

from typing import Dict, List, Optional
from enum import Enum

from llm_service import LLMService


class TeachingStyle(str, Enum):
    """Available teaching styles."""

    LECTURE = "Lecture"
    PROJECT = "Project Method"


class ContentGenerator:
    """
    Generates adaptive learning lessons.

    The generator does not decide the learner's style.
    The style is supplied by the contextual bandit.

    It receives:

        topic
        concept
        teaching style
        ILS profile
        RAG source material

    and asks the local LLM to determine how the lesson
    should be taught.
    """

    def __init__(self, use_local_llm: bool = True):
        self.use_local_llm = use_local_llm
        self.llm = LLMService(task="tutor")

        # Human-readable structure descriptions.
        # These are metadata for the UI and prompt guidance,
        # not a hard-coded lesson that Qwen must reproduce.
        self.style_structures = self._load_style_structures()

    # ============================================================
    # STYLE METADATA
    # ============================================================

    def _load_style_structures(self) -> Dict[TeachingStyle, str]:
        """
        Define the pedagogical intent of each teaching style.

        These descriptions guide the LLM rather than forcing
        a fixed lesson template.
        """

        return {
            TeachingStyle.LECTURE:
                "A clear mini-lecture: orient the learner -> explain connected ideas -> source-supported example or analogy -> recap",

            TeachingStyle.PROJECT:
                "A tangible learner-created deliverable -> ordered build steps -> source-based completion check -> reflection",
        }

    # ============================================================
    # ILS ADAPTATION
    # ============================================================

    def _get_adaptation_instructions(
        self,
        profile: str
    ) -> str:
        """
        Convert the ILS profile into concrete teaching behavior.

        Example:

            Active-Sensing-Visual-Sequential

        becomes actual instructions for the LLM.
        """

        if not profile:
            return (
                "- Use clear explanations and concrete examples.\n"
                "- Keep the lesson concise and practical."
            )

        instructions = []

        # --------------------------------------------------------
        # Active / Reflective
        # --------------------------------------------------------

        if "Active" in profile:
            instructions.append(
                "Active: include something the learner can do, "
                "predict, manipulate, or practice."
            )

        elif "Reflective" in profile:
            instructions.append(
                "Reflective: give the learner moments to think "
                "about why the concept works and what they learned."
            )

        # --------------------------------------------------------
        # Sensing / Intuitive
        # --------------------------------------------------------

        if "Sensing" in profile:
            instructions.append(
                "Sensing: prioritize concrete examples, observable "
                "behavior, practical applications, and facts."
            )

        elif "Intuitive" in profile:
            instructions.append(
                "Intuitive: emphasize patterns, relationships, "
                "underlying ideas, and connections."
            )

        # --------------------------------------------------------
        # Visual / Verbal
        # --------------------------------------------------------

        if "Visual" in profile:
            instructions.append(
                "Visual: use text-based diagrams, tables, code traces, "
                "flow representations, or other visual structures "
                "when they genuinely improve understanding."
            )

        elif "Verbal" in profile:
            instructions.append(
                "Verbal: emphasize clear written explanations, "
                "precise terminology, and concise verbal-style reasoning."
            )

        # --------------------------------------------------------
        # Sequential / Global
        # --------------------------------------------------------

        if "Sequential" in profile:
            instructions.append(
                "Sequential: present processes in a logical "
                "step-by-step order."
            )

        elif "Global" in profile:
            instructions.append(
                "Global: begin with the bigger picture and explain "
                "how the concept connects to related ideas."
            )

        return "\n".join(
            f"- {instruction}"
            for instruction in instructions
        )

    def get_interactive_guidance(self, style: TeachingStyle, profile: str) -> Dict[str, str]:
        """Expose the existing style and ILS guidance for tutor-chat turns."""
        style = TeachingStyle(style)
        if style not in {
            TeachingStyle.LECTURE,
            TeachingStyle.PROJECT,
        }:
            raise ValueError(f"{style.value} does not use interactive tutor chat")
        return {
            "method_structure": self.style_structures[style],
            "profile_adaptation": self._get_adaptation_instructions(profile),
        }

    # ============================================================
    # GENERATE LESSON
    # ============================================================

    def generate_lesson(
        self,
        topic: str,
        concept: str,
        style: TeachingStyle,
        profile: str,
        source_text: Optional[str] = None
    ) -> Dict:
        """
        Generate an adaptive lesson.

        The RAG source is passed directly to the LLM.
        The LLM decides how to teach that material according
        to the selected teaching style and ILS profile.
        """

        try:
            style = TeachingStyle(style)
        except (ValueError, TypeError):
            style = TeachingStyle.LECTURE

        lesson_content = self._generate_adaptive_content(
            topic=topic,
            concept=concept,
            style=style,
            profile=profile,
            source_text=source_text
        )

        return {
            "topic": topic,
            "concept": concept,
            "style": style.value,
            "profile": profile,
            "lesson": lesson_content,
            "structure": self.style_structures.get(
                style,
                self.style_structures[
                    TeachingStyle.LECTURE
                ]
            ),
        }

    # ============================================================
    # ADAPTIVE LLM GENERATION
    # ============================================================
    def _prepare_source_material(
        self,
        source_text: Optional[str]
    ) -> str:
        """
        Prepare the retrieved RAG material for the LLM.

        The source is kept intact but split into concise factual
        statements where possible.
        """

        if not source_text or not source_text.strip():
            return "No source material was provided."

        # Preserve the original source.
        text = source_text.strip()

        # Remove excessive whitespace.
        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        return "\n".join(
            f"- {line}"
            for line in lines
        )
    
    def _generate_adaptive_content(
        self,
        topic: str,
        concept: str,
        style: TeachingStyle,
        profile: str,
        source_text: Optional[str] = None
    ) -> str:
        """
        Generate a source-grounded adaptive lesson.

        The LLM may change HOW the source is taught,
        but must not introduce new factual content.
        """

        source = self._prepare_source_material(
            source_text
        )

        adaptation = self._get_adaptation_instructions(
            profile
        )

        style_structure = self.style_structures.get(
            style,
            self.style_structures[
                TeachingStyle.LECTURE
            ]
        )

        prompt = f"""
You are PedagogyIQ, an adaptive educational tutor.

Your job is to teach the learner the concept below.

TOPIC:
{topic}

CONCEPT:
{concept}

TEACHING STYLE:
{style.value}

TEACHING STYLE FLOW:
{style_structure}

LEARNER PROFILE:
{profile or "Not specified"}

LEARNER ADAPTATIONS:
{adaptation}

SOURCE MATERIAL:
{source}

==================================================
SOURCE-GROUNDING
==================================================

The SOURCE MATERIAL is a CLOSED KNOWLEDGE SET.

The source is the only factual authority for this lesson.

You may:
- paraphrase information from the source
- reorder information from the source
- simplify information from the source
- explain information already present in the source
- represent source information using tables or diagrams
- turn information already present in the source into a practice task

You MUST NOT:
- add facts from your general knowledge
- invent examples
- invent numbers
- invent code
- invent variables
- invent scenarios
- invent terminology
- introduce rules not present in the source
- create a new example to "make the lesson better"
- create additional facts to demonstrate the concept

If the source contains only one example, use that example.

If the source contains no example, do NOT create one.

If the source does not contain enough information for a
particular explanation or activity, leave that part out.

==================================================
ADAPTATION
==================================================

The learner profile controls HOW the material is presented.

The teaching style controls HOW the lesson flows.

Neither is allowed to introduce new factual information.

For a Visual learner:
Use diagrams, tables, code blocks, traces, or visual layouts
ONLY when they represent information already present in the source.

For an Active learner:
Include a small task, prediction, or interaction ONLY if it
can be completed using information already present in the source.

For a Sensing learner:
Emphasize concrete information and examples already present
in the source.

For a Reflective learner:
Include a short reflection based directly on the source.

For a Sequential learner:
Present the source information in a logical step-by-step order.

For a Global learner:
Show relationships and the bigger picture ONLY when supported
by the source.

For an Intuitive learner:
Highlight patterns and relationships that can be derived
directly from the source.

For a Verbal learner:
Use clear written explanations based on the source.

==================================================
TEACHING STYLE
==================================================

Lecture:
Deliver a coherent, structured mini-lecture with source-grounded examples
or analogies. Connect the ideas in sequence, pause for periodic understanding
questions, and close each explanation with a concise recap.

Project Method:
Guide the learner toward a concrete deliverable through ordered milestones.
Use only details supported by SOURCE MATERIAL, include a completion check,
and invite reflection. Do not stop at a generic objective or list of topics.

==================================================
OUTPUT
==================================================

Return ONLY the lesson in Markdown.

Do not repeat the topic or concept as a lesson title; the page
already displays it. Start directly with the selected method's
learning activity. Avoid standalone title headings and separator
lines.

Do not mention these instructions.

Do not mention that you are an AI.

Do not use a fixed universal lesson structure.

Make the selected teaching style visibly determine the lesson:
include its defining learner activity and its characteristic flow.
Do not satisfy the style by only adding a heading or changing the
tone. Use specific actions, questions, and outputs the learner can
complete from SOURCE MATERIAL. If source material is insufficient
for an activity, explain that limitation and adapt the activity
without adding factual content.

Keep the lesson approximately 200-300 words.

Avoid repetition.

Most importantly:

DO NOT ADD INFORMATION THAT IS NOT IN THE SOURCE.
"""

        if not self.use_local_llm:
            return self._fallback_lesson(
                topic,
                concept,
                style,
                profile,
                source
            )

        try:
            generated = self.llm.generate(
                prompt
            )

            if generated and generated.strip():
                return self._clean_model_output(generated)

        except Exception as exc:
            print(
                f"Local LLM lesson generation failed: {exc}"
            )

        return self._fallback_lesson(
            topic,
            concept,
            style,
            profile,
            source
        )

    @staticmethod
    def _clean_model_output(generated: str) -> str:
        """Remove common outer Markdown code fences emitted by chat models."""
        cleaned = generated.strip()
        lines = cleaned.splitlines()
        if lines and lines[0].strip().lower() in {"```", "```markdown", "```md"}:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()

    # ============================================================
    # SOURCE-GROUNDED FALLBACK
    # ============================================================

    def _fallback_lesson(
        self,
        topic: str,
        concept: str,
        style: TeachingStyle,
        profile: str,
        source: str
    ) -> str:
        """Provide a source-grounded fallback for the two supported methods."""
        activities = {
            TeachingStyle.LECTURE: (
                "## Let's build the idea\n\n"
                "Read the source in order. Identify its main idea and how each supporting point connects. "
                "Use the supplied example or analogy if one is present.\n\n"
                "## Check your understanding\n\n"
                "In your own words, what is the main idea, and which source detail supports it?"
            ),
            TeachingStyle.PROJECT: (
                "## Project deliverable\n\n"
                "Create a short guide that teaches **{concept}** using only the supplied material.\n\n"
                "1. Select the source's main idea and supporting details.\n"
                "2. Organize them into clear steps or labeled sections.\n"
                "3. Include an example only if it appears in the source.\n"
                "4. Check each statement in your guide against the source.\n\n"
                "**Reflect:** Which source detail was hardest to explain clearly?"
            ),
        }
        activity = activities[style].format(concept=concept)
        profile_note = f"\n\n**Learner profile:** {profile}" if profile else ""
        return (
            f"# {concept}\n\n**Teaching approach:** {style.value}{profile_note}\n\n"
            "> The local language model is unavailable, so this activity uses the retrieved material.\n\n"
            f"## Source Material\n\n{source}\n\n{activity}"
        )

    # ============================================================
    # CONCISE EXPLANATION
    # ============================================================

    def generate_explanation(
        self,
        concept: str,
        topic: str,
        rag_context: Optional[List[Dict]] = None,
        profile: Optional[str] = None
    ) -> str:
        """
        Generate a concise explanation.

        Kept as a separate lightweight method so existing
        code using this method continues to work.
        """

        source_parts = []

        if rag_context:
            for context in rag_context[:3]:
                if isinstance(context, dict):
                    content = context.get(
                        "content",
                        ""
                    )

                    if content:
                        source_parts.append(
                            content
                        )

        source = "\n\n".join(
            source_parts
        )

        if not source:
            source = (
                f"No retrieved source material is available "
                f"for {concept}."
            )

        prompt = f"""
Explain the following concept concisely.

TOPIC:
{topic}

CONCEPT:
{concept}

LEARNER PROFILE:
{profile or "Not specified"}

SOURCE:
{source}

Use only the information supported by the source.
Keep the explanation short and clear.
Return Markdown only.
"""

        if self.use_local_llm:
            try:
                result = self.llm.generate(
                    prompt
                )

                if result:
                    return result.strip()

            except Exception as exc:
                print(
                    f"Explanation generation failed: {exc}"
                )

        return (
            f"## {concept}\n\n"
            f"{source}"
        )


class ContentQualityChecker:
    """
    Lightweight validation of generated lesson content.
    """

    @staticmethod
    def check_content_quality(
        content: str
    ) -> Dict:
        """
        Return basic quality metrics.
        """

        if not content:
            return {
                "has_examples": False,
                "has_structure": False,
                "word_count": 0,
                "has_summary": False,
                "readability": "empty",
            }

        lower_content = content.lower()

        word_count = len(
            content.split()
        )

        return {
            "has_examples": (
                "example" in lower_content
                or "for instance" in lower_content
            ),

            "has_structure": (
                "##" in content
                or "```" in content
                or "|" in content
            ),

            "word_count": word_count,

            "has_summary": (
                "summary" in lower_content
                or "key takeaway" in lower_content
                or "takeaway" in lower_content
            ),

            "readability": (
                "good"
                if 100 <= word_count <= 700
                else "short"
                if word_count < 100
                else "long"
            ),
        }
