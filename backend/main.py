"""
PedagogyIQ Backend API
An AI/ML-driven adaptive learning system with dynamic teaching style modulation.

Architecture Components:
1. Learner Profiling (ILS)
2. Knowledge Graph (Concept prerequisites and mastery)
3. RL Agent (Teaching style selection)
4. RAG Pipeline (Document retrieval and augmentation)
5. Content Generator (LLM-based adaptive content)
6. Quiz Generator (Adaptive assessment)
7. Feedback Loop (Continuous adaptation)
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Any, Optional, Union
import random
import json
import os
import re
import time
import logging
import threading
import queue
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
from sqlalchemy import create_engine, func, inspect
from sqlalchemy.orm import sessionmaker
from models import (
    Base, User, LearnerProfile, LearningSession, QuizAttempt, Feedback,
    ConceptNode, ConceptMastery, GeneratedLesson, GeneratedQuiz, DocumentChunk,
    InteractiveLessonSession, CodingPracticeSession, StepwiseTutorSession,
)
import uuid
import hashlib


# Import custom modules
from learner_profiling import ILSProfiler, ILSProfile, TeachingStyleMatcher
from knowledge_graph import KnowledgeGraph, MasteryTracker
from rl_agent import StyleSelector
from rag_pipeline import RAGPipeline, DEFAULT_TRAINING_DATA, split_learning_material
from content_generator import ContentGenerator, TeachingStyle
from quiz_generator import QuizGenerator, QuizQuestion, QuizGenerationError
from llm_service import LLMService, task_config
from feedback_loop import AdaptationEngine, LearningFeedback
from lesson_generation import (
    INTERACTIVE_STYLES,
    SUPPORTED_TEACHING_STYLES,
    format_retrieved_sources,
    generate_interactive_lesson_turn,
    generate_lesson as generate_style_specific_lesson,
    generate_stepwise_tutor_reply,
    limit_tutor_sources,
    stepwise_curated_fallback,
    classify_uncertain_tutor_reply,
)
from tutor_state_machine import classify_reply_rules, transition_step
from requests.exceptions import RequestException
from coding_practice import (
    SandboxTimeout, SandboxUnavailable, generate_concept_guide, generate_questions as generate_coding_questions,
    run_test_cases,
)
from generation_jobs import BackgroundGenerationQueue, job_fingerprint_key


def _merge_lesson_context(topic_context: List[Dict[str, Any]], subject_context: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
    """Merge topic and subject retrieval without leaking weakly related concepts."""
    merged = list(topic_context)
    seen = {item.get("content") for item in merged}
    best_topic_score = max(
        (float(item.get("relevance_score", 0.0)) for item in topic_context),
        default=0.0,
    )
    floor = max(0.20, min(0.60, best_topic_score * 0.45))
    merged.extend(
        item for item in subject_context
        if item.get("content") not in seen
        and float(item.get("relevance_score", 0.0)) >= floor
    )
    merged.sort(key=lambda item: item.get("relevance_score", 0.0), reverse=True)
    return merged[:top_k]


# =====================================================================
# FastAPI Setup
# =====================================================================

# Lightweight persistence for the prototype. The schema in models.py can be
# moved to PostgreSQL later without changing the adaptive-learning modules.
DATABASE_PATH = Path(os.getenv("PEDAGOGYIQ_DB_PATH", str(Path(__file__).resolve().with_name("pedagogyiq.db")))).resolve()
DATABASE_URL = f"sqlite:///{DATABASE_PATH}"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
Base.metadata.create_all(bind=engine)
# Add the quiz link to databases created before this field existed. This is an
# additive SQLite migration; existing learner data and attempts are preserved.
with engine.begin() as connection:
    quiz_attempt_columns = {column["name"] for column in inspect(connection).get_columns("quiz_attempts")}
    if "quiz_id" not in quiz_attempt_columns:
        connection.exec_driver_sql("ALTER TABLE quiz_attempts ADD COLUMN quiz_id VARCHAR")
    document_chunk_columns = {column["name"] for column in inspect(connection).get_columns("document_chunks")}
    if "learner_id" not in document_chunk_columns:
        connection.exec_driver_sql("ALTER TABLE document_chunks ADD COLUMN learner_id INTEGER REFERENCES users(id)")
    if "material_id" not in document_chunk_columns:
        connection.exec_driver_sql("ALTER TABLE document_chunks ADD COLUMN material_id VARCHAR")
    if "is_user_supplied" not in document_chunk_columns:
        connection.exec_driver_sql("ALTER TABLE document_chunks ADD COLUMN is_user_supplied BOOLEAN NOT NULL DEFAULT 0")
    quiz_columns = {column["name"] for column in inspect(connection).get_columns("generated_quizzes")}
    quiz_migrations = {
        "status": "ALTER TABLE generated_quizzes ADD COLUMN status VARCHAR NOT NULL DEFAULT 'ready'",
        "is_outdated": "ALTER TABLE generated_quizzes ADD COLUMN is_outdated BOOLEAN NOT NULL DEFAULT 0",
        "material_fingerprint": "ALTER TABLE generated_quizzes ADD COLUMN material_fingerprint VARCHAR",
        "generation_progress": "ALTER TABLE generated_quizzes ADD COLUMN generation_progress JSON NOT NULL DEFAULT '{}'",
        "generation_config": "ALTER TABLE generated_quizzes ADD COLUMN generation_config JSON NOT NULL DEFAULT '{}'",
        "error_message": "ALTER TABLE generated_quizzes ADD COLUMN error_message TEXT",
    }
    for column_name, statement in quiz_migrations.items():
        if column_name not in quiz_columns:
            connection.exec_driver_sql(statement)
    coding_columns = {column["name"] for column in inspect(connection).get_columns("coding_practice_sessions")}
    coding_migrations = {
        "generation_status": "ALTER TABLE coding_practice_sessions ADD COLUMN generation_status VARCHAR NOT NULL DEFAULT 'ready'",
        "generation_progress": "ALTER TABLE coding_practice_sessions ADD COLUMN generation_progress JSON NOT NULL DEFAULT '{}'",
        "generation_config": "ALTER TABLE coding_practice_sessions ADD COLUMN generation_config JSON NOT NULL DEFAULT '{}'",
        "generation_error": "ALTER TABLE coding_practice_sessions ADD COLUMN generation_error TEXT",
    }
    for column_name, statement in coding_migrations.items():
        if column_name not in coding_columns:
            connection.exec_driver_sql(statement)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

app = FastAPI(
    title="PedagogyIQ API",
    version="2.0.0",
    description="Adaptive AI-driven learning system with dynamic teaching style selection"
)
tutor_model_status = {"status": "not_started", "model": None, "error": None}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# Global Component Initialization
# =====================================================================

# Load ILS questionnaire
ils_questions_data = [
    {"id":1,"text":"I understand something better after I","a":"try it out","b":"think it through","dimension":"AR"},
    {"id":2,"text":"I would rather be considered","a":"realistic","b":"innovative","dimension":"SI"},
    {"id":3,"text":"When I think about what I did yesterday, I am most likely to get","a":"a picture","b":"words","dimension":"VV"},
    {"id":4,"text":"I tend to","a":"understand details of a subject but may be fuzzy on its overall structure","b":"understand the overall structure but may be fuzzy on details","dimension":"SG"},
    {"id":5,"text":"When learning new material, I prefer to first","a":"try things out","b":"think about how it's going to work","dimension":"AR"},
    {"id":6,"text":"If I were a teacher, I would rather teach a course","a":"that deals with facts and real situations","b":"that deals with ideas and theories","dimension":"SI"},
    {"id":7,"text":"I prefer to get new information in","a":"pictures, diagrams, graphs, or maps","b":"written directions or verbal information","dimension":"VV"},
    {"id":8,"text":"Once I understand","a":"all the parts, I understand the whole thing","b":"the whole thing, I see how the parts fit","dimension":"SG"},
    {"id":9,"text":"In a study group working on difficult material, I am more likely to","a":"jump in and contribute ideas","b":"sit back and listen","dimension":"AR"},
    {"id":10,"text":"I find it easier","a":"to learn facts","b":"to learn concepts","dimension":"SI"},
    {"id":11,"text":"In a book with lots of pictures and charts, I am likely to","a":"look over the pictures and charts carefully","b":"focus on the written text","dimension":"VV"},
    {"id":12,"text":"When I solve math problems","a":"I usually work my way to the solutions one step at a time","b":"I often just see the solutions but then have to struggle to figure out the steps","dimension":"SG"},
    {"id":13,"text":"In classes I have taken","a":"I have usually gotten to know many of the students","b":"I have rarely gotten to know many of the students","dimension":"AR"},
    {"id":14,"text":"In reading nonfiction, I prefer","a":"something that teaches me new facts or tells me how to do something","b":"something that gives me new ideas to think about","dimension":"SI"},
    {"id":15,"text":"I like teachers who","a":"put a lot of diagrams on the board","b":"spend a lot of time explaining","dimension":"VV"},
    {"id":16,"text":"When I'm analyzing a story or a novel","a":"I think of the incidents and try to put them together to figure out the themes","b":"I just know what the themes are when I finish reading and then I have to go back and find the incidents that demonstrate them","dimension":"SG"},
    {"id":17,"text":"When I start a homework problem, I am more likely to","a":"start working on the solution immediately","b":"try to fully understand the problem first","dimension":"AR"},
    {"id":18,"text":"I prefer the idea of","a":"certainty","b":"theory","dimension":"SI"},
    {"id":19,"text":"I remember best","a":"what I see","b":"what I hear","dimension":"VV"},
    {"id":20,"text":"It is more important to me that an instructor","a":"lay out the material in clear sequential steps","b":"give me an overall picture and relate the material to other subjects","dimension":"SG"},
    {"id":21,"text":"I prefer to study","a":"in a group","b":"alone","dimension":"AR"},
    {"id":22,"text":"I am more likely to be considered","a":"careful about the details of my work","b":"creative about how to do my work","dimension":"SI"},
    {"id":23,"text":"When I get directions to a new place, I prefer","a":"a map","b":"written instructions","dimension":"VV"},
    {"id":24,"text":"I learn","a":"at a fairly regular pace. If I study hard, I'll get it","b":"in fits and starts. I'll be confused and then suddenly it all clicks","dimension":"SG"},
    {"id":25,"text":"I would rather first","a":"try things out","b":"think about how I'm going to do it","dimension":"AR"},
    {"id":26,"text":"When I am reading for enjoyment, I like writers who","a":"clearly say what they mean","b":"say things in creative, interesting ways","dimension":"SI"},
    {"id":27,"text":"When I see a diagram or sketch in class, I am most likely to remember","a":"the picture","b":"what the instructor said about it","dimension":"VV"},
    {"id":28,"text":"When considering a body of information, I am more likely to","a":"focus on details and miss the big picture","b":"try to understand the big picture before getting into the details","dimension":"SG"},
    {"id":29,"text":"I more easily remember","a":"something I have done","b":"something I have thought a lot about","dimension":"AR"},
    {"id":30,"text":"When I have to perform a task, I prefer to","a":"master one way of doing it","b":"come up with new ways of doing it","dimension":"SI"},
    {"id":31,"text":"When someone is showing me data, I prefer","a":"charts or graphs","b":"text summarizing the results","dimension":"VV"},
    {"id":32,"text":"When writing a paper, I am more likely to","a":"work on the beginning of the paper and progress forward","b":"work on different parts of the paper and then order them","dimension":"SG"},
    {"id":33,"text":"When I have to work on a group project, I first want to","a":"have group brainstorming where everyone contributes ideas","b":"brainstorm individually and then come to the group with my ideas","dimension":"AR"},
    {"id":34,"text":"I consider it higher praise to call someone","a":"sensible","b":"imaginative","dimension":"SI"},
    {"id":35,"text":"When I meet people at a party, I am more likely to remember","a":"what they looked like","b":"what they said about themselves","dimension":"VV"},
    {"id":36,"text":"When I am learning a new subject, I prefer to","a":"stay focused on that subject, learning as much about it as I can","b":"try to make connections between that subject and related subjects","dimension":"SG"},
    {"id":37,"text":"I am more likely to be seen as","a":"outgoing","b":"reserved","dimension":"AR"},
    {"id":38,"text":"I prefer courses that emphasize","a":"concrete material (facts, data)","b":"abstract material (concepts, theories)","dimension":"SI"},
    {"id":39,"text":"For entertainment, I would rather","a":"watch television","b":"read a book","dimension":"VV"},
    {"id":40,"text":"Some teachers start their lectures with an outline of what they will cover. Such outlines are","a":"somewhat helpful to me","b":"very helpful to me","dimension":"SG"},
    {"id":41,"text":"The idea of doing homework in groups, with one grade for the entire group,","a":"appeals to me","b":"does not appeal to me","dimension":"AR"},
    {"id":42,"text":"When I am doing long calculations,","a":"I tend to repeat all my steps and check my work carefully","b":"I find checking my work tiresome and have to force myself to do it","dimension":"SI"},
    {"id":43,"text":"I tend to picture places I have been","a":"easily and fairly accurately","b":"with difficulty and without much detail","dimension":"VV"},
    {"id":44,"text":"When solving problems in a group, I would rather","a":"think of the steps in the solution process","b":"think of the possible consequences or applications of the solution in a wide range of areas","dimension":"SG"},
]

# Initialize core components
style_selector = StyleSelector()
content_generator = ContentGenerator()
quiz_generator = QuizGenerator()
rag_pipeline = RAGPipeline()
adaptation_engine = AdaptationEngine()

# Initialize RAG with training data
for topic, docs in DEFAULT_TRAINING_DATA.items():
    rag_pipeline.add_training_data(topic, docs)

# Store for knowledge graphs per topic
knowledge_graphs = {}
mastery_trackers = {}

# Store learner sessions
learner_sessions = {}
quiz_sessions = {}


# =====================================================================
# Pydantic Request/Response Models
# =====================================================================

class ILSAnswersRequest(BaseModel):
    """Quiz answers submission. Accepts either [0,1,...] or {"1":"a", ...}."""
    answers: Union[List[int], Dict[str, Any]] = Field(..., description="44 binary answers or question-id keyed A/B answers")
    user_id: Optional[int] = None


class TestUserRequest(BaseModel):
    name: str = "Learner"


class TopicSelectRequest(BaseModel):
    """Topic selection request"""
    subject: str = "Python Programming"
    user_id: Optional[int] = None


class StyleSelectRequest(BaseModel):
    """Style selection request"""
    profile: str  # ILS profile string
    topic: str
    quiz_score: Optional[float] = None
    time_on_task: Optional[float] = None
    re_reads: Optional[int] = None
    current_style_index: Optional[int] = None


class LessonGenerateRequest(BaseModel):
    """Lesson generation request"""
    topic: str
    style: str
    profile: str  # ILS profile string
    source_text: Optional[str] = None
    fs_profile: Optional[Dict[str, float]] = None
    user_id: Optional[int] = None


class LessonChatRequest(BaseModel):
    session_id: Optional[str] = None
    lesson_id: Optional[str] = None
    message: str = Field(..., min_length=1, max_length=3000)
    user_id: Optional[int] = None


class StepwiseTutorMessageRequest(BaseModel):
    learner_id: Optional[int] = None
    session_id: Optional[str] = None
    lesson_id: Optional[str] = None
    topic: str = Field(..., min_length=1, max_length=160)
    style: str = Field(default="Lecture", min_length=1)
    message: str = Field(default="", max_length=3000)
    source_text: str = Field(default="", max_length=50000)
    profile: str = ""
    fs_profile: Dict[str, float] = Field(default_factory=dict)
    subject: str = "Python Programming"


class ChatSessionActionRequest(BaseModel):
    user_id: Optional[int] = None


class CodingSessionCreateRequest(BaseModel):
    subject: str = Field(..., min_length=1, max_length=120)
    topic: str = Field(..., min_length=1, max_length=160)
    profile: str = Field(default="", max_length=200)
    fs_profile: Dict[str, float] = Field(default_factory=dict)
    source_text: str = Field(default="", max_length=50000)
    user_id: Optional[int] = None


class CodingRunRequest(BaseModel):
    source_code: str = Field(..., min_length=1, max_length=20000)
    elapsed_seconds: float = Field(default=0, ge=0, le=86400)
    user_id: Optional[int] = None


class CodingTutorRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    source_code: str = Field(default="", max_length=20000)
    user_id: Optional[int] = None


class CodingHintRequest(BaseModel):
    source_code: str = Field(default="", max_length=20000)
    user_id: Optional[int] = None


class CodingSessionActionRequest(BaseModel):
    user_id: Optional[int] = None


class StyleSpecificLessonRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    teaching_style: str = Field(..., min_length=1)
    fs_profile: Dict[str, float]
    rag_context: str = ""
    user_id: Optional[int] = None


class QuizGenerateRequest(BaseModel):
    """Quiz generation request"""
    lesson: str = ""
    topic: str
    subject: str = ""
    concept: str = ""
    profile: str = ""
    fs_profile: Dict[str, float] = Field(default_factory=dict)
    teaching_style: str = ""
    count: int = Field(default=4, ge=1, le=10)
    user_id: Optional[int] = None
    lesson_id: Optional[str] = None
    retry: bool = False


class QuizSubmitRequest(BaseModel):
    """Score a persisted quiz by its id and saved answer key."""
    quiz_id: str
    answers: Dict[str, int]
    user_id: Optional[int] = None
    profile: str = ""
    style: str = ""
    topic: str = ""
    time_on_task: float = Field(default=0, ge=0, le=86400)
    re_reads: int = Field(default=0, ge=0)
    engagement_level: Optional[float] = Field(default=4, ge=1, le=5)
    satisfaction_rating: Optional[float] = Field(default=4, ge=1, le=5)


class FeedbackRequestModel(BaseModel):
    """Feedback submission"""
    profile: str
    style: str
    topic: str
    quiz_score: float
    time_on_task: float
    re_reads: int
    engagement_level: Optional[float] = None
    satisfaction_rating: Optional[float] = None

    quiz_id: Optional[str] = None
    answers: Optional[Dict[str, int]] = None
    user_id: Optional[int] = None

# =====================================================================
# API Endpoints
# =====================================================================

@app.get("/api/health")
def health():
    """Health check endpoint"""
    return {
        "status": "ok",
        "service": "PedagogyIQ API",
        "version": "2.0.0",
        "tutor_model": dict(tutor_model_status),
        "components": [
            "Learner Profiling (ILS)",
            "Knowledge Graph",
            "RL Agent (Style Selection)",
            "RAG Pipeline",
            "Content Generator",
            "Quiz Generator",
            "Project Coding Practice (Docker Sandbox)",
            "Feedback Loop"
        ]
    }


@app.get("/api/ils/questions")
def get_ils_questions():
    """Get 44-item ILS questionnaire"""
    return {
        "count": len(ils_questions_data),
        "questions": ils_questions_data
    }


def _ils_profile_response(profile: ILSProfile) -> Dict[str, Any]:
    """Build the frontend profile payload from calculated or stored ILS scores."""
    interpretations = ILSProfiler.interpret_profile(profile)
    recommendations = TeachingStyleMatcher.recommend_styles(profile, top_n=3)
    raw_scores = {"AR": profile.ar, "SI": profile.si, "VV": profile.vv, "SG": profile.sg}
    dimension_meta = {
        "AR": ("Active / Reflective", "Active", "Reflective"),
        "SI": ("Sensing / Intuitive", "Sensing", "Intuitive"),
        "VV": ("Visual / Verbal", "Visual", "Verbal"),
        "SG": ("Sequential / Global", "Sequential", "Global"),
    }
    ui_profile = {}
    for key, (label, pole_a, pole_b) in dimension_meta.items():
        raw = raw_scores[key]
        normalized = round(-raw / 11.0, 3)
        dominant = pole_a if raw < 0 else pole_b
        strength = "Balanced" if abs(raw) < 3 else "Moderate" if abs(raw) < 5 else "Strong"
        ui_profile[key] = {
            "label": label,
            "raw": raw,
            "normalized": normalized,
            "dominant": dominant,
            "strengthLabel": f"{strength} {label}",
            "interpretation": interpretations[key],
        }
    dimensions = {
        key: {
            "dominant": values["dominant"],
            "strength": values["strengthLabel"].split(" ", 1)[0],
            "normalized": values["normalized"],
        }
        for key, values in ui_profile.items()
    }
    return {
        "profile": profile.get_profile_string(),
        "ar_score": profile.ar,
        "si_score": profile.si,
        "vv_score": profile.vv,
        "sg_score": profile.sg,
        "normalized_scores": profile.get_normalized_scores(),
        "strength_descriptions": profile.get_strength_descriptions(),
        "interpretations": interpretations,
        "recommended_styles": recommendations,
        "ui_profile": ui_profile,
        "dimensions": dimensions,
        "profile_vector": [ui_profile[key]["normalized"] for key in ("AR", "SI", "VV", "SG")],
    }


@app.post("/api/users/test")
def create_test_user(request: TestUserRequest):
    """Reuse a named learner, or create a new record when no name matches."""
    supplied_name = request.name.strip()
    name = supplied_name or "Learner"
    db = SessionLocal()
    try:
        if supplied_name:
            existing_user = (
                db.query(User)
                .join(LearnerProfile)
                .filter(
                    func.lower(User.name) == supplied_name.lower(),
                    LearnerProfile.quiz_completed.is_(True),
                )
                .order_by(LearnerProfile.last_updated.desc(), User.id.desc())
                .first()
            )
            if existing_user is not None:
                saved = existing_user.profile
                profile_data = _ils_profile_response(ILSProfile(
                    saved.ar_score, saved.si_score, saved.vv_score, saved.sg_score
                ))
                return {
                    "user_id": existing_user.id,
                    "name": existing_user.name,
                    "existing": True,
                    "profile": profile_data,
                }

            # Reuse an unfinished named learner too, so retrying name entry
            # does not create another row; they still complete the assessment.
            existing_user = (
                db.query(User)
                .filter(func.lower(User.name) == supplied_name.lower())
                .order_by(User.id.desc())
                .first()
            )
            if existing_user is not None:
                return {
                    "user_id": existing_user.id,
                    "name": existing_user.name,
                    "existing": True,
                    "profile": None,
                }

        user = User(email=f"test-{uuid.uuid4().hex}@pedagogyiq.local", name=name)
        db.add(user)
        db.commit()
        db.refresh(user)
        return {"user_id": user.id, "name": user.name, "existing": False, "profile": None}
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Could not save test user: {e}")
    finally:
        db.close()


@app.post("/api/ils/profile")
def calculate_ils_profile(request: ILSAnswersRequest):
    """Calculate ILS profile from quiz answers"""
    try:
        # Normalize UI answers to the binary format expected by the profiler.
        if isinstance(request.answers, dict):
            normalized_answers = []
            for question in ils_questions_data:
                value = request.answers.get(str(question["id"]), request.answers.get(question["id"]))
                if value is None:
                    raise ValueError(f"Missing answer for question {question['id']}")
                if isinstance(value, str):
                    value = 1 if value.lower() == "b" else 0 if value.lower() == "a" else int(value)
                normalized_answers.append(int(value))
        else:
            normalized_answers = [int(value) for value in request.answers]

        if len(normalized_answers) != 44 or any(value not in (0, 1) for value in normalized_answers):
            raise ValueError("Expected 44 answers using 0=A and 1=B")

        # Calculate profile
        profile = ILSProfiler.calculate_profile(normalized_answers)

        if request.user_id is not None:
            db = SessionLocal()
            try:
                user = db.get(User, request.user_id)
                if user is None:
                    raise HTTPException(status_code=404, detail="Test user not found")
                learner_profile = db.query(LearnerProfile).filter_by(user_id=user.id).first()
                if learner_profile is None:
                    learner_profile = LearnerProfile(user_id=user.id)
                    db.add(learner_profile)
                learner_profile.ar_score = profile.ar
                learner_profile.si_score = profile.si
                learner_profile.vv_score = profile.vv
                learner_profile.sg_score = profile.sg
                learner_profile.profile_category = profile.get_profile_string()
                learner_profile.quiz_completed = True
                db.commit()
            except HTTPException:
                db.rollback()
                raise
            except Exception as e:
                db.rollback()
                raise HTTPException(status_code=500, detail=f"Could not save learner profile: {e}")
            finally:
                db.close()
        
        return _ils_profile_response(profile)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/topic/select")
def select_topic(request: TopicSelectRequest):
    """Select next learning topic based on knowledge graph"""
    try:
        # Initialize or get knowledge graph for topic
        if request.subject not in knowledge_graphs:
            kg = KnowledgeGraph(request.subject)
            knowledge_graphs[request.subject] = kg
        else:
            kg = knowledge_graphs[request.subject]
        
        # Learner mastery is durable and learner-specific; rebuild the display
        # tracker from SQLite so a completed cycle is visible on the next visit.
        tracker_key = (request.subject, request.user_id)
        if request.user_id is not None:
            db = SessionLocal()
            try:
                if db.get(User, request.user_id) is None:
                    raise HTTPException(status_code=404, detail="Learner not found")
                tracker = _load_mastery_tracker(db, request.subject, request.user_id)
            finally:
                db.close()
        else:
            tracker = mastery_trackers.setdefault(tracker_key, MasteryTracker())
        ready_concepts = tracker.get_next_recommended_concepts(kg)
        
        if not ready_concepts:
            next_topic = kg.get_concepts()[0] if kg.get_concepts() else request.subject
        else:
            next_topic = ready_concepts[0]
        
        graph_data = kg.get_graph_structure()
        for node in graph_data["nodes"]:
            node["mastery"] = tracker.get_mastery(node["id"])
        return {
            "subject": request.subject, "topic": next_topic,
            "prerequisites": kg.get_prerequisites(next_topic),
            "graph": graph_data, "learning_path": kg.get_learning_path(next_topic)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def _load_mastery_tracker(db, subject: str, user_id: int) -> MasteryTracker:
    """Restore a learner's concept mastery for one subject from SQLite."""
    tracker = MasteryTracker()
    rows = (
        db.query(ConceptNode, ConceptMastery)
        .join(ConceptMastery, ConceptMastery.concept_id == ConceptNode.id)
        .filter(ConceptMastery.user_id == user_id, ConceptNode.topic_name == subject)
        .all()
    )
    for node, saved_mastery in rows:
        tracker.mastery_scores[node.concept_name] = saved_mastery.mastery_score
        tracker.attempt_counts[node.concept_name] = saved_mastery.attempts
        tracker.correct_attempts[node.concept_name] = saved_mastery.correct_attempts
    mastery_trackers[(subject, user_id)] = tracker
    return tracker


@app.post("/api/style/select")
def select_style(request: StyleSelectRequest):
    """Select optimal teaching style based on learner profile"""
    try:
        # Select style using RL agent
        selected_style = style_selector.select_style_for_learner(
            profile=request.profile,
            topic=request.topic,
            quiz_score=request.quiz_score,
            time_on_task=request.time_on_task,
            re_reads=request.re_reads,
            current_style_index=request.current_style_index
        )
        
        # Get recommendations
        recommendations = style_selector.get_style_recommendations()
        
        # Build a compact 8D state for the UI/demo: four normalized ILS dimensions
        # plus quiz score, time-on-task, re-reads, and current-style index.
        try:
            parts = request.profile.split("-")
            labels = {
                "Active": -1.0, "Reflective": 1.0,
                "Sensing": -1.0, "Intuitive": 1.0,
                "Visual": -1.0, "Verbal": 1.0,
                "Sequential": -1.0, "Global": 1.0,
            }
            profile_state = [labels.get(x, 0.0) for x in parts[:4]]
            while len(profile_state) < 4:
                profile_state.append(0.0)
        except Exception:
            profile_state = [0.0, 0.0, 0.0, 0.0]
        state = profile_state + [
            float(request.quiz_score or 0.0),
            min(1.0, float(request.time_on_task or 0.0) / 60.0),
            min(1.0, float(request.re_reads or 0) / 5.0),
            min(1.0, float(request.current_style_index or 0) / max(1, len(style_selector.TEACHING_STYLES) - 1)),
        ]
        return {
            "style": selected_style,
            "recommendations": recommendations,
            "state": state,
            "reason": "Selected from the learner context using the contextual bandit.",
            "explanation": f"The system selected {selected_style} for the {request.topic} topic based on the current learner profile and performance signals.",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/lesson")
def generate_style_specific_lesson_endpoint(request: StyleSpecificLessonRequest):
    """Generate a lesson with an explicit method-specific Ollama system prompt."""
    try:
        lesson_text = generate_style_specific_lesson(
            topic=request.topic,
            teaching_style=request.teaching_style,
            fs_profile=request.fs_profile,
            rag_context=request.rag_context,
        )
        lesson_id = _store_lesson(
            topic=request.topic,
            teaching_style=request.teaching_style,
            learner_profile=None,
            fs_profile=request.fs_profile,
            source_context=request.rag_context,
            retrieved_sources=[],
            content=lesson_text,
            user_id=request.user_id,
        )
        return {
            "lesson_id": lesson_id,
            "topic": request.topic,
            "teaching_style": request.teaching_style,
            "lesson": lesson_text,
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach local Ollama at http://localhost:11434: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/lesson/generate")
def generate_lesson(request: LessonGenerateRequest):
    """Generate adaptive lesson content"""
    try:
        request_started = time.perf_counter()
        # Reject unknown methods instead of silently changing the learner's choice.
        if request.style not in SUPPORTED_TEACHING_STYLES:
            raise HTTPException(
                status_code=422,
                detail="Choose one of: " + ", ".join(SUPPORTED_TEACHING_STYLES),
            )
        selected_style = TeachingStyle(request.style)
        # Retrieve context using RAG
        # Add user-provided learning material to the RAG knowledge base
        retrieval_started = time.perf_counter()
        _persist_learner_material(
            request.user_id, request.topic, request.source_text or "",
        )
        rag_pipeline.add_source_text(
            topic=request.topic,
            source_text=request.source_text or "",
            source="User-provided learning material",
        )

        # Retrieve relevant context from the user's material
        retrieval_query = " ".join(part for part in (request.topic, (request.source_text or "")[:2000]) if part)
        subject = next(
            (name for name, graph in knowledge_graphs.items() if request.topic in graph.get_concepts()),
            None,
        )
        rag_context = rag_pipeline.retrieve_context(query=retrieval_query, topic=request.topic, top_k=3)
        if subject and subject != request.topic:
            subject_context = rag_pipeline.retrieve_context(query=retrieval_query, topic=subject, top_k=3)
            rag_context = _merge_lesson_context(rag_context, subject_context)

        # Keep source IDs and relevance metadata in the prompt for traceable citations.
        context_text = format_retrieved_sources(rag_context)
        retrieval_ms = round((time.perf_counter() - retrieval_started) * 1000, 1)

        # Use signed ILS preferences to build a style-specific local Ollama prompt.
        fs_profile = request.fs_profile or _fs_profile_from_string(request.profile)
        generation_started = time.perf_counter()
        try:
            if selected_style.value in INTERACTIVE_STYLES:
                lesson_text = generate_interactive_lesson_turn(
                    topic=request.topic,
                    teaching_style=selected_style.value,
                    fs_profile=fs_profile,
                    rag_context=context_text,
                    conversation=[],
                    learner_message="",
                )
                if selected_style.value == "Lecture" and lesson_text and not lesson_text.rstrip().endswith("?"):
                    lesson_text += (
                        f"\n\n**Check your understanding:** Can you explain one key idea about "
                        f"{request.topic} in your own words?"
                    )
            else:
                lesson_text = generate_style_specific_lesson(
                    topic=request.topic,
                    teaching_style=selected_style.value,
                    fs_profile=fs_profile,
                    rag_context=context_text,
                )
            result = {
                "topic": request.topic,
                "concept": request.topic,
                "style": selected_style.value,
                "profile": request.profile,
                "lesson": lesson_text,
                "interactive": selected_style.value in INTERACTIVE_STYLES,
            }
        except RequestException:
            # Keep the app usable when the local Ollama service is not running.
            result = content_generator.generate_lesson(
                topic=request.topic,
                concept=request.topic,
                style=selected_style,
                profile=request.profile,
                source_text=context_text,
            )
        generation_ms = round((time.perf_counter() - generation_started) * 1000, 1)

        result["rag_context"] = rag_context
        result["retrieved_chunks"] = len(rag_context)
        result["interactive"] = selected_style.value in INTERACTIVE_STYLES
        persistence_started = time.perf_counter()
        result["lesson_id"] = _store_lesson(
            topic=request.topic,
            teaching_style=selected_style.value,
            learner_profile=request.profile,
            fs_profile=fs_profile,
            source_context=context_text,
            retrieved_sources=rag_context,
            content=result["lesson"],
            user_id=request.user_id,
        )
        if result["interactive"]:
            chat_session = _create_interactive_session(
                lesson_id=result["lesson_id"],
                user_id=request.user_id,
                style=selected_style.value,
                opening_message=result["lesson"],
            )
            result["chat_session_id"] = chat_session.id
            result["chat_messages"] = chat_session.messages
            result["chat_progress"] = chat_session.progress
            result["chat_status"] = chat_session.status
        persistence_ms = round((time.perf_counter() - persistence_started) * 1000, 1)
        result["timings_ms"] = {
            "retrieval": retrieval_ms,
            "generation": generation_ms,
            "persistence": persistence_ms,
            "total": round((time.perf_counter() - request_started) * 1000, 1),
        }

        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def _stepwise_template_reply(
    topic: str,
    style: str,
    profile: str,
    fs_profile: Dict[str, float],
    sources: List[Dict[str, Any]],
    step: int,
    mode: str,
    learner_message: str = "",
    learner_example: str = "",
    previous_explanation: str = "",
) -> str:
    """Use authored instructional content when model generation or validation fails."""
    return stepwise_curated_fallback(
        topic, step, mode, learner_message, learner_example, previous_explanation, style,
    )


def _generate_stepwise_reply(
    topic: str,
    style: str,
    profile: str,
    fs_profile: Dict[str, float],
    source_context: str,
    sources: List[Dict[str, Any]],
    step: int,
    mode: str,
    learner_message: str = "",
    learner_example: str = "",
    previous_explanation: str = "",
    retry_count: int = 0,
    conversation: Optional[List[Dict[str, Any]]] = None,
    stream_callback=None,
) -> str:
    try:
        reply = generate_stepwise_tutor_reply(
            topic=topic, teaching_style=style, fs_profile=fs_profile,
            rag_context=source_context, step=step, learner_message=learner_message,
            previous_explanation=previous_explanation, learner_example=learner_example,
            retry_count=retry_count, mode=mode, conversation=conversation or [],
            stream_callback=stream_callback,
        )
    except Exception as exc:
        logging.warning("Stepwise tutor generation failed; using authored tutor fallback: %s", exc)
        reply = _stepwise_template_reply(
            topic=topic, style=style, profile=profile, fs_profile=fs_profile,
            sources=sources, step=step, mode=mode, learner_message=learner_message,
            learner_example=learner_example, previous_explanation=previous_explanation,
        )
    if step == 1 and mode == "initial" and not re.search(
        r"\b(?:what|how)\b.{0,50}\b(?:already )?(?:understand|know|learned)\b|\btell me what you know\b",
        reply,
        re.I | re.S,
    ):
        logging.info("Step 1 model response did not ask about prior understanding; using the step template")
        reply = _stepwise_template_reply(
            topic=topic, style=style, profile=profile, fs_profile=fs_profile,
            sources=sources, step=1, mode=mode, learner_message=learner_message,
            learner_example=learner_example, previous_explanation=previous_explanation,
        )
    if step == 3 and mode in {"initial", "ask_for_example", "hint_example"}:
        supplied_example = (
            "```" in reply
            or bool(re.search(r"`[^`]+`", reply))
            or bool(re.search(r"\b(?:for example|for instance|e\.g\.|suppose|here is an example|one example is|example:|an example (?:could|might|would)|consider (?:another )?example)\b", reply, re.I))
            or bool(re.search(r"\b[A-Za-z_]\w*\s*=\s*(?:\d|['\"])", reply))
        )
        if supplied_example:
            logging.info("Step 3 model response included an example; using the learner prompt template instead")
            reply = _stepwise_template_reply(
                topic=topic, style=style, profile=profile, fs_profile=fs_profile,
                sources=sources, step=3, mode=mode, learner_message=learner_message,
                learner_example=learner_example, previous_explanation=previous_explanation,
            )
    return reply


def _repair_legacy_stepwise_history(session: StepwiseTutorSession, lesson_record: GeneratedLesson) -> bool:
    """Replace old source-dump tutor turns when an existing chat session is resumed."""
    messages = list(session.messages or [])
    changed = False
    for index, item in enumerate(messages):
        if not isinstance(item, dict) or item.get("role") != "assistant":
            continue
        content = str(item.get("content") or "")
        legacy_dump = re.search(
            r"your study material says:|which part would you like to explain in your own words\?",
            content,
            re.I,
        )
        broken_math = re.search(r"\\\[|\\begin\{bmatri", content, re.I)
        if not legacy_dump and not broken_math:
            continue

        step = int(item.get("step") or session.current_step or 1)
        previous_learner = next(
            (str(previous.get("content") or "") for previous in reversed(messages[:index])
             if isinstance(previous, dict) and previous.get("role") == "user"),
            "",
        )
        learner_example = str((session.state or {}).get("learner_example", ""))
        replacement = stepwise_curated_fallback(
            lesson_record.topic_name, step, "initial", previous_learner,
            learner_example, "", lesson_record.teaching_style,
        )
        messages[index] = {**item, "content": replacement}
        changed = True

    if changed:
        session.messages = messages
        lesson_record.content = "\n\n".join(
            f"{str(item.get('role', 'tutor')).capitalize()}: {item.get('content', '')}"
            for item in messages if isinstance(item, dict)
        )
        session.updated_at = datetime.utcnow()
    return changed


def _stepwise_payload(session: StepwiseTutorSession, lesson_record: GeneratedLesson) -> Dict[str, Any]:
    state = dict(session.state or {})
    return {
        "session_id": session.id,
        "quiz_id": state.get("quiz_id"),
        "lesson_id": lesson_record.id,
        "learner_id": session.user_id,
        "topic": lesson_record.topic_name,
        "style": lesson_record.teaching_style,
        "profile": lesson_record.learner_profile or "",
        "fs_profile": lesson_record.fs_profile or {},
        "source_context": lesson_record.source_context or "",
        "sources": lesson_record.retrieved_sources or [],
        "messages": session.messages or [],
        "current_step": session.current_step,
        "retry_count": int((session.retry_counts or {}).get(str(session.current_step), 0)),
        "retry_counts": session.retry_counts or {},
        "awaiting_choice": bool(state.get("awaiting_choice", False)),
        "finished": session.status == "completed",
        "status": session.status,
    }


def _stepwise_tutor_message(request: StepwiseTutorMessageRequest, stream_callback=None):
    """Start or continue a persisted, four-step deterministic tutor conversation."""
    if request.style not in SUPPORTED_TEACHING_STYLES:
        raise HTTPException(status_code=422, detail="Choose one of: " + ", ".join(SUPPORTED_TEACHING_STYLES))
    db = SessionLocal()
    try:
        quiz_id_for_lesson = None
        user = db.get(User, request.learner_id) if request.learner_id is not None else None
        if request.learner_id is not None and user is None:
            raise HTTPException(status_code=404, detail="Learner not found")

        if request.session_id:
            session = db.get(StepwiseTutorSession, request.session_id)
            if session is None:
                raise HTTPException(status_code=404, detail="Tutor session not found")
            if session.user_id is not None and session.user_id != request.learner_id:
                raise HTTPException(status_code=404, detail="Tutor session not found")
            lesson_record = db.get(GeneratedLesson, session.lesson_id)
            if lesson_record is None:
                raise HTTPException(status_code=404, detail="Lesson not found")
            repaired_legacy_turns = _repair_legacy_stepwise_history(session, lesson_record)
            if request.lesson_id and request.lesson_id != lesson_record.id:
                raise HTTPException(status_code=404, detail="Tutor session not found")
            if session.status == "completed":
                if repaired_legacy_turns:
                    db.commit()
                    db.refresh(session)
                return {**_stepwise_payload(session, lesson_record), "reply": "This lesson is complete. Continue to your quiz when you are ready."}
            if not request.message.strip():
                raise HTTPException(status_code=422, detail="A learner reply is required to continue the session")

            topic = lesson_record.topic_name
            style = lesson_record.teaching_style
            profile = lesson_record.learner_profile or ""
            fs_profile = lesson_record.fs_profile or _fs_profile_from_string(profile)
            sources = list(lesson_record.retrieved_sources or [])
            source_context = lesson_record.source_context or ""
            conversation = list(session.messages or [])
            prior_step = session.current_step
            state = dict(session.state or {})
            retry_counts = dict(session.retry_counts or {str(i): 0 for i in range(1, 5)})
            classification = classify_reply_rules(request.message)
            if session.current_step == 2 and classification == "restatement":
                try:
                    classification = classify_uncertain_tutor_reply(request.message, session.current_step)
                except Exception as exc:
                    logging.warning("Learner understanding could not be classified by Ollama: %s", exc)
                    classification = "restatement"
            if session.current_step == 3 and classification == "substantive":
                describes_example = bool(re.search(
                    r"\b(?:i\s+(?:could|would|can)|for example|such as|named|when|store|keep|track|record|list of|array of)\b|```|[A-Za-z_]\w*\s*=",
                    request.message, re.I,
                ))
                if describes_example:
                    classification = "example"
                else:
                    try:
                        classification = classify_uncertain_tutor_reply(request.message, session.current_step)
                    except Exception as exc:
                        logging.warning("Learner example could not be classified by Ollama: %s", exc)
                        classification = "off_topic"
            if classification is None:
                try:
                    classification = classify_uncertain_tutor_reply(request.message, session.current_step)
                except Exception as exc:
                    logging.warning("Uncertain tutor reply could not be classified by Ollama: %s", exc)
                    classification = "substantive"
            transition = transition_step(
                session.current_step, retry_counts, classification,
                awaiting_choice=bool(state.get("awaiting_choice", False)),
            )
            next_step = int(transition["current_step"])
            retry_counts = dict(transition["retry_counts"])
            state["awaiting_choice"] = bool(transition["awaiting_choice"])
            learner_example = str(state.get("learner_example", ""))
            if session.current_step == 1 and transition.get("evaluate_step1"):
                state["step1_answer"] = request.message.strip()
            if session.current_step == 3 and transition["action"] == "advance":
                learner_example = request.message.strip()
                state["learner_example"] = learner_example

            action = str(transition["action"])
            if transition["finished"]:
                reply = "Yes, that makes sense. The lesson is complete. Continue to the quiz when you are ready."
                session.status = "completed"
                session.completed_at = datetime.utcnow()
                if stream_callback:
                    stream_callback({"type": "token", "text": reply})
            elif action == "offer_choice":
                reply = "We have tried three different explanations. Would you like to continue to the next step or go back one step? Reply â€œcontinueâ€ or â€œgo back.â€"
                if stream_callback:
                    stream_callback({"type": "token", "text": reply})
            else:
                mode_by_action = {
                    "step1_to_step2": "step1_to_step2",
                    "reexplain": "reexplain",
                    "hint_example": "hint_example",
                    "ask_for_example": "ask_for_example",
                    "check_understanding": "check_understanding",
                    "respond_and_check": "respond_and_check",
                }
                mode = mode_by_action.get(action, "initial")
                explain_message = request.message.strip()
                if action == "step1_to_step2" and not transition.get("evaluate_step1"):
                    mode = "initial"
                    explain_message = ""
                previous_explanation = dict(state.get("previous_explanations", {})).get(str(next_step), "")
                reply = _generate_stepwise_reply(
                    topic=topic, style=style, profile=profile, fs_profile=fs_profile,
                    source_context=source_context, sources=sources, step=next_step, mode=mode,
                    learner_message=explain_message, learner_example=learner_example,
                    previous_explanation=previous_explanation,
                    retry_count=retry_counts.get(str(next_step), 0), conversation=conversation,
                    stream_callback=stream_callback,
                )
                if action == "reexplain" and transition.get("offer_choice"):
                    choice_prompt = "\n\nWe have tried three different explanations. Would you like to continue or go back one step? Reply continue or go back."
                    reply += choice_prompt
                    if stream_callback:
                        stream_callback({"type": "append", "text": choice_prompt})
                if action in {"step1_to_step2", "reexplain"} or next_step == 4:
                    explanations = dict(state.get("previous_explanations", {}))
                    explanations[str(next_step)] = reply
                    state["previous_explanations"] = explanations

            session.current_step = next_step
            session.retry_counts = retry_counts
            session.state = state
            new_messages = conversation + [
                {"role": "user", "content": request.message.strip(), "step": prior_step},
                {"role": "assistant", "content": reply, "step": next_step},
            ]
            session.messages = new_messages
            lesson_record.content = "\n\n".join(
                f"{item['role'].capitalize()}: {item.get('content', '')}"
                for item in new_messages
            )
            db.commit()
            db.refresh(session)
            return {**_stepwise_payload(session, lesson_record), "reply": reply}

        if request.lesson_id:
            lesson_record = db.get(GeneratedLesson, request.lesson_id)
            if lesson_record is None or (request.learner_id is not None and lesson_record.user_id not in (None, request.learner_id)):
                raise HTTPException(status_code=404, detail="Lesson not found")
            if lesson_record.topic_name != request.topic or lesson_record.teaching_style != request.style:
                raise HTTPException(status_code=422, detail="Topic and style must match the selected lesson")
            existing_session = db.query(StepwiseTutorSession).filter_by(lesson_id=lesson_record.id).first()
            if existing_session:
                return {**_stepwise_payload(existing_session, lesson_record), "reply": (existing_session.messages or [{}])[-1].get("content", "")}
            topic = lesson_record.topic_name
            style = lesson_record.teaching_style
            profile = request.profile or lesson_record.learner_profile or ""
            fs_profile = request.fs_profile or lesson_record.fs_profile or _fs_profile_from_string(profile)
            sources = list(lesson_record.retrieved_sources or [])
            source_context = lesson_record.source_context or ""
            learner_id = request.learner_id if request.learner_id is not None else lesson_record.user_id
        else:
            if request.message.strip():
                raise HTTPException(status_code=422, detail="The first tutor message must be empty")
            topic = request.topic.strip()
            style = request.style
            profile = request.profile
            fs_profile = request.fs_profile or _fs_profile_from_string(profile)
            learner_id = request.learner_id
            if learner_id is not None and not user:
                raise HTTPException(status_code=404, detail="Learner not found")
            _persist_learner_material(learner_id, topic, request.source_text, db=db)
            db.commit()
            rag_pipeline.add_source_text(
                topic=topic, source_text=request.source_text,
                source="User-provided learning material",
            )
            retrieval_query = " ".join(part for part in (topic, request.source_text[:2000]) if part)
            subject = next((name for name, graph in knowledge_graphs.items() if topic in graph.get_concepts()), request.subject)
            sources = rag_pipeline.retrieve_context(query=retrieval_query, topic=topic, top_k=3)
            if subject and subject != topic:
                subject_sources = rag_pipeline.retrieve_context(query=retrieval_query, topic=subject, top_k=3)
                sources = _merge_lesson_context(sources, subject_sources)
            sources = limit_tutor_sources(sources)
            source_context = format_retrieved_sources(sources)
            if not profile and learner_id is not None:
                saved_profile = db.query(LearnerProfile).filter_by(user_id=learner_id).first()
                if saved_profile:
                    profile = saved_profile.profile_category or ""
                    fs_profile = {
                        "AR": saved_profile.ar_score / 11.0,
                        "SI": saved_profile.si_score / 11.0,
                        "VV": saved_profile.vv_score / 11.0,
                        "SG": saved_profile.sg_score / 11.0,
                    }

        sources = limit_tutor_sources(sources)
        source_context = format_retrieved_sources(sources) or source_context

        if request.session_id:
            quiz_id_for_lesson = (session.state or {}).get("quiz_id")
        elif request.style.casefold() != "project method":
            # Queue material-only assessment before the high-priority tutor turn.
            # The shared LLM queue lets the tutor run after the current quiz item.
            quiz_state = schedule_material_quiz(QuizGenerateRequest(
                topic=topic, concept=topic, subject=request.subject, count=5,
                profile=profile, fs_profile=fs_profile or {}, teaching_style=style,
                user_id=learner_id, lesson_id=lesson_record.id if request.lesson_id else None,
            ))
            quiz_id_for_lesson = quiz_state.get("quiz_id")

        if not request.session_id:
            reply = _generate_stepwise_reply(
                topic=topic, style=style, profile=profile, fs_profile=fs_profile,
                source_context=source_context, sources=sources, step=1, mode="initial",
                stream_callback=stream_callback,
            )
            if not request.lesson_id:
                lesson_id = f"lesson-{uuid.uuid4().hex}"
                lesson_record = GeneratedLesson(
                    id=lesson_id, user_id=learner_id, topic_name=topic, teaching_style=style,
                    learner_profile=profile, fs_profile=fs_profile or {}, source_context=source_context,
                    retrieved_sources=sources or [], content=reply,
                )
                db.add(lesson_record)
                db.flush()
            else:
                lesson_id = lesson_record.id
                lesson_record.learner_profile = profile or lesson_record.learner_profile
                lesson_record.fs_profile = fs_profile or lesson_record.fs_profile or {}
                lesson_record.content = reply
            if quiz_id_for_lesson:
                quiz_record = db.get(GeneratedQuiz, quiz_id_for_lesson)
                if quiz_record is not None and quiz_record.user_id in (None, learner_id):
                    quiz_record.lesson_id = lesson_id
            session = StepwiseTutorSession(
                id=f"tutor-{uuid.uuid4().hex}", user_id=learner_id, lesson_id=lesson_id,
                current_step=1, retry_counts={str(i): 0 for i in range(1, 5)},
                state={"awaiting_choice": False, "previous_explanations": {}, "learner_example": "", "quiz_id": quiz_id_for_lesson},
                messages=[{"role": "assistant", "content": reply, "step": 1}], status="active",
            )
            db.add(session)
            db.commit()
            db.refresh(session)
            return {**_stepwise_payload(session, lesson_record), "reply": reply}
    except HTTPException:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        logging.exception("Stepwise tutor request failed")
        raise HTTPException(status_code=500, detail=f"Tutor session could not be saved: {exc}") from exc
    finally:
        db.close()


@app.post("/api/tutor/message")
def stepwise_tutor_message(request: StepwiseTutorMessageRequest):
    return _stepwise_tutor_message(request)


def _sse_handler(handler, request):
    events = queue.Queue()
    sentinel = object()
    def emit(event):
        events.put(event)
    def work():
        try:
            result = handler(request, emit)
            events.put({"type": "final", "data": result})
        except Exception as exc:
            events.put({"type": "error", "message": str(getattr(exc, "detail", exc))})
        finally:
            events.put(sentinel)
    threading.Thread(target=work, daemon=True).start()
    def body():
        while True:
            event = events.get()
            if event is sentinel:
                break
            yield "data: " + json.dumps(event, ensure_ascii=False, default=str) + "\n\n"
    return StreamingResponse(body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/tutor/message/stream")
def stepwise_tutor_message_stream(request: StepwiseTutorMessageRequest):
    return _sse_handler(_stepwise_tutor_message, request)


@app.get("/api/tutor/session/{session_id}")
def get_stepwise_tutor_session(session_id: str, learner_id: Optional[int] = None):
    """Resume a stepwise tutor session without generating another tutor turn."""
    db = SessionLocal()
    try:
        session = db.get(StepwiseTutorSession, session_id)
        if session is None or (learner_id is not None and session.user_id is not None and session.user_id != learner_id):
            raise HTTPException(status_code=404, detail="Tutor session not found")
        lesson_record = db.get(GeneratedLesson, session.lesson_id)
        if lesson_record is None:
            raise HTTPException(status_code=404, detail="Lesson not found")
        if _repair_legacy_stepwise_history(session, lesson_record):
            db.commit()
            db.refresh(session)
        return _stepwise_payload(session, lesson_record)
    finally:
        db.close()


def _continue_interactive_lesson(request: LessonChatRequest, stream_callback=None):
    """Continue a persisted, adaptive tutor conversation for an interactive lesson."""
    db = SessionLocal()
    try:
        session = db.get(InteractiveLessonSession, request.session_id) if request.session_id else None
        if request.session_id and session is None:
            raise HTTPException(status_code=404, detail="Chat session not found")
        lesson_id = request.lesson_id or (session.lesson_id if session else None)
        if not lesson_id:
            raise HTTPException(status_code=422, detail="Provide a chat session or lesson ID")
        lesson_record = db.get(GeneratedLesson, lesson_id)
        if lesson_record is None:
            raise HTTPException(status_code=404, detail="Generated lesson not found")
        if request.user_id is not None and lesson_record.user_id not in (None, request.user_id):
            raise HTTPException(status_code=404, detail="Generated lesson not found")
        if lesson_record.teaching_style not in INTERACTIVE_STYLES:
            raise HTTPException(status_code=422, detail="This teaching method does not use interactive chat")
        if session is None:
            session = db.query(InteractiveLessonSession).filter_by(lesson_id=lesson_id).first()
        if session is None:
            session = _create_interactive_session(
                lesson_id=lesson_id,
                user_id=lesson_record.user_id,
                style=lesson_record.teaching_style,
                opening_message=lesson_record.content,
                db=db,
            )
        if session.lesson_id != lesson_id:
            raise HTTPException(status_code=404, detail="Chat session not found")
        if request.user_id is not None and session.user_id not in (None, request.user_id):
            raise HTTPException(status_code=404, detail="Chat session not found")
        if session.status != "active":
            raise HTTPException(status_code=409, detail="This learning session is complete")
        topic = lesson_record.topic_name
        style = lesson_record.teaching_style
        learner_profile = lesson_record.learner_profile or ""
        profile = lesson_record.fs_profile or {}
        saved_sources = list(lesson_record.retrieved_sources or [])
        source_context = lesson_record.source_context or ""
        conversation = list(session.messages or [])
        progress = dict(session.progress or _initial_chat_progress(style))
        session_id = session.id
    finally:
        db.close()

    try:
        fresh_sources = rag_pipeline.retrieve_context(
            query=f"{topic} {request.message}",
            topic=topic,
            top_k=2,
        )
        merged_sources = []
        seen_content = set()
        for source in saved_sources + fresh_sources:
            content = (source.get("content") or "").strip()
            if content and content not in seen_content:
                merged_sources.append(source)
                seen_content.add(content)
        merged_sources = limit_tutor_sources(merged_sources)
        turn_context = format_retrieved_sources(merged_sources) or source_context
        result = generate_interactive_lesson_turn(
            topic=topic,
            teaching_style=style,
            fs_profile=profile,
            rag_context=turn_context,
            conversation=conversation,
            learner_message=request.message,
            progress=progress,
            structured=True,
            stream_callback=stream_callback,
        )
        if not isinstance(result, dict):
            result = {"reply": str(result), "evaluation": "not_applicable", "misconception": "", "confidence": 0.0, "next_milestone": ""}
        reply = result["reply"]

        evaluation = result.get("evaluation", "not_applicable")
        progress["turn_count"] = int(progress.get("turn_count", 0)) + 1
        progress["questions_attempted"] = int(progress.get("questions_attempted", 0)) + 1
        evaluated_count = int(progress.get("evaluated_answers", 0))
        evaluation_score = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}.get(evaluation)
        if evaluation_score is not None:
            prior_score = float(progress.get("understanding_score", 0.0))
            evaluated_count += 1
            progress["understanding_score"] = round(
                ((prior_score * (evaluated_count - 1)) + evaluation_score) / evaluated_count, 2
            )
            progress["evaluated_answers"] = evaluated_count
            progress["correct_answers"] = int(progress.get("correct_answers", 0)) + int(evaluation == "correct")
            progress["partial_answers"] = int(progress.get("partial_answers", 0)) + int(evaluation == "partial")
            progress["incorrect_answers"] = int(progress.get("incorrect_answers", 0)) + int(evaluation == "incorrect")
        score = float(progress.get("understanding_score", 0.0))
        progress["understanding_level"] = (
            "strong" if evaluated_count >= 2 and score >= 0.75 else
            "developing" if score >= 0.4 else
            "needs support" if evaluated_count else "not assessed yet"
        )
        progress["last_evaluation"] = evaluation
        misconception = result.get("misconception", "").strip()
        misconceptions = list(progress.get("misconceptions", []))
        if misconception and misconception not in misconceptions:
            misconceptions.append(misconception)
        progress["misconceptions"] = misconceptions[-8:]
        milestone = result.get("next_milestone", "").strip()
        if milestone:
            progress["current_milestone"] = milestone
            concepts_covered = list(progress.get("concepts_covered", []))
            if milestone not in concepts_covered:
                concepts_covered.append(milestone)
            progress["concepts_covered"] = concepts_covered[-12:]
        progress["last_confidence"] = result.get("confidence", 0.0)

        messages = conversation + [
            {"role": "user", "content": request.message.strip()},
            {
                "role": "assistant",
                "content": reply,
                "evaluation": evaluation,
                "misconception": misconception,
                "sources": [{"source": item.get("source"), "document_id": item.get("document_id")} for item in merged_sources],
            },
        ]
        update_db = SessionLocal()
        try:
            stored_session = update_db.get(InteractiveLessonSession, session_id)
            if stored_session is None:
                raise HTTPException(status_code=404, detail="Chat session not found")
            stored_session.messages = messages
            stored_session.progress = progress
            stored_session.turn_count = progress["turn_count"]
            update_db.commit()
        except Exception:
            update_db.rollback()
            raise
        finally:
            update_db.close()
        return {
            "session_id": session_id,
            "lesson_id": lesson_id,
            "reply": reply,
            "evaluation": evaluation,
            "progress": progress,
            "messages": messages,
            "sources": merged_sources,
            "status": "active",
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach local Ollama: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/lesson/chat")
def continue_interactive_lesson(request: LessonChatRequest):
    return _continue_interactive_lesson(request)


@app.post("/api/lesson/chat/stream")
def continue_interactive_lesson_stream(request: LessonChatRequest):
    return _sse_handler(_continue_interactive_lesson, request)


@app.get("/api/lesson/chat/session/{session_id}")
def get_interactive_lesson_session(session_id: str):
    """Return saved chat history and lesson metadata so a learner can resume."""
    db = SessionLocal()
    try:
        session = db.get(InteractiveLessonSession, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Chat session not found")
        lesson_record = db.get(GeneratedLesson, session.lesson_id)
        if lesson_record is None:
            raise HTTPException(status_code=404, detail="Generated lesson not found")
        learner = db.get(User, session.user_id) if session.user_id else None
        return {
            "session_id": session.id,
            "user_id": session.user_id,
            "name": learner.name if learner else "Learner",
            "status": session.status,
            "messages": session.messages or [],
            "progress": session.progress or {},
            "summary": session.summary or None,
            "lesson": {
                "lesson_id": lesson_record.id,
                "topic": lesson_record.topic_name,
                "concept": lesson_record.topic_name,
                "style": lesson_record.teaching_style,
                "profile": lesson_record.learner_profile or "Learner profile",
                "lesson": lesson_record.content,
                "interactive": True,
                "chat_session_id": session.id,
                "chat_messages": session.messages or [],
                "chat_progress": session.progress or {},
                "chat_status": session.status,
                "chat_summary": session.summary or None,
                "rag_context": lesson_record.retrieved_sources or [],
                "retrieved_chunks": len(lesson_record.retrieved_sources or []),
            },
        }
    finally:
        db.close()


@app.post("/api/lesson/chat/session/{session_id}/finish")
def finish_interactive_lesson_session(session_id: str, request: ChatSessionActionRequest):
    """Close a chat session and create a concise progress summary."""
    db = SessionLocal()
    try:
        session = db.get(InteractiveLessonSession, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Chat session not found")
        if request.user_id is not None and session.user_id not in (None, request.user_id):
            raise HTTPException(status_code=404, detail="Chat session not found")
        lesson_record = db.get(GeneratedLesson, session.lesson_id)
        progress = dict(session.progress or _initial_chat_progress(lesson_record.teaching_style))
        if session.status != "completed":
            score = float(progress.get("understanding_score", 0.0))
            level = progress.get("understanding_level", "not assessed yet")
            summary = {
                "concepts_covered": list(dict.fromkeys([lesson_record.topic_name] + progress.get("concepts_covered", []))),
                "questions_attempted": int(progress.get("questions_attempted", 0)),
                "understanding_level": level,
                "understanding_score": score,
                "misconceptions": list(progress.get("misconceptions", [])),
                "strengths": (
                    [f"Answered {progress.get('correct_answers', 0)} tutor check(s) correctly."]
                    if progress.get("correct_answers", 0) else
                    ["Stayed engaged with the guided learning activity."]
                ),
                "areas_for_improvement": list(progress.get("misconceptions", [])) or (
                    ["Continue practising the concept with another example."]
                    if level != "strong" else []
                ),
                "recommended_next_activity": _next_chat_activity(lesson_record.teaching_style, level),
            }
            session.summary = summary
            session.status = "completed"
            session.completed_at = datetime.utcnow()
            db.commit()
        return {"session_id": session.id, "status": session.status, "progress": progress, "summary": session.summary}
    finally:
        db.close()


def _public_coding_question(question: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in question.items() if key != "hidden_tests"}


def _coding_session_payload(session: CodingPracticeSession) -> Dict[str, Any]:
    questions = session.questions or []
    return {
        "session_id": session.id,
        "user_id": session.user_id,
        "subject": session.subject,
        "topic": session.topic_name,
        "profile": session.learner_profile,
        "questions": [_public_coding_question(question) for question in questions],
        "progress": session.progress or {},
        "status": session.status,
        "report": session.report or None,
        "sources": (session.progress or {}).get("sources", []),
        "generation_status": session.generation_status,
        "generation_progress": session.generation_progress or {},
        "generation_error": session.generation_error,
    }


def _coding_attempt(progress: Dict[str, Any], question_index: int) -> Dict[str, Any]:
    attempts = list(progress.get("attempts", []))
    while len(attempts) <= question_index:
        attempts.append({"question_index": len(attempts), "attempt_count": 0, "run_count": 0,
                        "hints_requested": 0, "time_seconds": 0.0, "latest_status": "not attempted",
                        "tests_passed": 0, "tests_total": 0})
    progress["attempts"] = attempts
    return attempts[question_index]


@app.post("/api/project-sessions")
def create_coding_practice_session(request: CodingSessionCreateRequest):
    """Retrieve course evidence and create a persisted Project Method coding set."""
    db = SessionLocal()
    try:
        if request.user_id is not None and db.get(User, request.user_id) is None:
            raise HTTPException(status_code=404, detail="Learner not found")
        if request.source_text.strip():
            _persist_learner_material(request.user_id, request.topic, request.source_text.strip(), db=db)
            db.commit()
            rag_pipeline.add_source_text(request.topic, request.source_text.strip(), "User-provided learning material")
        query = f"{request.subject} {request.topic} coding Python exercise programming concepts {request.source_text[:2000]}"
        chunks = rag_pipeline.retrieve_context(query=query, topic=request.topic, top_k=5)
        if request.subject != request.topic:
            subject_chunks = rag_pipeline.retrieve_context(query=query, topic=request.subject, top_k=5)
            seen = {item.get("content") for item in chunks}
            chunks.extend(item for item in subject_chunks if item.get("content") not in seen)
            chunks.sort(key=lambda item: item.get("relevance_score", 0), reverse=True)
            chunks = chunks[:5]
        context = format_retrieved_sources(chunks)
        fs_profile = request.fs_profile or _fs_profile_from_string(request.profile)
        session = CodingPracticeSession(
            id=f"code-{uuid.uuid4().hex}", user_id=request.user_id,
            subject=request.subject, topic_name=request.topic, learner_profile=request.profile,
            fs_profile=fs_profile, source_context=context, questions=[], generation_status="pending",
            generation_progress={"requested_count": 4, "ready_count": 0},
            generation_config={"subject": request.subject, "topic": request.topic, "profile": request.profile, "fs_profile": fs_profile, "rag_context": context},
            progress={
                "current_index": 0, "attempts": [], "completed_question_indices": [],
                "concepts_mastered": [], "concepts_to_review": [], "consecutive_accepted": 0,
                "total_test_cases_passed": 0, "total_test_cases_run": 0,
                "total_hints_requested": 0, "sources": chunks,
            },
        )
        db.add(session)
        db.commit()
        db.refresh(session)
        generation_jobs.enqueue("coding", session.id)
        return _coding_session_payload(session)
    except HTTPException:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        logging.exception("Could not create coding practice session")
        raise HTTPException(status_code=500, detail="Could not start coding practice session.") from exc
    finally:
        db.close()


@app.get("/api/project-sessions/{session_id}")
def get_coding_practice_session(session_id: str, user_id: Optional[int] = None):
    db = SessionLocal()
    try:
        session = db.get(CodingPracticeSession, session_id)
        if session is None or (user_id is not None and session.user_id not in (None, user_id)):
            raise HTTPException(status_code=404, detail="Coding session not found")
        return _coding_session_payload(session)
    finally:
        db.close()


@app.post("/api/project-sessions/{session_id}/questions/{question_index}/guide")
def get_coding_concept_guide(session_id: str, question_index: int, request: CodingSessionActionRequest):
    """Generate and persist a profile-aware concept example for this question."""
    db = SessionLocal()
    try:
        session, question = _get_coding_question(db, session_id, question_index, request.user_id)
        progress = dict(session.progress or {})
        guides = dict(progress.get("concept_guides", {}))
        key = str(question_index)
        if key not in guides:
            guides[key] = generate_concept_guide(
                subject=session.subject, topic=session.topic_name,
                profile=session.learner_profile or "Learner", fs_profile=session.fs_profile or {},
                rag_context=session.source_context or "", question=_public_coding_question(question),
            )
            progress["concept_guides"] = guides
            session.progress = progress
            db.commit()
        return {"guide": guides[key], "question_index": question_index}
    except HTTPException:
        db.rollback()
        raise
    finally:
        db.close()


def _get_coding_question(db, session_id: str, question_index: int, user_id: Optional[int]):
    session = db.get(CodingPracticeSession, session_id)
    if session is None or (user_id is not None and session.user_id not in (None, user_id)):
        raise HTTPException(status_code=404, detail="Coding session not found")
    questions = session.questions or []
    if question_index < 0 or question_index >= len(questions):
        raise HTTPException(status_code=404, detail="Coding question not found")
    if session.status != "active":
        raise HTTPException(status_code=409, detail="This coding session is complete")
    if question_index > int((session.progress or {}).get("current_index", 0)):
        raise HTTPException(status_code=409, detail="Complete the current question before moving ahead")
    return session, questions[question_index]


def _run_status(result: Dict[str, Any]) -> Dict[str, Any]:
    cases = result.get("results", [])
    if any(case.get("timeout") for case in cases):
        status = "Time Limit Exceeded"
    elif any(case.get("return_code") not in (0, None) for case in cases):
        status = "Compilation Error" if any("SyntaxError" in case.get("stderr", "") for case in cases) else "Runtime Error"
    elif cases and all(case.get("return_code") == 0 for case in cases):
        status = "Executed"
    else:
        status = "Runtime Error"
    first = cases[0] if cases else {}
    return {"status": status, "stdout": first.get("stdout", ""), "stderr": first.get("stderr", ""), "elapsed_ms": result.get("elapsed_ms", 0)}


@app.post("/api/project-sessions/{session_id}/questions/{question_index}/run")
def run_coding_question(session_id: str, question_index: int, request: CodingRunRequest):
    db = SessionLocal()
    try:
        session, question = _get_coding_question(db, session_id, question_index, request.user_id)
        result = run_test_cases(request.source_code, question["public_tests"][:1], question["function_name"])
        output = _run_status(result)
        progress = dict(session.progress or {})
        attempt = _coding_attempt(progress, question_index)
        attempt["run_count"] += 1
        session.progress = progress
        db.commit()
        return output
    except HTTPException:
        db.rollback()
        raise
    except (SandboxUnavailable, SandboxTimeout) as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        db.close()


@app.post("/api/project-sessions/{session_id}/questions/{question_index}/submit")
def submit_coding_solution(session_id: str, question_index: int, request: CodingRunRequest):
    db = SessionLocal()
    try:
        session, question = _get_coding_question(db, session_id, question_index, request.user_id)
        tests = list(question["public_tests"]) + list(question["hidden_tests"])
        sandbox_result = run_test_cases(request.source_code, tests, question["function_name"])
        results = sandbox_result.get("results", [])
        passed = [
            item.get("return_code") == 0
            and not item.get("timeout")
            and item.get("stdout", "").strip() == test["expected_output"].strip()
            for item, test in zip(results, tests)
        ]
        total = len(tests)
        passed_count = sum(passed)
        timed_out = any(item.get("timeout") for item in results)
        runtime_error = any(item.get("return_code") not in (0, None) for item in results)
        if timed_out:
            status = "Time Limit Exceeded"
        elif runtime_error:
            status = "Compilation Error" if any("SyntaxError" in item.get("stderr", "") for item in results) else "Runtime Error"
        elif passed_count == total:
            status = "Accepted"
        elif passed_count:
            status = "Partially Accepted"
        else:
            status = "Wrong Answer"
        progress = dict(session.progress or {})
        attempt = _coding_attempt(progress, question_index)
        attempt["attempt_count"] += 1
        attempt["time_seconds"] = round(float(attempt.get("time_seconds", 0)) + request.elapsed_seconds, 2)
        attempt["latest_status"] = status
        attempt["tests_passed"] = passed_count
        attempt["tests_total"] = total
        submission_history = list(attempt.get("submission_history", []))
        submission_history.append({
            "status": status, "tests_passed": passed_count, "tests_total": total,
            "source_code": request.source_code[:4000], "elapsed_seconds": request.elapsed_seconds,
            "public_failures": [i + 1 for i in range(min(len(question["public_tests"]), len(passed))) if not passed[i]],
        })
        attempt["submission_history"] = submission_history[-3:]
        progress["total_test_cases_passed"] = int(progress.get("total_test_cases_passed", 0)) + passed_count
        progress["total_test_cases_run"] = int(progress.get("total_test_cases_run", 0)) + total
        if status == "Accepted":
            progress["consecutive_accepted"] = int(progress.get("consecutive_accepted", 0)) + 1
            completed = set(progress.get("completed_question_indices", []))
            completed.add(question_index)
            progress["completed_question_indices"] = sorted(completed)
            mastered = set(progress.get("concepts_mastered", []))
            mastered.add(question["concept_tag"])
            progress["concepts_mastered"] = sorted(mastered)
            review = set(progress.get("concepts_to_review", []))
            review.discard(question["concept_tag"])
            progress["concepts_to_review"] = sorted(review)
            progress["difficulty_adaptation"] = "Increase challenge on the next exercise" if progress["consecutive_accepted"] >= 2 else "Continue the planned progression"
        else:
            progress["consecutive_accepted"] = 0
            if attempt["attempt_count"] >= 2:
                progress["support_exercise_recommended"] = question["concept_tag"]
                review = set(progress.get("concepts_to_review", []))
                review.add(question["concept_tag"])
                progress["concepts_to_review"] = sorted(review)
        session.progress = progress
        db.commit()
        public_count = len(question["public_tests"])
        public_results = [
            {"case": i + 1, "passed": passed[i],
             "actual_output": results[i].get("stdout", "")[:1000],
             "expected_output": tests[i]["expected_output"][:1000]}
            for i in range(min(public_count, len(passed)))
        ]
        hidden_passed = sum(passed[public_count:])
        return {
            "status": status, "passed": passed_count, "total": total,
            "public_results": public_results,
            "hidden_results": {"passed": hidden_passed, "total": max(0, total - public_count)},
            "stderr": next((item.get("stderr", "")[:2000] for item in results if item.get("stderr")), ""),
            "elapsed_ms": sandbox_result.get("elapsed_ms", 0),
            "attempt": attempt, "progress": progress,
        }
    except HTTPException:
        db.rollback()
        raise
    except (SandboxUnavailable, SandboxTimeout) as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        db.close()


@app.post("/api/project-sessions/{session_id}/questions/{question_index}/hint")
def request_coding_hint(session_id: str, question_index: int, request: CodingHintRequest):
    db = SessionLocal()
    try:
        session, question = _get_coding_question(db, session_id, question_index, request.user_id)
        progress = dict(session.progress or {})
        attempt = _coding_attempt(progress, question_index)
        hint_index = int(attempt.get("hints_requested", 0))
        attempt["hints_requested"] = hint_index + 1
        progress["total_hints_requested"] = int(progress.get("total_hints_requested", 0)) + 1
        session.progress = progress
        db.commit()
        hints = question.get("hints", [])
        if hint_index < len(hints):
            reply = hints[hint_index]
            level = hint_index + 1
        else:
            from coding_practice import generate_tutor_reply
            reply = generate_tutor_reply(
                topic=session.topic_name, profile=session.learner_profile or "Learner",
                fs_profile=session.fs_profile or {}, source_context=session.source_context or "",
                question=_public_coding_question(question), source_code=request.source_code,
                history=attempt.get("tutor_messages", []),
                learner_message="Give one additional, more specific debugging hint based on my current code. Do not give me the full solution.",
                previous_attempts=attempt.get("submission_history", []),
            )
            level = 3
            tutor_messages = list(attempt.get("tutor_messages", []))
            tutor_messages.append({"role": "assistant", "content": reply[:4000]})
            attempt["tutor_messages"] = tutor_messages[-16:]
            session.progress = progress
            db.commit()
        return {"hint_level": level, "reply": reply, "hints_requested": attempt["hints_requested"], "progress": progress}
    except HTTPException:
        db.rollback()
        raise
    except RequestException as exc:
        db.rollback()
        raise HTTPException(status_code=502, detail=f"Could not reach local Ollama tutor: {exc}") from exc
    except RuntimeError as exc:
        db.rollback()
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        db.close()


@app.post("/api/project-sessions/{session_id}/questions/{question_index}/tutor")
def coding_tutor_chat(session_id: str, question_index: int, request: CodingTutorRequest):
    from coding_practice import generate_tutor_reply
    db = SessionLocal()
    try:
        session, question = _get_coding_question(db, session_id, question_index, request.user_id)
        progress = dict(session.progress or {})
        attempt = _coding_attempt(progress, question_index)
        history = list(attempt.get("tutor_messages", []))
        explicit_solution = any(term in request.message.lower() for term in ("full solution", "show the solution", "complete answer", "give me the code"))
        reply = generate_tutor_reply(
            topic=session.topic_name, profile=session.learner_profile or "Learner",
            fs_profile=session.fs_profile or {}, source_context=session.source_context or "",
            question=_public_coding_question(question), source_code=request.source_code,
            history=history, learner_message=request.message, reveal_solution=explicit_solution,
            previous_attempts=attempt.get("submission_history", []),
        )
        history.extend([{"role": "user", "content": request.message[:2000]}, {"role": "assistant", "content": reply[:4000]}])
        attempt["tutor_messages"] = history[-16:]
        session.progress = progress
        db.commit()
        return {"reply": reply, "messages": history[-16:], "progress": progress}
    except HTTPException:
        db.rollback()
        raise
    except RequestException as exc:
        db.rollback()
        raise HTTPException(status_code=502, detail=f"Could not reach local Ollama tutor: {exc}") from exc
    except RuntimeError as exc:
        db.rollback()
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        db.close()


@app.post("/api/project-sessions/{session_id}/next")
def advance_coding_question(session_id: str, request: CodingSessionActionRequest):
    db = SessionLocal()
    try:
        session = db.get(CodingPracticeSession, session_id)
        if session is None or (request.user_id is not None and session.user_id not in (None, request.user_id)):
            raise HTTPException(status_code=404, detail="Coding session not found")
        progress = dict(session.progress or {})
        index = int(progress.get("current_index", 0))
        if index not in progress.get("completed_question_indices", []):
            raise HTTPException(status_code=409, detail="Pass all tests on the current question before continuing")
        next_index = index + 1
        if next_index >= len(session.questions):
            return {"finished": True, "progress": progress}
        progress["current_index"] = next_index
        session.progress = progress
        db.commit()
        return {"finished": False, "question_index": next_index,
                "question": _public_coding_question(session.questions[next_index]), "progress": progress}
    finally:
        db.close()


@app.post("/api/project-sessions/{session_id}/finish")
def finish_coding_practice_session(session_id: str, request: CodingSessionActionRequest):
    db = SessionLocal()
    try:
        session = db.get(CodingPracticeSession, session_id)
        if session is None or (request.user_id is not None and session.user_id not in (None, request.user_id)):
            raise HTTPException(status_code=404, detail="Coding session not found")
        if session.status == "completed" and session.report:
            return {"session_id": session.id, "status": session.status,
                    "report": session.report, "progress": session.progress or {}}
        progress = session.progress or {}
        attempts = progress.get("attempts", [])
        attempted = [item for item in attempts if item.get("attempt_count", 0) > 0]
        completed = len(progress.get("completed_question_indices", []))
        total_passed = int(progress.get("total_test_cases_passed", 0))
        total_cases = int(progress.get("total_test_cases_run", 0))
        mastered = list(progress.get("concepts_mastered", []))
        review = list(progress.get("concepts_to_review", []))
        report = {
            "questions_attempted": len(attempted),
            "questions_completed": completed,
            "test_cases_passed": total_passed,
            "test_cases_run": total_cases,
            "test_case_success_rate": round(total_passed / total_cases, 3) if total_cases else 0,
            "attempts": sum(int(item.get("attempt_count", 0)) for item in attempted),
            "time_seconds": round(sum(float(item.get("time_seconds", 0)) for item in attempted), 1),
            "hints_requested": int(progress.get("total_hints_requested", 0)),
            "difficulty_levels_attempted": list(dict.fromkeys(
                session.questions[index].get("difficulty", "easy")
                for index, item in enumerate(attempts) if item.get("attempt_count", 0) > 0
            )),
            "strengths": mastered,
            "concepts_requiring_improvement": review,
            "recommended_next_exercises": ([f"Retry a shorter {tag} exercise with the first hint available." for tag in review]
                or [f"Try a new {session.topic_name} coding exercise at a higher difficulty."]),
        }

        # Convert each attempted coding exercise into one mastery observation.
        # Concepts not present in the subject graph fall back to the session's
        # selected concept so graph progress always maps to a visible node.
        graph = knowledge_graphs.setdefault(session.subject, KnowledgeGraph(session.subject))
        graph_concepts = {name.casefold(): name for name in graph.get_concepts()}
        completed_indices = set(progress.get("completed_question_indices", []))
        for index, question in enumerate(session.questions or []):
            attempt = attempts[index] if index < len(attempts) else {}
            if int(attempt.get("attempt_count", 0)) <= 0:
                continue
            tag = str(question.get("concept_tag") or session.topic_name).strip()
            concept_name = graph_concepts.get(tag.casefold(), graph_concepts.get(session.topic_name.casefold(), session.topic_name))
            concept_node = db.query(ConceptNode).filter_by(
                topic_name=session.subject, concept_name=concept_name
            ).first()
            if concept_node is None:
                concept_node = ConceptNode(
                    topic_name=session.subject, concept_name=concept_name,
                    description="Concept assessed in Project Method coding practice",
                )
                db.add(concept_node)
                db.flush()
            mastery_record = db.query(ConceptMastery).filter_by(
                user_id=session.user_id, concept_id=concept_node.id
            ).first() if session.user_id is not None else None
            if session.user_id is None:
                continue
            if mastery_record is None:
                mastery_record = ConceptMastery(
                    user_id=session.user_id, concept_id=concept_node.id,
                    mastery_score=0.0, attempts=0, correct_attempts=0,
                )
                db.add(mastery_record)
            mastery_record.attempts += 1
            mastery_record.correct_attempts += int(index in completed_indices)
            mastery_record.mastery_score = mastery_record.correct_attempts / mastery_record.attempts
            mastery_record.last_attempted = datetime.utcnow()
        session.report = report
        session.status = "completed"
        session.completed_at = datetime.utcnow()
        db.commit()
        if session.user_id is not None:
            _load_mastery_tracker(db, session.subject, session.user_id)
        return {"session_id": session.id, "status": session.status, "report": report, "progress": progress}
    finally:
        db.close()


def _fs_profile_from_string(profile: str) -> Dict[str, float]:
    """Convert the legacy profile labels to signed first-pole ILS preferences."""
    positive = {"Active", "Sensing", "Visual", "Sequential"}
    labels = (profile or "").split("-")
    keys = ("AR", "SI", "VV", "SG")
    return {key: (0.65 if labels[index] in positive else -0.65) if index < len(labels) else 0.0 for index, key in enumerate(keys)}


def _store_lesson(
    topic: str,
    teaching_style: str,
    learner_profile: Optional[str],
    fs_profile: Dict[str, float],
    source_context: str,
    retrieved_sources: List[Dict[str, Any]],
    content: str,
    user_id: Optional[int],
) -> str:
    """Save a generated lesson and its RAG evidence in one SQLite transaction."""
    lesson_id = str(uuid.uuid4())
    db = SessionLocal()
    try:
        if user_id is not None and db.get(User, user_id) is None:
            raise HTTPException(status_code=404, detail="Test user not found")
        db.add(GeneratedLesson(
            id=lesson_id,
            user_id=user_id,
            topic_name=topic,
            teaching_style=teaching_style,
            learner_profile=learner_profile,
            fs_profile=fs_profile or {},
            source_context=source_context or "",
            retrieved_sources=retrieved_sources or [],
            content=content,
        ))
        db.commit()
        return lesson_id
    except HTTPException:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Could not save generated lesson: {exc}") from exc
    finally:
        db.close()


def _split_supplied_material(source_text: str) -> List[str]:
    return split_learning_material(source_text, max_chars=1000)


def _persist_learner_material(
    learner_id: Optional[int], topic: str, source_text: str,
    source_name: str = "User-provided learning material", db=None,
) -> List[DocumentChunk]:
    """Persist only material explicitly supplied by this learner, tagged to its selected concept."""
    chunks = _split_supplied_material(source_text)
    if not chunks:
        return []
    owns_session = db is None
    db = db or SessionLocal()
    try:
        if learner_id is not None and db.get(User, learner_id) is None:
            raise HTTPException(status_code=404, detail="Learner not found")
        material_id = f"material-{uuid.uuid4().hex}"
        saved: List[DocumentChunk] = []
        for index, text in enumerate(chunks):
            query = db.query(DocumentChunk).filter(
                DocumentChunk.topic_name == topic,
                DocumentChunk.source_name == source_name,
                DocumentChunk.chunk_text == text,
                DocumentChunk.is_user_supplied.is_(True),
            )
            query = query.filter(DocumentChunk.learner_id.is_(None)) if learner_id is None else query.filter(DocumentChunk.learner_id == learner_id)
            existing = query.order_by(DocumentChunk.id.asc()).first()
            if existing is not None:
                saved.append(existing)
                continue
            chunk = DocumentChunk(
                learner_id=learner_id, material_id=material_id, is_user_supplied=True,
                topic_name=topic, source_name=source_name, chunk_text=text, chunk_index=index,
            )
            db.add(chunk)
            saved.append(chunk)
        if any(chunk.material_id == material_id for chunk in saved):
            old_quizzes = db.query(GeneratedQuiz).filter(
                GeneratedQuiz.topic_name == topic,
                GeneratedQuiz.is_outdated.is_(False),
                GeneratedQuiz.user_id.is_(None) if learner_id is None else GeneratedQuiz.user_id == learner_id,
            ).all()
            for old_quiz in old_quizzes:
                old_quiz.is_outdated = True
                if "generation_jobs" in globals():
                    generation_jobs.cancel("quiz", old_quiz.id)
        if owns_session:
            db.commit()
        else:
            db.flush()
        for chunk in saved:
            db.refresh(chunk)
        return saved
    except HTTPException:
        if owns_session:
            db.rollback()
        raise
    except Exception as exc:
        if owns_session:
            db.rollback()
        raise HTTPException(status_code=500, detail=f"Could not save learner material: {exc}") from exc
    finally:
        if owns_session:
            db.close()


def _initial_chat_progress(style: str) -> Dict[str, Any]:
    first_step = {
        "Lecture": "Introduce and explore the concept",
        "Project Method": "Milestone 1: plan the deliverable",
    }.get(style, "Begin lesson")
    return {
        "turn_count": 0,
        "questions_attempted": 0,
        "evaluated_answers": 0,
        "correct_answers": 0,
        "partial_answers": 0,
        "incorrect_answers": 0,
        "understanding_score": 0.0,
        "understanding_level": "not assessed yet",
        "last_evaluation": "not_applicable",
        "last_confidence": 0.0,
        "misconceptions": [],
        "current_milestone": first_step,
    }


def _next_chat_activity(style: str, understanding_level: str) -> str:
    if understanding_level != "strong":
        return "Review the tutor's feedback, then retry the same concept with a smaller example."
    return {
        "Lecture": "Review the recap, then answer the tutor's short assessment question.",
        "Project Method": "Continue the next project milestone and test the finished deliverable.",
    }.get(style, "Practise the concept with a new example.")


def _create_interactive_session(
    lesson_id: str,
    user_id: Optional[int],
    style: str,
    opening_message: str,
    db=None,
) -> InteractiveLessonSession:
    """Create or reuse a persisted interactive session for a saved lesson."""
    owns_db = db is None
    session_db = db or SessionLocal()
    try:
        existing = session_db.query(InteractiveLessonSession).filter_by(lesson_id=lesson_id).first()
        if existing is not None:
            return existing
        chat_session = InteractiveLessonSession(
            id=f"chat-{uuid.uuid4().hex}",
            user_id=user_id,
            lesson_id=lesson_id,
            status="active",
            messages=[{"role": "assistant", "content": opening_message}],
            progress=_initial_chat_progress(style),
            summary={},
            turn_count=0,
        )
        session_db.add(chat_session)
        session_db.commit()
        session_db.refresh(chat_session)
        return chat_session
    except Exception:
        session_db.rollback()
        raise
    finally:
        if owns_db:
            session_db.close()
        

@app.post("/api/quiz/generate")
def generate_quiz(request: QuizGenerateRequest):
    """Return a persisted quiz job immediately; generation runs one source chunk at a time."""
    if request.teaching_style.strip().casefold() == "project method":
        raise HTTPException(status_code=422, detail="Project Method sessions do not generate an adaptive quiz.")
    return schedule_material_quiz(request)


def _quiz_owner_topic_material(db, request: QuizGenerateRequest):
    lesson = db.get(GeneratedLesson, request.lesson_id) if request.lesson_id else None
    if request.lesson_id and (lesson is None or (request.user_id is not None and lesson.user_id not in (None, request.user_id))):
        raise HTTPException(status_code=404, detail="Generated lesson not found")
    if request.user_id is not None and db.get(User, request.user_id) is None:
        raise HTTPException(status_code=404, detail="Learner not found")
    topic = (request.concept or request.topic).strip()
    subject = request.subject.strip() or "Python Programming"
    owner = request.user_id if request.user_id is not None else (lesson.user_id if lesson else None)
    query = db.query(DocumentChunk).filter(DocumentChunk.is_user_supplied.is_(True), DocumentChunk.topic_name == topic)
    query = query.filter(DocumentChunk.learner_id.is_(None) if owner is None else DocumentChunk.learner_id == owner)
    rows = query.order_by(DocumentChunk.material_id, DocumentChunk.chunk_index, DocumentChunk.id).all()
    digest = hashlib.sha256("\n".join(f"{row.id}:{row.chunk_text}" for row in rows).encode("utf-8")).hexdigest()
    return lesson, topic, subject, owner, rows, digest


def _quiz_payload(row: GeneratedQuiz) -> Dict[str, Any]:
    progress = row.generation_progress or {}
    questions = row.questions or []
    sources = {item.get("generation_source", "llm") for item in questions}
    notice = row.error_message or ""
    if row.status in {"pending", "generating"}:
        notice = f"Preparing your quiz... {len(questions)} of {progress.get('requested_count', 4)} questions ready."
    elif len(questions) < progress.get("requested_count", len(questions)) and row.status == "ready":
        notice = f"Prepared {len(questions)} of {progress.get('requested_count')} questions from the available material."
    elif "rule_fallback" in sources:
        notice = "Some questions use verified questions built from your study material."
    mode = next(iter(sources)) if len(sources) == 1 else ("mixed" if sources else "none")
    return {
        "quiz_id": row.id, "lesson_id": row.lesson_id, "subject": progress.get("subject", ""),
        "topic": row.topic_name, "count": len(questions),
        "requested_count": progress.get("requested_count", len(questions)),
        "generation_mode": mode, "generation_notice": notice, "status": "outdated" if row.is_outdated else row.status,
        "gemini_used": bool(progress.get("gemini_used", False)),
        "ready_count": len(questions), "questions": [{
            "id": item.get("id"), "question": item.get("question"), "options": item.get("options"),
            "difficulty": item.get("difficulty"), "difficulty_band": item.get("difficulty_band"), "type": item.get("question_type"),
        } for item in questions],
    }


def schedule_material_quiz(request: QuizGenerateRequest) -> Dict[str, Any]:
    db = SessionLocal()
    try:
        lesson, topic, subject, owner, rows, fingerprint = _quiz_owner_topic_material(db, request)
        if not rows:
            return {"quiz_id": None, "lesson_id": request.lesson_id, "subject": subject, "topic": topic,
                    "count": 0, "requested_count": request.count, "generation_mode": "none", "status": "no_material",
                    "gemini_used": False,
                    "generation_notice": "No learner-supplied material was found for this topic. Add study material before generating a quiz.", "questions": []}
        chunks = [row for row in rows if len((row.chunk_text or "").strip()) >= 70 and len((row.chunk_text or "").split()) >= 12]
        if not chunks:
            return {"quiz_id": None, "lesson_id": request.lesson_id, "subject": subject, "topic": topic,
                    "count": 0, "requested_count": request.count, "generation_mode": "none", "status": "insufficient_material",
                    "gemini_used": False,
                    "generation_notice": "Your supplied material is too short to support quiz questions.", "questions": []}
        owner_filter = GeneratedQuiz.user_id.is_(None) if owner is None else GeneratedQuiz.user_id == owner
        prior = db.query(GeneratedQuiz).filter(owner_filter, GeneratedQuiz.topic_name == topic).all()
        for old in prior:
            if old.material_fingerprint and old.material_fingerprint != fingerprint and not old.is_outdated:
                old.is_outdated = True
                generation_jobs.cancel("quiz", old.id)
        existing = db.query(GeneratedQuiz).filter(
            owner_filter, GeneratedQuiz.topic_name == topic,
            GeneratedQuiz.material_fingerprint == fingerprint, GeneratedQuiz.is_outdated.is_(False),
        ).order_by(GeneratedQuiz.created_at.desc()).first()
        if existing and not (request.retry and existing.status == "failed"):
            quiz = existing
        elif existing:
            existing.status = "pending"
            existing.error_message = None
            existing.questions = []
            existing.generation_progress = {**(existing.generation_progress or {}), "completed_chunk_ids": [], "ready_count": 0}
            existing.generation_config = {**(existing.generation_config or {}), "count": request.count, "profile": request.profile, "fs_profile": request.fs_profile, "style": request.teaching_style, "subject": subject}
            quiz = existing
        else:
            all_chunks = [{"id": row.id, "material_id": row.material_id or str(row.id), "chunk_index": row.chunk_index or 0, "content": row.chunk_text} for row in chunks]
            used_ids = {item.get("source_chunk_id") for old in prior if not old.is_outdated for item in old.questions or []}
            selected = _spread_material_chunks([x for x in all_chunks if x["id"] not in used_ids] or all_chunks, request.count)[:request.count]
            quiz = GeneratedQuiz(
                id=f"quiz-{uuid.uuid4().hex}", user_id=owner, lesson_id=request.lesson_id,
                topic_name=topic, status="pending", material_fingerprint=fingerprint,
                questions=[], generation_progress={"requested_count": request.count, "ready_count": 0, "selected_chunks": selected, "completed_chunk_ids": []},
                generation_config={"subject": subject, "profile": request.profile, "fs_profile": request.fs_profile, "style": request.teaching_style, "count": request.count},
            )
            db.add(quiz)
        if request.lesson_id and not quiz.lesson_id:
            quiz.lesson_id = request.lesson_id
        db.commit()
        db.refresh(quiz)
        if quiz.status in {"pending", "generating"}:
            generation_jobs.enqueue("quiz", quiz.id)
        return _quiz_payload(quiz)
    finally:
        db.close()


def _generate_quiz_job(quiz_id: str):
    db = SessionLocal()
    try:
        quiz = db.get(GeneratedQuiz, quiz_id)
        if quiz is None or quiz.is_outdated or quiz.status == "ready":
            return
        quiz.status = "generating"
        db.commit()
        progress = dict(quiz.generation_progress or {})
        config = dict(quiz.generation_config or {})
        chunks = list(progress.get("selected_chunks", []))
        questions = list(quiz.questions or [])
        done = set(progress.get("completed_chunk_ids", []))
        prior_questions: Dict[int, List[str]] = {}
        providers_used = set(progress.get("providers_used", []))
        older = db.query(GeneratedQuiz).filter(GeneratedQuiz.user_id == quiz.user_id, GeneratedQuiz.topic_name == quiz.topic_name, GeneratedQuiz.id != quiz.id).all()
        used = {q.get("source_chunk_id") for old in older if not old.is_outdated for q in old.questions or []}
        for old in older:
            for item in old.questions or []:
                try: prior_questions.setdefault(int(item.get("source_chunk_id")), []).append(str(item.get("question", "")))
                except (TypeError, ValueError): pass
        mastery_score = 0.5
        bands = quiz_generator._difficulty_plan(max(1, min(config.get("count", 5), len(chunks))))
        for chunk_index, chunk in enumerate(chunks):
            if chunk["id"] in done:
                continue
            db.refresh(quiz)
            if quiz.is_outdated:
                return
            band = bands[min(chunk_index, len(bands) - 1)]
            selected_provider = task_config("quiz")[1]
            if (
                selected_provider == "gemini"
                and os.getenv("GEMINI_API_KEY", "").strip()
                and os.getenv("LLM_DRY_RUN", "").strip().casefold() not in {"1", "true", "yes", "on"}
            ):
                progress["gemini_used"] = True
                quiz.generation_progress = progress
                db.commit()
            question_provider_calls: List[str] = []
            q = quiz_generator.generate_from_material_chunk(
                chunk_id=chunk["id"], chunk_text=chunk["content"], topic=quiz.topic_name, concept=quiz.topic_name,
                difficulty=quiz_generator._calculate_target_difficulty(mastery_score), difficulty_band=band,
                learner_profile=config.get("profile", ""), teaching_style=config.get("style", ""),
                previous_questions=prior_questions.get(chunk["id"], []) + [str(item.get("question", "")) for item in questions],
                provider_callback=question_provider_calls.append,
            )
            providers_used.update(question_provider_calls)
            progress["providers_used"] = sorted(providers_used)
            progress["gemini_used"] = bool(progress.get("gemini_used", False) or "gemini" in providers_used)
            if q is not None and not any(re.sub(r"\W+", " ", str(old.get("question", "")).casefold()).strip() == re.sub(r"\W+", " ", q.question.casefold()).strip() for old in questions):
                q.id = len(questions) + 1
                questions.append(asdict(q))
            done.add(chunk["id"])
            progress["completed_chunk_ids"] = list(done)
            progress["ready_count"] = len(questions)
            quiz.questions = questions
            quiz.generation_progress = progress
            db.commit()
            if len(questions) >= int(config.get("count", 5)):
                break
        quiz.status = "ready" if questions else "failed"
        quiz.error_message = None if questions else "Couldn't build exercises from this material this time. Try again."
        db.commit()
        quiz_sessions[quiz.id] = [QuizQuestion(**item) for item in questions]
    except Exception as exc:
        db.rollback()
        logging.exception("Quiz generation job %s failed", quiz_id)
        failed = db.get(GeneratedQuiz, quiz_id)
        if failed and not failed.is_outdated:
            failed.status = "pending" if failed.questions else "failed"
            failed.error_message = "Quiz preparation will resume shortly." if failed.questions else "Quiz preparation failed. Please retry."
            db.commit()
    finally:
        db.close()


def _handle_generation_job(kind: str, job_id: str):
    if kind == "quiz":
        _generate_quiz_job(job_id)
    elif kind == "coding":
        _generate_coding_job(job_id)


def _generate_coding_job(session_id: str):
    db = SessionLocal()
    try:
        session = db.get(CodingPracticeSession, session_id)
        if session is None or session.generation_status == "ready":
            return
        session.generation_status = "generating"
        session.generation_error = None
        db.commit()
        config = dict(session.generation_config or {})
        questions = generate_coding_questions(
            subject=config.get("subject", session.subject), topic=config.get("topic", session.topic_name),
            profile=config.get("profile", session.learner_profile or ""),
            fs_profile=config.get("fs_profile", session.fs_profile or {}),
            rag_context=config.get("rag_context", session.source_context or ""), count=4,
        )
        session.questions = questions
        session.generation_progress = {"requested_count": 4, "ready_count": len(questions)}
        session.generation_status = "ready" if questions else "failed"
        if not questions:
            session.generation_error = "Couldn't build exercises from this material this time. Try again."
        db.commit()
    except Exception:
        db.rollback()
        logging.exception("Coding exercise generation job %s failed", session_id)
        session = db.get(CodingPracticeSession, session_id)
        if session:
            session.generation_status = "failed"
            session.generation_error = "Couldn't build exercises from this material this time. Try again."
            db.commit()
    finally:
        db.close()


generation_jobs = BackgroundGenerationQueue(_handle_generation_job)


@app.on_event("startup")
def resume_generation_jobs():
    """Requeue unfinished durable jobs after an application restart."""
    tutor_model_status.update(status="warming_up", model=task_config("tutor")[0], error=None)
    try:
        warmed = LLMService(task="tutor").warmup()
        tutor_model_status.update(status="ready" if warmed else "skipped", model=task_config("tutor")[0])
    except Exception as exc:
        tutor_model_status.update(status="failed", error=type(exc).__name__)
        logging.exception("Tutor model warm-up failed; chat endpoints will use their existing fallback behavior")
    db = SessionLocal()
    try:
        for item in db.query(GeneratedQuiz).filter(GeneratedQuiz.status.in_(["pending", "generating"]), GeneratedQuiz.is_outdated.is_(False)).all():
            generation_jobs.enqueue("quiz", item.id)
        for item in db.query(CodingPracticeSession).filter(CodingPracticeSession.generation_status.in_(["pending", "generating"])).all():
            generation_jobs.enqueue("coding", item.id)
    finally:
        db.close()


@app.post("/api/project-sessions/{session_id}/retry-generation")
def retry_coding_generation(session_id: str, request: CodingSessionActionRequest):
    db = SessionLocal()
    try:
        session = db.get(CodingPracticeSession, session_id)
        if session is None or (request.user_id is not None and session.user_id not in (None, request.user_id)):
            raise HTTPException(status_code=404, detail="Coding session not found")
        if session.generation_status != "failed":
            return _coding_session_payload(session)
        session.generation_status = "pending"
        session.generation_error = None
        db.commit()
        generation_jobs.enqueue("coding", session.id)
        return _coding_session_payload(session)
    finally:
        db.close()


@app.get("/api/quiz/{quiz_id}")
def get_generated_quiz(quiz_id: str, user_id: Optional[int] = None):
    db = SessionLocal()
    try:
        quiz = db.get(GeneratedQuiz, quiz_id)
        if quiz is None or quiz.is_outdated or (user_id is not None and quiz.user_id not in (None, user_id)):
            raise HTTPException(status_code=404, detail="Generated quiz not found")
        if quiz.status in {"pending", "generating"}:
            generation_jobs.enqueue("quiz", quiz.id)
        return _quiz_payload(quiz)
    finally:
        db.close()


def _spread_material_chunks(chunks: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
    """Round-robin across supplied materials, then sample evenly across their chunk ranges."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for chunk in chunks:
        groups.setdefault(chunk["material_id"], []).append(chunk)
    ordered: List[Dict[str, Any]] = []
    group_values = list(groups.values())
    for group in group_values:
        group.sort(key=lambda item: (item["chunk_index"], item["id"]))
    cursor = 0
    while any(cursor < len(group) for group in group_values):
        for group in group_values:
            if cursor < len(group):
                ordered.append(group[cursor])
        cursor += 1
    if len(ordered) <= count:
        return ordered
    indices = [min(len(ordered) - 1, int((index + 0.5) * len(ordered) / count)) for index in range(count)]
    selected = [ordered[index] for index in indices]
    selected_ids = {item["id"] for item in selected}
    return selected + [item for item in ordered if item["id"] not in selected_ids]


@app.post("/api/quiz/submit")
def submit_quiz(request: QuizSubmitRequest):
    """Score against the saved answer key, then persist assessment progress."""
    db = SessionLocal()
    try:
        quiz = db.get(GeneratedQuiz, request.quiz_id)
        if quiz is None or (quiz.user_id is not None and quiz.user_id != request.user_id):
            raise HTTPException(status_code=404, detail="Generated quiz not found")
        if db.query(QuizAttempt).filter_by(quiz_id=request.quiz_id).first():
            raise HTTPException(status_code=409, detail="This quiz has already been submitted")
        stored_questions = [QuizQuestion(**item) for item in quiz.questions]
        expected_keys = {str(question.id) for question in stored_questions}
        if set(request.answers) != expected_keys:
            raise HTTPException(status_code=422, detail="Answer every question exactly once before submitting")
        if any(not 0 <= request.answers[key] < len(question.options)
               for key, question in zip((str(q.id) for q in stored_questions), stored_questions)):
            raise HTTPException(status_code=422, detail="One or more selected answers are invalid")
        # The saved quiz's selected concept is authoritative for mastery updates.
        topic = quiz.topic_name
        lesson_record = db.get(GeneratedLesson, quiz.lesson_id) if quiz.lesson_id else None
        profile = request.profile or (lesson_record.learner_profile if lesson_record else "") or ""
        style = request.style or (lesson_record.teaching_style if lesson_record else "Lecture") or "Lecture"
    finally:
        db.close()
    result = submit_feedback(FeedbackRequestModel(
        profile=profile, style=style, topic=topic, quiz_score=0,
        time_on_task=request.time_on_task, re_reads=request.re_reads,
        engagement_level=request.engagement_level, satisfaction_rating=request.satisfaction_rating,
        quiz_id=request.quiz_id, answers=request.answers, user_id=request.user_id,
    ))
    evaluation = result.get("evaluation") or {}
    return {
        **result,
        "score": evaluation.get("score", result.get("quiz_score", 0) * 100),
        "passed": evaluation.get("passed", False),
        "correct_count": evaluation.get("correct_count", 0),
        "total_count": evaluation.get("total_count", 0),
        "answer_review": evaluation.get("feedback", []),
    }


@app.post("/api/feedback")
def submit_feedback(request: FeedbackRequestModel):
    """Submit learning session feedback and update adaptive state."""
    try:
        quiz_score = max(0.0, min(1.0, float(request.quiz_score)))
        quiz_questions: List[QuizQuestion] = []
        evaluation = None
        correct_flags: List[bool] = []
        if request.quiz_id:
            db = SessionLocal()
            try:
                saved_quiz = db.get(GeneratedQuiz, request.quiz_id)
                if saved_quiz is None:
                    raise HTTPException(status_code=404, detail="Generated quiz not found")
                if saved_quiz.user_id is not None and saved_quiz.user_id != request.user_id:
                    raise HTTPException(status_code=404, detail="Generated quiz not found")
                quiz_questions = [QuizQuestion(**item) for item in saved_quiz.questions]
            finally:
                db.close()

            if not quiz_questions:
                raise HTTPException(status_code=422, detail="The saved quiz has no questions")
            if request.answers is None:
                raise HTTPException(status_code=422, detail="Answers are required to score this quiz")
            normalized_answers = [
                int(request.answers.get(str(question.id), -1))
                for question in quiz_questions
            ]
            if any(answer < 0 or answer >= len(question.options)
                   for answer, question in zip(normalized_answers, quiz_questions)):
                raise HTTPException(status_code=422, detail="Answer every question with a valid option before submitting")
            evaluation = quiz_generator.evaluate_answers(quiz_questions, normalized_answers)
            quiz_score = evaluation["score"] / 100.0
            correct_flags = [item["is_correct"] for item in evaluation["feedback"]]

        feedback = LearningFeedback(
            quiz_score=quiz_score,
            time_on_task=float(request.time_on_task),
            re_reads=int(request.re_reads),
            engagement_level=request.engagement_level,
            satisfaction_rating=request.satisfaction_rating
        )
        adaptations = adaptation_engine.process_feedback(
            feedback=feedback, current_style=request.style, topic=request.topic
        )
        style_selector.record_session_feedback(
            style=request.style, quiz_score=quiz_score,
            time_on_task=float(request.time_on_task), re_reads=int(request.re_reads),
            satisfaction_rating=request.satisfaction_rating
        )

        # Update concept mastery and choose the next prerequisite-ready topic.
        subject = None
        for candidate_subject, kg in knowledge_graphs.items():
            if request.topic in kg.get_concepts():
                subject = candidate_subject
                break
        if subject is None:
            subject = "Python Programming"
            kg = knowledge_graphs.setdefault(subject, KnowledgeGraph(subject))
        profile_update = adaptation_engine.get_learner_profile_update()
        attempt_id = None
        if request.user_id is not None:
            db = SessionLocal()
            try:
                user = db.get(User, request.user_id)
                if user is None:
                    raise HTTPException(status_code=404, detail="Test user not found")
                session = LearningSession(
                    user_id=user.id, topic_name=request.topic, style_used=request.style,
                    end_time=datetime.utcnow(), duration_seconds=float(request.time_on_task) * 60,
                    satisfaction_rating=request.satisfaction_rating,
                )
                db.add(session)
                db.flush()
                stored_questions = [
                    asdict(question) for question in quiz_questions
                ]
                stored_answers = request.answers or {}
                attempt = QuizAttempt(
                    user_id=user.id, topic_name=request.topic, questions=stored_questions,
                    answers=stored_answers, score=quiz_score * 100,
                    time_taken_seconds=float(request.time_on_task) * 60,
                    quiz_id=request.quiz_id,
                )
                db.add(attempt)
                db.add(Feedback(
                    user_id=user.id, session_id=session.id, quiz_score=quiz_score,
                    time_on_task=float(request.time_on_task),
                    engagement_level=request.engagement_level,
                    style_effectiveness=request.satisfaction_rating,
                    next_recommended_style=adaptations.get("next_style"),
                ))
                concept_node = db.query(ConceptNode).filter_by(
                    topic_name=subject, concept_name=request.topic
                ).first()
                if concept_node is None:
                    concept_node = ConceptNode(
                        topic_name=subject, concept_name=request.topic,
                        description="Concept assessed in a PedagogyIQ learning session",
                    )
                    db.add(concept_node)
                    db.flush()
                mastery_record = db.query(ConceptMastery).filter_by(
                    user_id=user.id, concept_id=concept_node.id
                ).first()
                if mastery_record is None:
                    mastery_record = ConceptMastery(
                        user_id=user.id, concept_id=concept_node.id,
                        mastery_score=0.0, attempts=0, correct_attempts=0,
                    )
                    db.add(mastery_record)
                mastery_record.attempts += len(correct_flags)
                mastery_record.correct_attempts += sum(correct_flags)
                if mastery_record.attempts:
                    mastery_record.mastery_score = mastery_record.correct_attempts / mastery_record.attempts
                mastery_record.last_attempted = datetime.utcnow()
                db.flush()
                attempt_id = attempt.id
                db.commit()
                mastery = mastery_record.mastery_score

                tracker = _load_mastery_tracker(db, subject, user.id)
            except HTTPException:
                db.rollback()
                raise
            except Exception as e:
                db.rollback()
                raise HTTPException(status_code=500, detail=f"Could not save learning data: {e}")
            finally:
                db.close()
        else:
            tracker = mastery_trackers.setdefault((subject, None), MasteryTracker())
            for is_correct in correct_flags:
                tracker.record_attempt(request.topic, is_correct)
            mastery = tracker.get_mastery(request.topic)

        ready = tracker.get_next_recommended_concepts(kg)
        next_topic = ready[0] if ready else request.topic
        profile_parts = request.profile.split("-") if request.profile else []
        profile_labels = [
            ("AR", "Active / Reflective", profile_parts[0] if len(profile_parts) > 0 else "Balanced", "Active", "Reflective"),
            ("SI", "Sensing / Intuitive", profile_parts[1] if len(profile_parts) > 1 else "Balanced", "Sensing", "Intuitive"),
            ("VV", "Visual / Verbal", profile_parts[2] if len(profile_parts) > 2 else "Balanced", "Visual", "Verbal"),
            ("SG", "Sequential / Global", profile_parts[3] if len(profile_parts) > 3 else "Balanced", "Sequential", "Global"),
        ]
        refined_profile = {}
        for key, label, dominant, pole1, pole2 in profile_labels:
            refined_profile[key] = {
                "label": label,
                "normalized": 1.0 if dominant == pole2 else -1.0 if dominant == pole1 else 0.0,
                "dominant": dominant,
            }
        return {
            "status": "success",
            "quiz_score": quiz_score,
            "evaluation": evaluation,
            "attempt_id": attempt_id,
            "reward": style_selector._calculate_reward(quiz_score, float(request.time_on_task), int(request.re_reads), request.satisfaction_rating),
            "mastery": mastery,
            "next_topic": next_topic,
            "profile": refined_profile,
            "message": f"Quiz score: {quiz_score:.0%}. {adaptations['difficulty_adjustment'].capitalize()} difficulty is recommended for the next cycle.",
            "adaptations": adaptations,
            "profile_update": profile_update,
            "system_health": profile_update
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/knowledge-graph/{topic}")
def get_knowledge_graph(topic: str):
    """Get knowledge graph structure for a topic"""
    try:
        if topic not in knowledge_graphs:
            kg = KnowledgeGraph(topic)
            knowledge_graphs[topic] = kg
        else:
            kg = knowledge_graphs[topic]
        
        return kg.get_graph_structure()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/style-recommendations")
def get_style_recommendations():
    """Get current style recommendations"""
    try:
        return {
            "recommendations": style_selector.get_style_recommendations()
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/system-health")
def get_system_health():
    """Get overall system health metrics"""
    try:
        return adaptation_engine.get_learner_profile_update()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# =====================================================================
# Root Endpoint
# =====================================================================

@app.get("/")
def root():
    """API documentation"""
    return {
        "service": "PedagogyIQ Backend API",
        "version": "2.0.0",
        "description": "Adaptive AI-driven learning system with dynamic teaching style selection",
        "endpoints": {
            "health": "GET /api/health",
            "ils_questions": "GET /api/ils/questions",
            "ils_profile": "POST /api/ils/profile",
            "topic_select": "POST /api/topic/select",
            "style_select": "POST /api/style/select",
            "lesson_generate": "POST /api/lesson/generate",
            "project_session_create": "POST /api/project-sessions",
            "project_run": "POST /api/project-sessions/{session_id}/questions/{question_index}/run",
            "project_submit": "POST /api/project-sessions/{session_id}/questions/{question_index}/submit",
            "quiz_generate": "POST /api/quiz/generate",
            "quiz_submit": "POST /api/quiz/submit",
            "feedback": "POST /api/feedback",
            "knowledge_graph": "GET /api/knowledge-graph/{topic}",
            "style_recommendations": "GET /api/style-recommendations",
            "system_health": "GET /api/system-health"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
