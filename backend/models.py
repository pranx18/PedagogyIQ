"""
Database models for PedagogyIQ system using SQLAlchemy.
Covers User, Learner Profile, Knowledge Graph, Learning Sessions, and Analytics.
"""

from datetime import datetime
from typing import List, Optional
from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, ForeignKey, JSON, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from pydantic import BaseModel, Field

Base = declarative_base()

# =====================================================================
# DATABASE MODELS
# =====================================================================

class User(Base):
    """User/Learner account model"""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    name = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    profile = relationship("LearnerProfile", uselist=False, back_populates="user")
    learning_sessions = relationship("LearningSession", back_populates="user")
    quiz_attempts = relationship("QuizAttempt", back_populates="user")


class LearnerProfile(Base):
    """Learner's ILS profile and preferences"""
    __tablename__ = "learner_profiles"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), unique=True, nullable=False)
    
    # ILS Dimensions
    ar_score = Column(Float, default=0.0)  # Active (0-11) to Reflective (0-11)
    si_score = Column(Float, default=0.0)  # Sensing (0-11) to Intuitive (0-11)
    vv_score = Column(Float, default=0.0)  # Visual (0-11) to Verbal (0-11)
    sg_score = Column(Float, default=0.0)  # Sequential (0-11) to Global (0-11)
    
    # Profile category (e.g., "Active-Sensing-Visual-Sequential")
    profile_category = Column(String, nullable=True)
    
    # Metadata
    quiz_completed = Column(Boolean, default=False)
    last_updated = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="profile")


class GeneratedLesson(Base):
    """Persist generated lesson text and the evidence used to create it."""
    __tablename__ = "generated_lessons"

    id = Column(String, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    topic_name = Column(String, nullable=False, index=True)
    teaching_style = Column(String, nullable=False)
    learner_profile = Column(String, nullable=True)
    fs_profile = Column(JSON, default=dict)
    source_context = Column(Text, nullable=False, default="")
    retrieved_sources = Column(JSON, default=list)
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class InteractiveLessonSession(Base):
    """Persist chat turns and learning progress for an interactive lesson."""
    __tablename__ = "interactive_lesson_sessions"

    id = Column(String, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    lesson_id = Column(String, ForeignKey("generated_lessons.id"), unique=True, nullable=False, index=True)
    status = Column(String, nullable=False, default="active")
    messages = Column(JSON, nullable=False, default=list)
    progress = Column(JSON, nullable=False, default=dict)
    summary = Column(JSON, nullable=False, default=dict)
    turn_count = Column(Integer, nullable=False, default=0)
    started_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)


class StepwiseTutorSession(Base):
    """Persist a deterministic four-step tutoring conversation independently."""
    __tablename__ = "stepwise_tutor_sessions"

    id = Column(String, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    lesson_id = Column(String, ForeignKey("generated_lessons.id"), unique=True, nullable=False, index=True)
    current_step = Column(Integer, nullable=False, default=1)
    retry_counts = Column(JSON, nullable=False, default=lambda: {"1": 0, "2": 0, "3": 0, "4": 0})
    state = Column(JSON, nullable=False, default=dict)
    messages = Column(JSON, nullable=False, default=list)
    status = Column(String, nullable=False, default="active")
    started_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)


class CodingPracticeSession(Base):
    """Persist generated coding exercises, attempts, and learner progress."""
    __tablename__ = "coding_practice_sessions"

    id = Column(String, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    subject = Column(String, nullable=False)
    topic_name = Column(String, nullable=False, index=True)
    learner_profile = Column(String, nullable=True)
    fs_profile = Column(JSON, nullable=False, default=dict)
    source_context = Column(Text, nullable=False, default="")
    questions = Column(JSON, nullable=False, default=list)
    progress = Column(JSON, nullable=False, default=dict)
    report = Column(JSON, nullable=False, default=dict)
    status = Column(String, nullable=False, default="active")
    generation_status = Column(String, nullable=False, default="ready")
    generation_progress = Column(JSON, nullable=False, default=dict)
    generation_config = Column(JSON, nullable=False, default=dict)
    generation_error = Column(Text, nullable=True)
    started_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)


class GeneratedQuiz(Base):
    """Persist generated questions, including answer keys for later scoring."""
    __tablename__ = "generated_quizzes"

    id = Column(String, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    lesson_id = Column(String, ForeignKey("generated_lessons.id"), nullable=True, index=True)
    topic_name = Column(String, nullable=False, index=True)
    questions = Column(JSON, nullable=False, default=list)
    status = Column(String, nullable=False, default="ready", index=True)
    is_outdated = Column(Boolean, nullable=False, default=False, index=True)
    material_fingerprint = Column(String, nullable=True, index=True)
    generation_progress = Column(JSON, nullable=False, default=dict)
    generation_config = Column(JSON, nullable=False, default=dict)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class ConceptNode(Base):
    """Knowledge Graph concept/node"""
    __tablename__ = "concept_nodes"
    
    id = Column(Integer, primary_key=True, index=True)
    topic_name = Column(String, nullable=False, index=True)
    concept_name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    difficulty_level = Column(Float, default=0.5)  # 0-1 scale
    prerequisites = Column(JSON, default=[])  # List of prerequisite concept IDs
    
    created_at = Column(DateTime, default=datetime.utcnow)


class ConceptMastery(Base):
    """Track user's mastery level for each concept"""
    __tablename__ = "concept_mastery"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    concept_id = Column(Integer, ForeignKey("concept_nodes.id"), nullable=False)
    
    mastery_score = Column(Float, default=0.0)  # 0-1 scale
    attempts = Column(Integer, default=0)
    correct_attempts = Column(Integer, default=0)
    last_attempted = Column(DateTime, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)


class LearningStyle(Base):
    """Recommended learning style for user"""
    __tablename__ = "learning_styles"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    topic_name = Column(String, nullable=False)
    
    style_name = Column(String, nullable=False)
    confidence_score = Column(Float, default=0.5)
    reason = Column(Text, nullable=True)
    
    selected_at = Column(DateTime, default=datetime.utcnow)
    effectiveness_rating = Column(Float, nullable=True)  # 1-5 scale from user feedback


class LearningSession(Base):
    """Track learning session activity"""
    __tablename__ = "learning_sessions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    topic_name = Column(String, nullable=False)
    
    style_used = Column(String, nullable=False)
    start_time = Column(DateTime, default=datetime.utcnow)
    end_time = Column(DateTime, nullable=True)
    duration_seconds = Column(Float, default=0.0)
    
    # Session metrics
    content_viewed = Column(JSON, default=[])  # List of concept IDs viewed
    re_reads = Column(Integer, default=0)  # Number of times content was reread
    time_per_concept = Column(JSON, default={})  # Dict of concept_id -> time_spent
    satisfaction_rating = Column(Float, nullable=True)  # 1-5 scale
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="learning_sessions")


class QuizAttempt(Base):
    """Track quiz attempts"""
    __tablename__ = "quiz_attempts"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    quiz_id = Column(String, nullable=True, index=True)
    topic_name = Column(String, nullable=False)
    
    questions = Column(JSON, default=[])  # List of question objects
    answers = Column(JSON, default=[])  # User's answers
    score = Column(Float, default=0.0)  # Percentage (0-100)
    time_taken_seconds = Column(Float, default=0.0)
    
    completed_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="quiz_attempts")


class Feedback(Base):
    """Continuous feedback for adaptation"""
    __tablename__ = "feedback"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    session_id = Column(Integer, ForeignKey("learning_sessions.id"), nullable=True)
    
    quiz_score = Column(Float, nullable=True)
    time_on_task = Column(Float, nullable=True)  # Minutes
    engagement_level = Column(Float, nullable=True)  # 1-5 scale
    style_effectiveness = Column(Float, nullable=True)  # 1-5 scale
    next_recommended_style = Column(String, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)


class DocumentChunk(Base):
    """Store document chunks for RAG system"""
    __tablename__ = "document_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    learner_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    material_id = Column(String, nullable=True, index=True)
    is_user_supplied = Column(Boolean, nullable=False, default=False, index=True)
    topic_name = Column(String, nullable=False, index=True)
    source_name = Column(String, nullable=True)  # Original file name
    
    chunk_text = Column(Text, nullable=False)
    chunk_index = Column(Integer, default=0)
    
    embedding = Column(JSON, nullable=True)  # Vector embedding (stored as list)
    embedding_model = Column(String, default="sentence-transformers")
    
    created_at = Column(DateTime, default=datetime.utcnow)


# =====================================================================
# PYDANTIC SCHEMAS (for API requests/responses)
# =====================================================================

class UserCreate(BaseModel):
    """Schema for creating a new user"""
    email: str
    name: str


class UserResponse(BaseModel):
    """Schema for user response"""
    id: int
    email: str
    name: str
    created_at: datetime
    
    class Config:
        from_attributes = True


class LearnerProfileResponse(BaseModel):
    """Schema for learner profile response"""
    id: int
    ar_score: float
    si_score: float
    vv_score: float
    sg_score: float
    profile_category: Optional[str]
    quiz_completed: bool
    
    class Config:
        from_attributes = True


class ConceptNodeResponse(BaseModel):
    """Schema for concept node response"""
    id: int
    topic_name: str
    concept_name: str
    description: Optional[str]
    difficulty_level: float
    prerequisites: List[int]
    
    class Config:
        from_attributes = True


class ConceptMasteryResponse(BaseModel):
    """Schema for concept mastery response"""
    id: int
    user_id: int
    concept_id: int
    mastery_score: float
    attempts: int
    correct_attempts: int
    
    class Config:
        from_attributes = True


class LearningStyleResponse(BaseModel):
    """Schema for learning style response"""
    id: int
    style_name: str
    confidence_score: float
    reason: Optional[str]
    
    class Config:
        from_attributes = True


class QuizQuestion(BaseModel):
    """Schema for a quiz question"""
    id: int
    question: str
    options: List[str]
    correct_option: int
    explanation: Optional[str] = None
    difficulty: float = 0.5
    topic: str = ""
    concept: str = ""
    question_type: str = "multiple_choice"
    difficulty_band: str = "medium"
    evidence: Optional[str] = None
    source_chunk_id: Optional[int] = None


class QuizResponse(BaseModel):
    """Schema for quiz response"""
    id: int
    topic_name: str
    questions: List[QuizQuestion]
    score: Optional[float] = None
    time_taken_seconds: Optional[float] = None
    
    class Config:
        from_attributes = True


class LearningSessionResponse(BaseModel):
    """Schema for learning session response"""
    id: int
    topic_name: str
    style_used: str
    duration_seconds: float
    content_viewed: List[int]
    satisfaction_rating: Optional[float]
    
    class Config:
        from_attributes = True


class FeedbackRequest(BaseModel):
    """Schema for feedback submission"""
    profile: str  # ILS profile string
    style: str
    quiz_score: Optional[float] = None
    time_on_task: Optional[float] = None
    re_reads: Optional[int] = None
    current_style_index: Optional[int] = None


class FeedbackResponse(BaseModel):
    """Schema for feedback response"""
    id: int
    style_effectiveness: Optional[float]
    next_recommended_style: Optional[str]
    
    class Config:
        from_attributes = True
