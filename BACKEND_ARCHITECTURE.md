# PedagogyIQ Backend Architecture

## Overview

PedagogyIQ is an AI/ML-driven adaptive learning system that personalizes educational content based on learner profiles, knowledge state, and learning effectiveness. The backend implements a comprehensive architecture with 7 core components.

## System Architecture Components

### 1. **Learner Profiling Module** (`learner_profiling.py`)
Implements the Index of Learning Styles (ILS) questionnaire and learner profile generation.

**Key Classes:**
- `ILSProfile`: Represents a learner's style across 4 dimensions
  - **AR (Active-Reflective)**: Preference for hands-on vs. reflective learning
  - **SI (Sensing-Intuitive)**: Preference for concrete facts vs. abstract theory
  - **VV (Visual-Verbal)**: Preference for diagrams vs. text
  - **SG (Sequential-Global)**: Preference for linear vs. holistic understanding

- `ILSProfiler`: Calculates profiles from 44-question ILS assessment
- `TeachingStyleMatcher`: Matches profiles to optimal teaching styles

**Endpoints:**
- `GET /api/ils/questions` - Get ILS questionnaire
- `POST /api/ils/profile` - Calculate learner profile

---

### 2. **Knowledge Graph Module** (`knowledge_graph.py`)
Models domain knowledge as a directed graph with concept dependencies and prerequisite relationships.

**Key Classes:**
- `KnowledgeGraph`: Manages concept nodes and prerequisites
  - Predefined graphs for: Python Programming, Data Structures, Web Development, Machine Learning
  - Methods: `get_prerequisites()`, `get_learning_path()`, `get_graph_structure()`

- `MasteryTracker`: Tracks learner's mastery level (0-1) for each concept
  - Records quiz attempts and correctness
  - Determines readiness for advanced concepts

- `ConceptSimilarity`: Calculates similarity between concepts

**Features:**
- Prerequisite validation before advancing
- Optimal learning path generation
- Mastery-based progression

---

### 3. **RL Agent Module** (`rl_agent.py`)
Uses contextual multi-armed bandit approach for dynamic teaching style selection.

**Key Classes:**
- `ContextualBandit`: Implements Thompson Sampling for exploration-exploitation
  - Tracks performance for each teaching style
  - Updates effectiveness scores based on feedback

- `StyleSelector`: Orchestrates style selection
  - Considers learner profile, performance, engagement
  - Adapts based on quiz scores, time-on-task, re-reads
  - Implements exponential decay for historical data

**Reward Function:**
```
reward = 0.4 * quiz_score + 0.2 * time_efficiency + 0.2 * (1 - re_reads/5) + 0.2 * satisfaction
```

**Endpoints:**
- `POST /api/style/select` - Select optimal teaching style

---

### 4. **RAG Pipeline Module** (`rag_pipeline.py`)
Retrieval-Augmented Generation system for grounding content in training materials.

**Key Classes:**
- `SimpleEmbedder`: TF-IDF based embedding generator
  - Cosine similarity for relevance ranking
  - L2 normalization for vector consistency

- `DocumentStore`: Manages training documents
  - Vector indexing and retrieval
  - Topic-based filtering

- `RAGPipeline`: Orchestrates retrieval and augmentation
  - Pre-loaded with domain-specific training data
  - Retrieves relevant context for content generation
  - Augments prompts with retrieved documents

**Training Data:** Python, Data Structures, Machine Learning concepts

---

### 5. **Content Generator Module** (`content_generator.py`)
Generates adaptive lesson content tailored to learner profiles and teaching styles.

**Key Classes:**
- `ContentGenerator`: Creates pedagogically appropriate content
  - Two supported teaching methods: Lecture and Project Method
  - Style-specific prompt templates for LLM integration
  - Uses the local Ollama service for generation

- `ContentQualityChecker`: Validates generated content quality

**Supported Styles:**
1. **Lecture** - A source-grounded, profile-aware interactive one-to-one tutor
2. **Project Method** - A source-grounded project tutor with milestones

**Endpoints:**
- `POST /api/lesson/generate` - Generate adaptive lesson

---

### 6. **Quiz Generator Module** (`quiz_generator.py`)
Generates and evaluates adaptive assessments with difficulty scaling.

**Key Classes:**
- `QuizQuestion`: Represents a single quiz question with metadata
  - Difficulty level (0-1)
  - Concept coverage
  - Multiple choice, true/false, short answer types

- `QuizGenerator`: Creates adaptive quizzes
  - Question bank with preset questions
  - Difficulty adaptation based on learner level
  - Fallback question generation

- `AssessmentAnalyzer`: Analyzes quiz performance
  - Identifies weak areas
  - Generates recommendations

**Endpoints:**
- `POST /api/quiz/generate` - Generate adaptive quiz
- `POST /api/quiz/submit` - Submit and evaluate quiz

---

### 7. **Feedback Loop & Adaptation** (`feedback_loop.py`)
Processes learning feedback and drives continuous system adaptation.

**Key Classes:**
- `LearningFeedback`: Captures session metrics
  - Quiz score, time-on-task, re-reads
  - Engagement and satisfaction ratings

- `AdaptationEngine`: Processes feedback and recommends adaptations
  - Updates style effectiveness estimates
  - Analyzes learning patterns
  - Generates adaptation recommendations (difficulty, style, pacing)

- `ContinuousImprovementEngine`: Tracks system health
  - Monitors overall performance trends
  - Generates improvement recommendations

**Feedback Factors:**
- Quiz Score (40% weight)
- Time Efficiency (20% weight)
- Re-reads/Comprehension (20% weight)
- Satisfaction (20% weight)

**Endpoints:**
- `POST /api/feedback` - Submit session feedback

---

## Data Models (`models.py`)

### Database Schema:
- **User**: Learner accounts
- **LearnerProfile**: ILS scores and profile category
- **ConceptNode**: Knowledge graph nodes
- **ConceptMastery**: Learner's mastery per concept
- **LearningStyle**: Recommended style per topic
- **LearningSession**: Session activity tracking
- **QuizAttempt**: Quiz results and performance
- **Feedback**: Session feedback for adaptation
- **DocumentChunk**: RAG system training documents

### Pydantic Schemas:
- API request/response validation
- Type safety for all endpoints

---

## API Endpoints Summary

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/api/health` | Service health check |
| GET | `/api/ils/questions` | Get ILS questionnaire |
| POST | `/api/ils/profile` | Calculate learner profile |
| POST | `/api/topic/select` | Select next topic |
| POST | `/api/style/select` | Select teaching style |
| POST | `/api/lesson/generate` | Generate lesson content |
| POST | `/api/quiz/generate` | Generate quiz |
| POST | `/api/quiz/submit` | Submit quiz answers |
| POST | `/api/feedback` | Submit session feedback |
| GET | `/api/knowledge-graph/{topic}` | Get topic graph |
| GET | `/api/style-recommendations` | Get style recommendations |
| GET | `/api/system-health` | Get system health metrics |

---

## Architecture Flow

```
┌─────────────────────────────────────────────────────────────┐
│                     Learner Dashboard                        │
└──────────────────────────┬──────────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
    ┌───▼────┐         ┌───▼────┐        ┌──▼────┐
    │   ILS  │         │ Topic  │        │ Style │
    │ Profil│         │ Select │        │ Select│
    └───┬────┘         └───┬────┘        └──┬────┘
        │                  │                  │
        └──────────────────┼──────────────────┘
                           │
                ┌──────────▼──────────┐
                │  Knowledge Graph   │
                │  Mastery Tracker   │
                └──────────┬──────────┘
                           │
                ┌──────────▼──────────┐
                │ Lesson Generation  │
                │  (RAG + Content)   │
                └──────────┬──────────┘
                           │
                ┌──────────▼──────────┐
                │   Quiz Generator   │
                │   Assessment       │
                └──────────┬──────────┘
                           │
                ┌──────────▼──────────┐
                │  Feedback Loop     │
                │  Adaptation Engine │
                └──────────┬──────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
    ┌───▼────┐         ┌───▼────┐        ┌──▼────┐
    │  Style │         │ Mastery│        │Concept│
    │ Update │         │ Update │        │ Adapt │
    └────────┘         └────────┘        └───────┘
```

---

## Integration Points

### With Frontend:
- All endpoints accept JSON requests
- CORS enabled for localhost:5173
- Standard HTTP status codes and error messages

### For LLM Integration:
- Content generator has templates ready for OpenAI/Anthropic APIs
- Simple embedder can be swapped with sentence-transformers
- RAG pipeline ready for advanced embedding models

### For Database:
- SQLAlchemy ORM models defined
- Ready for PostgreSQL integration
- Migration support with Alembic

---

## Configuration & Deployment

### Requirements:
- Python 3.9+
- See `requirements.txt` for dependencies
- Optional: PostgreSQL for persistent storage
- Optional: Redis for caching

### Running the Backend:
```bash
cd backend
pip install -r requirements.txt
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

### Production Considerations:
- Enable database persistence
- Integrate external LLM APIs
- Deploy with proper authentication
- Set up monitoring and logging
- Scale with load balancing

---

## Key Features

✅ **Adaptive Learning**: Personalized style selection based on ILS profiles
✅ **Progress Tracking**: Mastery-based progression through concept graphs
✅ **Continuous Feedback**: Session feedback drives system adaptation
✅ **Reinforcement Learning**: Contextual bandit for style optimization
✅ **Grounded Content**: RAG system grounds lessons in training materials
✅ **Quality Assessment**: Adaptive quizzes with difficulty scaling
✅ **System Health Monitoring**: Real-time performance analytics

---

## Future Enhancements

- [ ] Real LLM integration (GPT-4, Claude)
- [ ] Advanced embeddings (Sentence-Transformers)
- [ ] PostgreSQL persistence layer
- [ ] User authentication & authorization
- [ ] Analytics dashboard
- [ ] A/B testing framework
- [ ] Multi-language support
- [ ] Mobile app integration
- [ ] Gamification elements
- [ ] Peer collaboration features

---

## References

1. **ILS (Index of Learning Styles)** - Felder & Silverman
2. **Knowledge Graphs** - Graph theory & ontologies
3. **Contextual Bandits** - Thompson Sampling algorithms
4. **RAG (Retrieval-Augmented Generation)** - Lewis et al.
5. **Adaptive Learning** - Personalization in Education

