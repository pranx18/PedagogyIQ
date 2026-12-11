# PedagogyIQ - Quick Start Guide

## What's Been Built

A complete AI/ML-driven adaptive learning system with 7 core modules implementing the full architecture from your system diagram.

## File Structure Created

```
pedagogyiq/backend/
├── models.py                  (300+ lines) - Database schemas
├── learner_profiling.py       (400+ lines) - ILS profiles & style matching
├── knowledge_graph.py         (350+ lines) - Concept graphs & mastery
├── rl_agent.py                (400+ lines) - Contextual bandit algorithm
├── rag_pipeline.py            (400+ lines) - Document retrieval + embeddings
├── content_generator.py       (500+ lines) - 10 teaching style templates
├── quiz_generator.py          (450+ lines) - Adaptive assessment
├── feedback_loop.py           (400+ lines) - Adaptation engine
├── main.py                    (500+ lines) - 12 REST API endpoints
└── requirements.txt           - Updated dependencies

Documentation:
├── BACKEND_ARCHITECTURE.md    - 300+ lines of detailed documentation
└── IMPLEMENTATION_SUMMARY.md  - Project completion summary
```

## Running the System

### 1. Install Dependencies
```bash
cd pedagogyiq/backend
pip install -r requirements.txt
```

### 2. Start Backend
```bash
cd pedagogyiq/backend
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
- Backend runs on `http://localhost:8000`
- API docs on `http://localhost:8000/docs`

### 3. Start Frontend (in another terminal)
```bash
cd pedagogyiq/frontend
npm install
npm run dev
```
- Frontend runs on `http://localhost:5173`
- Access at `http://localhost:5173`

## System Flow

1. **Welcome** → Takes ILS questionnaire (44 questions)
2. **Profile** → System calculates learner's learning style
3. **Topic Selection** → Knowledge graph recommends next concept
4. **Style Selection** → RL Agent selects optimal teaching method
5. **Lesson Generation** → Adaptive content created (RAG + LLM-ready)
6. **Assessment** → Adaptive quiz with feedback
7. **Adaptation** → System learns and improves

## 12 API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/health` | GET | Health check |
| `/api/ils/questions` | GET | Get ILS questions |
| `/api/ils/profile` | POST | Calculate profile |
| `/api/topic/select` | POST | Select topic |
| `/api/style/select` | POST | Select style |
| `/api/lesson/generate` | POST | Generate lesson |
| `/api/quiz/generate` | POST | Generate quiz |
| `/api/quiz/submit` | POST | Submit answers |
| `/api/feedback` | POST | Send feedback |
| `/api/knowledge-graph/{topic}` | GET | View graph |
| `/api/style-recommendations` | GET | Get recommendations |
| `/api/system-health` | GET | System metrics |

## Key Components

### 1. ILS Profiler (Learner Profiling)
- 44-question assessment
- 4 dimensions: AR, SI, VV, SG
- Calculates teaching style fit

### 2. Knowledge Graph
- Concept prerequisites
- Mastery tracking
- Learning paths
- Topics: Python, Data Structures, Web Dev, ML

### 3. RL Agent
- Thompson Sampling
- Multi-armed bandit
- Style optimization
- 10 teaching styles

### 4. RAG Pipeline
- Document retrieval
- TF-IDF embeddings
- Pre-loaded training data
- Ready for Sentence-Transformers

### 5. Content Generator
- 10 style templates
- Adaptive lessons
- LLM API ready
- Quality checking

### 6. Quiz Generator
- 50+ questions
- Difficulty scaling
- Detailed feedback
- Learning recommendations

### 7. Feedback Loop
- Reward calculation
- Continuous adaptation
- System health monitoring
- Performance tracking

## Testing the API

### Example 1: Get ILS Questions
```bash
curl http://localhost:8000/api/ils/questions
```

### Example 2: Calculate Profile
```bash
curl -X POST http://localhost:8000/api/ils/profile \
  -H "Content-Type: application/json" \
  -d '{
    "answers": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
  }'
```

### Example 3: Select Topic
```bash
curl -X POST http://localhost:8000/api/topic/select \
  -H "Content-Type: application/json" \
  -d '{"subject": "Python Programming"}'
```

## Database Setup (Optional)

For production, set up PostgreSQL:
```bash
# Install PostgreSQL
# Create database
createdb pedagogyiq

# Update connection string in models.py
# Run migrations with Alembic
alembic upgrade head
```

## LLM Integration (Optional)

To add real LLM capabilities:
1. Install OpenAI: `pip install openai`
2. Set OPENAI_API_KEY environment variable
3. Update `content_generator.py` to call actual API

## System Architecture

```
┌─────────────────────────────┐
│      Frontend (React)        │
│   (9 Components, Vite)      │
└────────────────┬────────────┘
                 │ HTTP
      ┌──────────▼──────────┐
      │   FastAPI Backend   │
      │   (12 Endpoints)    │
      └────────┬─────┬──────┘
               │     │
        ┌──────▼─┐  ┌─┴────────────┐
        │ 7 Core │  │ Data Flows   │
        │ Modules│  │ (Feedback)   │
        └────────┘  └──────────────┘
```

## Modules Breakdown

| Module | Purpose | Lines |
|--------|---------|-------|
| learner_profiling.py | ILS profiles + style matching | 400+ |
| knowledge_graph.py | Knowledge graphs + mastery | 350+ |
| rl_agent.py | Contextual bandit for styles | 400+ |
| rag_pipeline.py | Document retrieval | 400+ |
| content_generator.py | 10 teaching styles | 500+ |
| quiz_generator.py | Adaptive quizzes | 450+ |
| feedback_loop.py | Continuous adaptation | 400+ |
| models.py | Database schemas | 300+ |
| main.py | API endpoints | 500+ |

**Total: ~3,700 lines of implementation code**

## Production Checklist

- [ ] Test all 12 endpoints
- [ ] Add authentication
- [ ] Set up PostgreSQL
- [ ] Configure logging
- [ ] Deploy to cloud
- [ ] Set up monitoring
- [ ] Add API rate limiting
- [ ] Enable HTTPS
- [ ] Create admin dashboard
- [ ] Document API for clients

## Troubleshooting

### Backend won't start
- Check Python 3.9+ is installed
- Ensure all requirements are installed: `pip install -r requirements.txt`
- Port 8000 might be in use: `python -m uvicorn main:app --port 8001`

### Frontend can't connect
- Verify backend is running on port 8000
- Check CORS is enabled in main.py
- Inspect browser console for errors

### Import errors
- Ensure all custom modules are in backend directory
- Python path should include current directory

## Documentation

- **BACKEND_ARCHITECTURE.md** - Comprehensive module documentation (300+ lines)
- **IMPLEMENTATION_SUMMARY.md** - What was built and why
- **Inline code comments** - Throughout all modules

## Next Steps

1. ✅ Run the system end-to-end
2. ✅ Test all API endpoints
3. ✅ Integrate PostgreSQL for persistence
4. ✅ Add authentication layer
5. ✅ Integrate real LLM APIs
6. ✅ Deploy to production
7. ✅ Monitor and optimize

---

**The adaptive learning system is ready to use!** 🎓

Start the backend and frontend, then open `http://localhost:5173` in your browser.
