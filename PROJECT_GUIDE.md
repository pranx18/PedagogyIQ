# PedagogyIQ Project Guide

**Last reviewed:** 3 November 2026  
**Project type:** Local adaptive learning prototype  
**Main stack:** React + Vite, FastAPI, SQLAlchemy + SQLite, local Ollama

This file describes the current codebase and how its pieces fit together. Older files such as `QUICKSTART.md`, `IMPLEMENTATION_SUMMARY.md`, and `BACKEND_ARCHITECTURE.md` contain useful background, but some statements in them describe earlier designs and do not match the current runtime. This guide follows the current source code.

## What the application does

PedagogyIQ guides a learner through a personalized lesson cycle:

1. A learner enters a name. A completed profile with the same name is reused; otherwise the learner is asked to take the 44-question ILS questionnaire.
2. The profile page displays the four ILS dimensions and recommended teaching methods.
3. The learner selects a learning domain. A prerequisite graph chooses an eligible concept.
4. A contextual bandit selects one of two teaching methods: Lecture or Project Method. The learner can change that method before generating the lesson.
5. The lesson pipeline retrieves relevant material, then asks local Ollama/Qwen to generate source-grounded content in the chosen method. Both methods run as interactive, profile-aware tutor chats.
6. A quiz is generated only from learner-supplied study material. Its background job starts when material is submitted, while tutor replies are served at higher priority. Submitting answers records a score and updates mastery and feedback records.

The app is a local prototype. It does not provide secure authentication or production-grade privacy controls.

## Repository layout

```text
pedagogyiq/
├── PROJECT_GUIDE.md
├── README.md
├── QUICKSTART.md
├── IMPLEMENTATION_SUMMARY.md
├── BACKEND_ARCHITECTURE.md
├── backend/
│   ├── main.py                 FastAPI routes and application wiring
│   ├── models.py               SQLAlchemy database tables
│   ├── learner_profiling.py    ILS scoring and profile/style matching
│   ├── knowledge_graph.py      Prerequisites, learning paths, mastery helper
│   ├── rl_agent.py             Contextual bandit style selection
│   ├── rag_pipeline.py         In-memory TF-IDF retrieval pipeline
│   ├── lesson_generation.py    Method prompts, interactive tutor turns, and Ollama calls
│   ├── llm_service.py          Task-configured model adapter and shared priority queue
│   ├── content_generator.py    Template-based lesson fallback
│   ├── quiz_generator.py       Quiz generation, fallbacks, and evaluation
│   ├── feedback_loop.py        Adaptation and reward calculations
│   ├── pedagogyiq.db           SQLite database used by the backend
│   ├── requirements.txt        Runtime Python packages
│   ├── requirements-ml.txt     Optional heavyweight packages
│   └── test_lesson.py          Manual smoke script for POST /lesson
└── frontend/
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── App.jsx             Main screens, navigation, and API calls
        └── components/         Welcome, ILS, profile, graph, lesson, quiz, results
```

## Main technologies

- **Frontend:** React 18 and Vite 5; plain JavaScript/JSX and CSS.
- **Backend:** FastAPI, Pydantic, SQLAlchemy, NetworkX, and Requests.
- **Database:** SQLite at `backend/pedagogyiq.db`.
- **LLM providers:** Tutor and coding generation use Ollama at `http://localhost:11434` by default. Quiz generation uses automatic selection: Gemini when `GEMINI_API_KEY` is set, otherwise Ollama. Gemini request failures fall back to Ollama.
- **Retrieval:** A lightweight in-memory TF-IDF and cosine-similarity implementation. The current runtime does not use ChromaDB or a remote embedding service.

## Run the project

### Requirements

- Python 3.10 or newer
- Node.js 18 or newer
- Ollama installed locally for LLM lesson and quiz generation
- The `qwen2.5:0.5b-instruct` model pulled into Ollama
- Docker Desktop installed and running to execute Project Method submissions in isolated containers

### Prepare Ollama

```powershell
ollama pull qwen2.5:0.5b-instruct
ollama run qwen2.5:0.5b-instruct
```

Ollama normally keeps its local service available at `http://localhost:11434`. The tutor and coding tasks use it by default. Quiz generation uses Gemini when `GEMINI_API_KEY` is present and otherwise uses Ollama. `LLM_PROVIDER_QUIZ=ollama` or `LLM_PROVIDER_QUIZ=gemini` can explicitly force a provider; a Gemini request failure falls back to Ollama.

### Prepare the coding sandbox (Windows PowerShell)

Install and start Docker Desktop, then, from the project root, pull the Python base image and build the local sandbox image:

```powershell
docker pull python:3.12-alpine
docker build -t pedagogyiq-python-sandbox:latest -f pedagogyiq/backend/sandbox/Dockerfile pedagogyiq/backend
docker image inspect pedagogyiq-python-sandbox:latest
```

The backend invokes Docker for each test case. Each case runs in its own disposable container with no network, a read-only root, no Linux capabilities, no host filesystem mounts, and CPU, memory, process, and time limits. Hidden expected outputs stay in the backend and are not mounted into the sandbox. If Docker or its image is missing, the API returns an error instead of executing code in FastAPI.

### Start the backend (Windows PowerShell)

From the project folder:

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

If the virtual environment does not exist yet:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

API root: `http://127.0.0.1:8000/`  
Interactive API documentation: `http://127.0.0.1:8000/docs`

### Start the frontend

In a second terminal, from the project folder:

```powershell
cd frontend
npm install
npm run dev
```

Vite normally serves `http://127.0.0.1:5173` and proxies `/api` requests to the backend on port 8000, as configured in `frontend/vite.config.js`.

If either port is occupied, stop the older process or update both the Vite proxy target and backend port. During the last local run, the older processes occupied 5173 and 8000, so the current app was started at `http://127.0.0.1:5174` with the backend at `http://127.0.0.1:8001`. The temporary Vite configuration used for that run was removed; the checked-in `vite.config.js` still targets port 8000.

## Learner flow and frontend files

`frontend/src/App.jsx` owns the current screen, learner ID, profile, selected topic/style, lesson, quiz answers, and feedback. Back/Continue navigation uses React state while the page remains open. The lesson screen appears as soon as lesson generation finishes; quiz generation continues in the background while the learner reads.

| Screen/component | Purpose |
|---|---|
| `Welcome.jsx` | Enter a learner name and begin or resume. |
| `ILSQuiz.jsx` | Answer the 44-item assessment for a new or unfinished learner. |
| `ProfilePage.jsx` | View ILS gauges, recommended style chips, and profile vector. |
| `SubjectPick.jsx` | Choose Python Programming, Machine Learning, or Data Structures. |
| `KnowledgeGraph.jsx` | View the domain's concept graph and learning path. |
| `RLAgent.jsx` | View/change the selected teaching method. |
| `Lesson.jsx` | Supply learning material and view generated lesson content. |
| `QuizScreen.jsx` | Answer the lesson quiz. |
| `Results.jsx` | Review score, feedback, mastery, and next topic. |

When a named learner with a completed profile returns, `POST /api/users/test` returns the saved profile and ID. The UI skips the questionnaire and profile screen and goes to domain selection. New learners and existing learners without a completed profile continue to the questionnaire.

**Name matching is not login:** matching is case-insensitive and reuses the most recently updated completed profile for that name. Anyone who enters that name can be treated as that learner. Do not use this approach for private or production user data without adding authentication.

## Backend modules

- `learner_profiling.py`: calculates four ILS scores (AR, SI, VV, SG), labels profile dimensions, and ranks teaching methods.
- `knowledge_graph.py`: stores predefined concept prerequisite graphs and computes eligible next concepts and learning paths.
- `rl_agent.py`: combines profile compatibility and feedback rewards to select a teaching method through a contextual bandit.
- `rag_pipeline.py`: keeps seeded and user-supplied learning material in process memory, retrieves candidate chunks using TF-IDF/cosine similarity, and returns source metadata.
- `lesson_generation.py`: supports Lecture and Project Method. Both use short, source-grounded Ollama chat turns adapted to the learner profile. Generation stays local.
- `coding_practice.py`: generates five source-grounded Python exercises locally, validates their public and hidden cases, and runs learner code only in a restricted Docker container.
- `sandbox/Dockerfile`: minimal Python image used by the disposable runner containers.
- `test_coding_practice.py`: checks test-case validation, Docker isolation flags, persisted practice progress, and result reports with Docker and Ollama mocked.
- Interactive tutor turns are persisted in the `interactive_lesson_sessions` SQLite table. They store the message history, evaluated responses, progress, misconceptions, status, and final summary so a browser refresh can resume an active session.
- `content_generator.py`: supplies template-based lesson generation when the style-specific request path encounters a Requests connection error.
- `quiz_generator.py`: generates verified questions from persisted learner-supplied material with local Ollama and uses a quote-checked rule fallback if needed; evaluates answer keys. Quiz progress is checkpointed in `generated_quizzes`.
- `llm_service.py` and `generation_jobs.py`: route model calls through one serialized priority queue and run durable, restartable quiz/coding jobs in process. Tutor replies have higher priority than background generation.
- `feedback_loop.py`: computes feedback rewards and adaptation guidance.
- `main.py`: wires modules together, handles API requests, validates learner IDs, stores data, and initializes/migrates SQLite schema at startup.

## HTTP API

The current routes are defined in `backend/main.py`:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Backend health and component list. |
| `GET` | `/api/ils/questions` | Return the 44 assessment questions. |
| `POST` | `/api/users/test` | Find or create a named learner; return a completed saved profile if available. |
| `POST` | `/api/ils/profile` | Score answers and save the learner's profile when `user_id` is provided. |
| `POST` | `/api/topic/select` | Choose a concept from the selected domain's graph. |
| `POST` | `/api/style/select` | Select a teaching style from learner context and bandit state. |
| `POST` | `/api/lesson/generate` | Retrieve context, generate a style-specific lesson, and save it. |
| `POST` | `/api/project-sessions` | Generate and persist five Python coding challenges from retrieved course material. |
| `GET` | `/api/project-sessions/{session_id}` | Resume a coding session and load its questions and progress without hidden tests. |
| `POST` | `/api/project-sessions/{session_id}/questions/{question_index}/run` | Run the public sample in the isolated Docker sandbox. |
| `POST` | `/api/project-sessions/{session_id}/questions/{question_index}/submit` | Evaluate public and hidden cases, then persist attempts and mastery progress. |
| `POST` | `/api/project-sessions/{session_id}/questions/{question_index}/hint` | Return the next progressive hint. |
| `POST` | `/api/project-sessions/{session_id}/questions/{question_index}/tutor` | Ask the local AI tutor about the current exercise and code. |
| `POST` | `/api/project-sessions/{session_id}/next` | Advance only after all tests pass for the current question. |
| `POST` | `/api/project-sessions/{session_id}/finish` | Complete the session and persist a learning report. |
| `POST` | `/api/lesson/chat` | Continue a saved Lecture or Project Method lesson as a tutor chat. |
| `GET` | `/api/lesson/chat/session/{session_id}` | Load persisted lesson chat history and progress for resuming. |
| `POST` | `/api/lesson/chat/session/{session_id}/finish` | Complete the interactive session and return its learning summary. |
| `POST` | `/lesson` | Direct style-specific lesson generation from supplied RAG context. |
| `POST` | `/api/quiz/generate` | Start or reuse a material-based quiz job and return its current status. |
| `GET` | `/api/quiz/{quiz_id}` | Read quiz progress or retrieve the finished quiz. |
| `POST` | `/api/quiz/submit` | Legacy quiz submission route. The frontend's main flow uses `/api/feedback`. |
| `POST` | `/api/feedback` | Score a saved quiz; persist session, attempt, feedback, and mastery. |
| `GET` | `/api/knowledge-graph/{topic}` | Return a domain graph. |
| `GET` | `/api/style-recommendations` | Return bandit style statistics. |
| `GET` | `/api/system-health` | Return adaptation/feedback metrics. |
| `GET` | `/` | Return API endpoint overview. |

For request and response schemas, use the running Swagger UI at `/docs`.

### Example: direct lesson endpoint

```json
{
  "topic": "Recursion",
  "teaching_style": "Lecture",
  "fs_profile": {"AR": 0.82, "SI": 0.45, "VV": 0.91, "SG": 0.64},
  "rag_context": "A recursive function calls itself to solve a smaller instance. A base case stops recursion."
}
```

`backend/test_lesson.py` sends a sample request to `http://127.0.0.1:8000/lesson`.

Run the backend checks from `backend/` with `python -m unittest test_interactive_lessons test_coding_practice -v`. These mock Ollama and Docker to keep checks fast while exercising both tutor styles, code-test evaluation, SQLite progress, and reports. To run learner code locally, Docker Desktop and the sandbox image above must be available.

## SQLite data

Database file: `backend/pedagogyiq.db`. `main.py` calls `Base.metadata.create_all()` at startup and adds the `quiz_attempts.quiz_id` column to older databases when needed. Keep a backup before manually editing or replacing this file.

| Table/model | Stored information |
|---|---|
| `users` / `User` | Learner name, local test email, timestamps. |
| `learner_profiles` / `LearnerProfile` | Four ILS scores, category, completion status. |
| `generated_lessons` / `GeneratedLesson` | Lesson content, topic/style/profile, retrieved source context/chunks, owner, timestamp. |
| `interactive_lesson_sessions` / `InteractiveLessonSession` | Tutor message history, answer evaluations, progress, misconceptions, active/completed status, and final summary. |
| `coding_practice_sessions` / `CodingPracticeSession` | Generated challenge set including private test cases, source grounding, code attempts, hints, mastery tags, status, and final report. |
| `generated_quizzes` / `GeneratedQuiz` | Quiz questions and answer keys, owner, linked lesson, timestamp. |
| `learning_sessions` / `LearningSession` | Topic, style, duration, satisfaction, session timestamps. |
| `quiz_attempts` / `QuizAttempt` | Quiz ID, question snapshot, submitted answers, score, duration. |
| `feedback` / `Feedback` | Session score, engagement/satisfaction, recommended style. |
| `concept_nodes` / `ConceptNode` | Topic graph concepts and prerequisite data. |
| `concept_mastery` / `ConceptMastery` | Per-user attempts, correct answers, mastery score, last attempt. |
| `learning_styles` / `LearningStyle` | Style recommendation/effectiveness model. |
| `document_chunks` / `DocumentChunk` | ORM model for stored document chunks; current RAG retrieval itself is in memory. |

Knowledge graph definitions and contextual-bandit history are currently process memory. Learner profiles, generated lessons/quizzes, attempts, sessions, feedback, and mastery are stored in SQLite.

## Current limitations and issues observed

These are important when interpreting the app's output:

1. **ILS polarity needs correction.** In the current profiler, the score calculation counts A answers but its sign convention makes an all-A response pattern appear as the opposite pole. This can reverse dimension labels, gauges, and profile-based style recommendations. Existing saved profile scores were generated by that behavior.
2. **There are two style rankers.** The profile page uses `TeachingStyleMatcher`, while the later selection uses the contextual bandit in `rl_agent.py`. They can disagree; the bandit also explores and incorporates in-memory rewards.
3. **LLM grounding is not guaranteed.** Prompts request source-grounded claims and citations, but Qwen may still introduce unsupported examples or facts. Treat citations and generated examples as model output that needs review.
4. **Quiz generation may be slow or fall back.** Questions are generated one at a time from supplied material. If Gemini is selected but unavailable or fails, generation falls back to local Ollama; quote-verified rule questions are used if model output cannot be validated.
5. **Authentication is absent.** Reusing learners by name is convenient for a prototype, not a secure account system.
6. **Some adaptation state is not durable.** The SQLite mastery history is persisted, but the current bandit reward history and RAG document store are in-memory and reset when the backend process restarts.
7. **Most frontend navigation state is in memory.** Back/Continue retains state while the app is open. Active interactive chat sessions are the exception: the session ID is kept in local storage and its messages/progress are restored from SQLite after a refresh. The ordinary lesson/quiz navigation state is not generally restored.

## Dependency files

Task model configuration is read from `LLM_MODEL_TUTOR`, `LLM_MODEL_QUIZ`, and `LLM_MODEL_CODING`. `LLM_PROVIDER_QUIZ` defaults to `auto`: Gemini (`gemini-3.5-flash`) is selected when `GEMINI_API_KEY` is present; otherwise quiz generation uses local Ollama with `qwen2.5:3b`. Set `LLM_PROVIDER_QUIZ=ollama` or `LLM_PROVIDER_QUIZ=gemini` to force a provider. Gemini network, timeout, quota, or HTTP failures fall back to Ollama. Tutor and coding providers default to Ollama with `qwen2.5:3b`.

Backend runtime packages are listed in `backend/requirements.txt`: FastAPI, Uvicorn, Pydantic, NetworkX, SQLAlchemy, and Requests. Frontend packages are listed in `frontend/package.json`: React, React DOM, Vite, and the Vite React plugin.

`backend/requirements-ml.txt` lists optional heavyweight libraries (including ChromaDB, Transformers, Sentence Transformers, PyTorch, and Stable-Baselines3). The current runtime does not require them.

## Private testing

Use only sample study material and a throwaway Gemini API key. Do not put a key in source code, `.env`, command-line arguments, prompts, or screenshots. The Gemini adapter sends its credential in the `x-goog-api-key` request header; logs and API errors omit request headers and credential details. The native Gemini `generateContent` REST format is documented in the [Gemini API guide](https://ai.google.dev/gemini-api/docs/get-started).

### Dry-run mode

Dry-run makes no Gemini request and does not require `GEMINI_API_KEY`. It appends the credential-redacted request body (including system instructions and supplied text) to the ignored file `backend/dryrun_prompts.log`, then calls the configured Ollama fallback. Make sure Ollama is running. From the project root in Windows PowerShell:

```powershell
$env:LLM_PROVIDER_QUIZ = "gemini"
$env:LLM_PROVIDER_CODING = "gemini"
$env:LLM_MODEL_QUIZ = "gemini-3.5-flash"
$env:LLM_MODEL_CODING = "gemini-3.5-flash"
$env:LLM_DRY_RUN = "1"
cd backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Use sample material only: the dry-run prompt log contains the prompts and study text, although credential-like strings are redacted. Remove the log after reviewing it:

```powershell
Remove-Item .\backend\dryrun_prompts.log -ErrorAction SilentlyContinue
```

### Private Gemini run

Set a throwaway key in the current PowerShell session only. Do not save it in a script or project file:

```powershell
$env:GEMINI_API_KEY = "<throwaway-key>"
.\backend\run_private_test.ps1
```

The script refuses to start if the variable is missing. It uses SQLite's backup API to make a temporary database copy, points the backend only at that copy, and binds Uvicorn to `127.0.0.1:8000`. It removes the temporary copy and restores its other environment overrides when stopped with Ctrl+C. The key remains only in the current PowerShell process after the script exits. The quiz screen shows the Google data-use notice only after a Gemini request is actually attempted for that quiz.

After testing, remove it from that terminal and revoke/delete the throwaway key in Google AI Studio:

```powershell
Remove-Item Env:GEMINI_API_KEY
```

