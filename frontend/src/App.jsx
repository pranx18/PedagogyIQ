import { useEffect, useMemo, useRef, useState } from "react";
import Welcome from "./components/Welcome.jsx";
import ILSQuiz from "./components/ILSQuiz.jsx";
import ProfilePage from "./components/ProfilePage.jsx";
import SubjectPick from "./components/SubjectPick.jsx";
import KnowledgeGraph from "./components/KnowledgeGraph.jsx";
import RLAgent from "./components/RLAgent.jsx";
import Lesson from "./components/Lesson.jsx";
import ProjectWorkbench from "./components/ProjectWorkbench.jsx";
import QuizScreen from "./components/QuizScreen.jsx";
import Results from "./components/Results.jsx";

const API_BASE = "";
const api = async (path, options = {}) => {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options
  });
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try { const body = await response.json(); message = body.detail || body.message || message; } catch {}
    throw new Error(message);
  }
  return response.json();
};

const streamApi = async (path, options = {}, onEvent = () => {}) => {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) }, ...options,
  });
  if (!response.ok || !response.body) {
    let message = `Request failed (${response.status})`;
    try { const body = await response.json(); message = body.detail || body.message || message; } catch {}
    throw new Error(message);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result = null;
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() || "";
    for (const frame of frames) {
      const line = frame.split("\n").find(item => item.startsWith("data: "));
      if (!line) continue;
      const event = JSON.parse(line.slice(6));
      if (["token", "append", "trim", "replace"].includes(event.type)) onEvent(event);
      else if (event.type === "error") throw new Error(event.message || "Tutor generation failed");
      else if (event.type === "final") result = event.data;
    }
    if (done) break;
  }
  if (!result) throw new Error("The tutor stream ended before the response was saved.");
  return result;
};

const defaultSourceText = "Functions allow a program to group reusable logic. A function can receive inputs as parameters and return a result. In Python, functions are defined with def.";

export default function App() {
  const [screen, setScreen] = useState("welcome");
  const [history, setHistory] = useState([]);
  const [userId, setUserId] = useState(null);
  const [questions, setQuestions] = useState([]);
  const [name, setName] = useState("");
  const [studentName, setStudentName] = useState("");
  const [ilsIndex, setIlsIndex] = useState(0);
  const [ilsAnswers, setIlsAnswers] = useState({});
  const [profile, setProfile] = useState(null);
  const [selectedSubject, setSelectedSubject] = useState("Python Programming");
  const [topic, setTopic] = useState(null);
  const [style, setStyle] = useState(null);
  const [lesson, setLesson] = useState(null);
  const [projectSession, setProjectSession] = useState(null);
  const [lessonSource, setLessonSource] = useState(defaultSourceText);
  const [quiz, setQuiz] = useState(null);
  const [quizLoading, setQuizLoading] = useState(false);
  const [projectGenerationError, setProjectGenerationError] = useState(false);
  const [quizIndex, setQuizIndex] = useState(0);
  const [quizAnswers, setQuizAnswers] = useState({});
  const [satisfaction, setSatisfaction] = useState(4);
  const [feedback, setFeedback] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const quizGenerationRef = useRef(null);
  const quizGenerationIdRef = useRef(0);

  useEffect(() => {
    api("/api/ils/questions").then(data => setQuestions(data.questions)).catch(e => setError(e.message));
    const savedProjectId = localStorage.getItem("pedagogyiq.activeProjectSession");
    if (savedProjectId) {
      setLoading(true);
      api(`/api/project-sessions/${encodeURIComponent(savedProjectId)}`)
        .then(saved => {
          setProjectSession(saved);
          setUserId(saved.user_id);
          setName("Learner");
          setTopic({ topic: saved.topic });
          setStyle({ style: "Project Method" });
          setProfile({ profile: saved.profile || "Active-Sensing-Visual-Sequential" });
          setScreen("project");
          setHistory([]);
        })
        .catch(() => localStorage.removeItem("pedagogyiq.activeProjectSession"))
        .finally(() => setLoading(false));
      return;
    }
    const savedTutorId = localStorage.getItem("pedagogyiq.activeStepwiseTutorSession");
    if (savedTutorId) {
      setLoading(true);
      api(`/api/tutor/session/${encodeURIComponent(savedTutorId)}`)
        .then(saved => {
          const resumedLesson = {
            lesson_id: saved.lesson_id, topic: saved.topic, concept: saved.topic,
            style: saved.style, profile: saved.profile, lesson: saved.messages?.filter(item => item.role === "assistant").at(-1)?.content || "",
            interactive: true, tutor_flow: true, tutor_session_id: saved.session_id,
            chat_session_id: saved.session_id, chat_messages: saved.messages,
            chat_progress: { current_step: saved.current_step, retry_counts: saved.retry_counts },
            chat_status: saved.status, tutor_step: saved.current_step,
            tutor_retry_count: saved.retry_count, tutor_retry_counts: saved.retry_counts,
            tutor_finished: saved.finished, tutor_awaiting_choice: saved.awaiting_choice,
            quiz_id: saved.quiz_id,
            rag_context: saved.sources, retrieved_chunks: saved.sources?.length || 0,
          };
          setLesson(resumedLesson); setUserId(saved.learner_id); setName("Learner");
          setTopic({ topic: saved.topic }); setStyle({ style: saved.style });
          setProfile({ profile: saved.profile || "Active-Sensing-Visual-Sequential" });
          setScreen("lesson"); setHistory([]);
        })
        .catch(() => localStorage.removeItem("pedagogyiq.activeStepwiseTutorSession"))
        .finally(() => setLoading(false));
      return;
    }
    const savedSessionId = localStorage.getItem("pedagogyiq.activeChatSession");
    if (!savedSessionId) return;
    setLoading(true);
    api(`/api/lesson/chat/session/${encodeURIComponent(savedSessionId)}`)
      .then(saved => {
        const resumedLesson = {
          ...saved.lesson,
          chat_session_id: saved.session_id,
          chat_messages: saved.messages,
          chat_progress: saved.progress,
          chat_status: saved.status,
          chat_summary: saved.summary
        };
        setLesson(resumedLesson);
        setUserId(saved.user_id);
        setName(saved.name || "Learner");
        setTopic({ topic: resumedLesson.topic });
        setStyle({ style: resumedLesson.style });
        setProfile({ profile: resumedLesson.profile || "Active-Sensing-Visual-Sequential" });
        setScreen("lesson");
        setHistory([]);
      })
      .catch(() => localStorage.removeItem("pedagogyiq.activeChatSession"))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!projectSession?.session_id || !["pending", "generating"].includes(projectSession.generation_status)) return;
    let active = true;
    const poll = async () => {
      while (active) {
        await new Promise(resolve => setTimeout(resolve, 1800));
        if (!active) break;
        try {
          const updated = await api(`/api/project-sessions/${encodeURIComponent(projectSession.session_id)}${userId == null ? "" : `?user_id=${encodeURIComponent(userId)}`}`);
          if (active) setProjectSession(updated);
          if (!["pending", "generating"].includes(updated.generation_status)) break;
        } catch (cause) { console.error("Could not refresh coding exercises", cause); break; }
      }
    };
    void poll();
    return () => { active = false; };
  }, [projectSession?.session_id, projectSession?.generation_status, userId]);

  const run = async (fn) => { setLoading(true); setError(""); try { return await fn(); } catch (e) { setError(e.message || "Something went wrong"); } finally { setLoading(false); } };

  const navigate = (nextScreen) => {
    setHistory(previous => [...previous, screen]);
    setScreen(nextScreen);
  };
  const goBack = () => {
    if (!history.length) return;
    setScreen(history[history.length - 1]);
    setHistory(previous => previous.slice(0, -1));
  };

  const start = (studentName) => run(async () => {
    const learnerName = studentName?.trim() || "";
    const user = await api("/api/users/test", { method: "POST", body: JSON.stringify({ name: learnerName }) });
    setUserId(user.user_id);
    setName(user.name);
    if (user.profile) {
      setProfile(user.profile);
      navigate("subject");
    } else {
      navigate("quiz");
    }
  });

  const submitProfile = (answers) => run(async () => {
    const data = await api("/api/ils/profile", { method: "POST", body: JSON.stringify({ answers, user_id: userId }) });
    setProfile(data); navigate("profile");
  });

  const startLearning = (subject) => run(async () => {
    const data = await api("/api/topic/select", { method: "POST", body: JSON.stringify({ subject, user_id: userId }) });
    setTopic(data);
    const styleData = await api("/api/style/select", { method: "POST", body: JSON.stringify({ profile: dataProfileString(profile), topic: data.topic, quiz_score: 0.5, time_on_task: 20, re_reads: 0, current_style_index: 0 }) });
    setStyle(styleData); navigate("graph");
  });

  const continueToNextTopic = () => run(async () => {
    if (!userId) throw new Error("Your learner session has expired. Please restart the learning cycle.");
    const nextTopic = await api("/api/topic/select", {
      method: "POST",
      body: JSON.stringify({ subject: selectedSubject, user_id: userId })
    });
    const nextStyle = await api("/api/style/select", {
      method: "POST",
      body: JSON.stringify({ profile: dataProfileString(profile), topic: nextTopic.topic, quiz_score: 0.5, time_on_task: 20, re_reads: 0, current_style_index: 0 })
    });

    quizGenerationIdRef.current += 1;
    quizGenerationRef.current = null;
    localStorage.removeItem("pedagogyiq.activeChatSession");
    localStorage.removeItem("pedagogyiq.activeStepwiseTutorSession");
    localStorage.removeItem("pedagogyiq.activeProjectSession");
    setTopic(nextTopic);
    setStyle(nextStyle);
    setLesson(null);
    setProjectSession(null);
    setQuiz(null);
    setQuizLoading(false);
    setQuizIndex(0);
    setQuizAnswers({});
    setSatisfaction(4);
    setFeedback(null);
    setHistory([]);
    setScreen("graph");
  });

  const createQuizForLesson = (lessonData, retry = false) => api("/api/quiz/generate", { method: "POST", body: JSON.stringify({
    topic: lessonData.concept || lessonData.topic,
    concept: lessonData.concept || lessonData.topic, subject: selectedSubject, count: 4,
    profile: dataProfileString(profile),
    fs_profile: Object.fromEntries(Object.entries(profile?.dimensions || {}).map(([key, value]) => [key, value.normalized])),
    teaching_style: lessonData.style || style?.style || "Lecture", user_id: userId, lesson_id: lessonData.lesson_id, retry,
  }) });

  const beginQuizGeneration = (lessonData) => {
    if (quizGenerationRef.current) return quizGenerationRef.current;
    const generationId = ++quizGenerationIdRef.current;
    setQuizLoading(true);
    const generation = (async () => {
      let result = lessonData.quiz_id
        ? await api(`/api/quiz/${encodeURIComponent(lessonData.quiz_id)}${userId == null ? "" : `?user_id=${encodeURIComponent(userId)}`}`)
        : await createQuizForLesson(lessonData);
      if (quizGenerationIdRef.current === generationId) setQuiz(result);
      while (result?.quiz_id && ["pending", "generating"].includes(result.status)) {
        await new Promise(resolve => setTimeout(resolve, 1800));
        if (quizGenerationIdRef.current !== generationId) return null;
        result = await api(`/api/quiz/${encodeURIComponent(result.quiz_id)}${userId == null ? "" : `?user_id=${encodeURIComponent(userId)}`}`);
        if (quizGenerationIdRef.current === generationId) setQuiz(result);
      }
      return result;
    })()
      .catch(generationError => {
        if (quizGenerationIdRef.current === generationId) {
          setQuiz({ status: "failed", generation_notice: "Quiz preparation failed. Please try again." });
          setError(generationError.message || "Could not prepare the quiz.");
        }
        return null;
      })
      .finally(() => {
        if (quizGenerationIdRef.current === generationId) {
          quizGenerationRef.current = null;
          setQuizLoading(false);
        }
      });
    quizGenerationRef.current = generation;
    return generation;
  };

  const retryQuizGeneration = async () => {
    quizGenerationIdRef.current += 1;
    quizGenerationRef.current = null;
    setQuiz(null);
    const latestLesson = { ...(lesson || {}), lesson_id: lesson?.lesson_id, topic: topic?.topic, concept: topic?.topic, style: style?.style || "Lecture" };
    const id = ++quizGenerationIdRef.current;
    setQuizLoading(true);
    const task = (async () => {
      let current = await createQuizForLesson(latestLesson, true);
      if (quizGenerationIdRef.current === id) setQuiz(current);
      while (current?.quiz_id && ["pending", "generating"].includes(current.status)) {
        await new Promise(resolve => setTimeout(resolve, 1800));
        if (quizGenerationIdRef.current !== id) return null;
        current = await api(`/api/quiz/${encodeURIComponent(current.quiz_id)}${userId == null ? "" : `?user_id=${encodeURIComponent(userId)}`}`);
        if (quizGenerationIdRef.current === id) setQuiz(current);
      }
      return current;
    })().catch(() => {
      if (quizGenerationIdRef.current === id) setQuiz({ status: "failed", generation_notice: "Quiz preparation failed. Please try again." });
      return null;
    }).finally(() => { if (quizGenerationIdRef.current === id) { quizGenerationRef.current = null; setQuizLoading(false); } });
    quizGenerationRef.current = task;
  };

  const createProjectSession = async (sourceText) => {
    const fsProfile = Object.fromEntries(Object.entries(profile?.dimensions || {}).map(([key, value]) => [key, value.normalized]));
    const practice = await api("/api/project-sessions", { method: "POST", body: JSON.stringify({
      subject: selectedSubject, topic: topic.topic, profile: dataProfileString(profile), fs_profile: fsProfile,
      source_text: sourceText, user_id: userId
    }) });
    setProjectSession(practice);
    setStyle(previous => ({ ...previous, style: "Project Method" }));
    localStorage.setItem("pedagogyiq.activeProjectSession", practice.session_id);
    localStorage.removeItem("pedagogyiq.activeChatSession");
    localStorage.removeItem("pedagogyiq.activeStepwiseTutorSession");
    navigate("project");
    return practice;
  };

  const openLesson = (sourceText = "", teachingStyle = style.style) => run(async () => {
    quizGenerationIdRef.current += 1;
    quizGenerationRef.current = null;
    setQuiz(null);
    setQuizLoading(false);
    if (teachingStyle === "Project Method") {
      setProjectGenerationError(false);
      try {
        await createProjectSession(sourceText);
      } catch (error) {
        console.error("Project exercise generation failed", error);
        setProjectGenerationError(true);
      }
      return;
    }
    const fsProfile = Object.fromEntries(Object.entries(profile?.dimensions || {}).map(([key, value]) => [key, value.normalized]));
    const data = await api("/api/tutor/message", { method: "POST", body: JSON.stringify({
      learner_id: userId, topic: topic.topic, style: teachingStyle, message: "",
      profile: dataProfileString(profile), fs_profile: fsProfile, source_text: sourceText,
      subject: selectedSubject,
    }) });
    localStorage.setItem("pedagogyiq.activeStepwiseTutorSession", data.session_id);
    localStorage.removeItem("pedagogyiq.activeChatSession");
    const lessonState = {
      lesson_id: data.lesson_id, topic: data.topic, concept: data.topic, style: data.style,
      profile: data.profile, lesson: data.reply, interactive: true, tutor_flow: true,
      tutor_session_id: data.session_id, chat_session_id: data.session_id,
      chat_messages: data.messages, chat_progress: { current_step: data.current_step, retry_counts: data.retry_counts },
      chat_status: data.status, tutor_step: data.current_step, tutor_retry_count: data.retry_count,
      tutor_retry_counts: data.retry_counts, tutor_finished: data.finished,
      tutor_awaiting_choice: data.awaiting_choice, rag_context: data.sources,
      quiz_id: data.quiz_id,
      retrieved_chunks: data.sources?.length || 0,
    };
    setLesson(lessonState);
    setQuizIndex(0);
    setQuizAnswers({});
    setSatisfaction(4);
    navigate("lesson");
    // The quiz uses already-saved learner material, so prepare it while the
    // learner continues the lesson conversation.
    void beginQuizGeneration(lessonState);
  });

  const continueFromLesson = () => run(async () => {
    if (lesson?.tutor_flow) {
      if (!lesson.tutor_finished) return;
      if (!quiz && !quizGenerationRef.current) void beginQuizGeneration(lesson);
      navigate("quizLesson");
      return;
    }
    if (lesson?.interactive && lesson.chat_session_id && lesson.chat_status !== "completed") {
      const finished = await api(`/api/lesson/chat/session/${encodeURIComponent(lesson.chat_session_id)}/finish`, {
        method: "POST",
        body: JSON.stringify({ user_id: userId })
      });
      setLesson(previous => ({ ...previous, chat_status: finished.status, chat_progress: finished.progress, chat_summary: finished.summary }));
      return;
    }
    if (lesson?.style === "Lecture" && style?.style === "Lecture") {
      await createProjectSession(lessonSource);
      return;
    }
    if (quiz) { navigate("quizLesson"); return; }
    if (!lesson) return;
    setQuizLoading(true);
    try {
      const q = await createQuizForLesson(lesson);
      setQuiz(q);
      navigate("quizLesson");
    } finally {
      setQuizLoading(false);
    }
  });

  const sendLessonChatMessage = async ({ message, onStreamEvent }) => {
    if (lesson.tutor_flow) {
      const response = await streamApi("/api/tutor/message/stream", { method: "POST", body: JSON.stringify({
        learner_id: userId, session_id: lesson.tutor_session_id, lesson_id: lesson.lesson_id,
        topic: lesson.topic, style: lesson.style, message,
      }) }, onStreamEvent);
      setLesson(previous => ({
        ...previous, lesson: response.reply, chat_messages: response.messages,
        chat_progress: { current_step: response.current_step, retry_counts: response.retry_counts },
        tutor_step: response.current_step, tutor_retry_count: response.retry_count,
        tutor_retry_counts: response.retry_counts, tutor_awaiting_choice: response.awaiting_choice,
        tutor_finished: response.finished, chat_status: response.status,
        rag_context: response.sources || previous.rag_context,
      }));
      return response;
    }
    const response = await streamApi("/api/lesson/chat/stream", {
      method: "POST",
      body: JSON.stringify({ session_id: lesson.chat_session_id, lesson_id: lesson.lesson_id, user_id: userId, message })
    }, onStreamEvent);
    setLesson(previous => ({ ...previous, chat_messages: response.messages, chat_progress: response.progress, chat_status: response.status, rag_context: response.sources || previous.rag_context, retrieved_chunks: response.sources?.length ?? previous.retrieved_chunks }));
    return response;
  };

  const projectRequest = (path, method = "POST", body = {}) => api(`/api/project-sessions/${encodeURIComponent(projectSession.session_id)}${path}`, { method, body: JSON.stringify({ ...body, user_id: userId }) });
  const retryProjectGeneration = async () => setProjectSession(await projectRequest("/retry-generation"));
  const runProjectCode = (index, sourceCode) => projectRequest(`/questions/${index}/run`, "POST", { source_code: sourceCode });
  const submitProjectCode = (index, sourceCode, elapsed_seconds) => projectRequest(`/questions/${index}/submit`, "POST", { source_code: sourceCode, elapsed_seconds });
  const getProjectHint = (index, source_code) => projectRequest(`/questions/${index}/hint`, "POST", { source_code });
  const askProjectTutor = (index, message, source_code) => projectRequest(`/questions/${index}/tutor`, "POST", { message, source_code });
  const getProjectGuide = (index) => projectRequest(`/questions/${index}/guide`);
  const nextProjectQuestion = () => projectRequest("/next");
  const finishProjectSession = async () => {
    return projectRequest("/finish");
  };

  const submitQuiz = (answers, satisfaction = 4, elapsedSeconds = 0) => run(async () => {
    const data = await api("/api/quiz/submit", { method: "POST", body: JSON.stringify({
      quiz_id: quiz.quiz_id, answers, user_id: userId,
      profile: dataProfileString(profile), style: style?.style || "Lecture",
      topic: topic?.topic || quiz.topic, time_on_task: elapsedSeconds / 60,
      re_reads: 0, engagement_level: 4.5, satisfaction_rating: satisfaction,
    }) });
    setFeedback(data); localStorage.removeItem("pedagogyiq.activeChatSession"); localStorage.removeItem("pedagogyiq.activeStepwiseTutorSession"); navigate("results");
  });

  const reset = () => {
    quizGenerationIdRef.current += 1;
    quizGenerationRef.current = null;
    localStorage.removeItem("pedagogyiq.activeChatSession");
    localStorage.removeItem("pedagogyiq.activeStepwiseTutorSession");
    localStorage.removeItem("pedagogyiq.activeProjectSession");
    setScreen("welcome"); setHistory([]); setUserId(null); setName(""); setStudentName("");
    setIlsIndex(0); setIlsAnswers({}); setProfile(null); setSelectedSubject("Python Programming");
    setTopic(null); setStyle(null); setLesson(null); setProjectSession(null); setLessonSource(defaultSourceText);
    setQuiz(null); setQuizLoading(false); setQuizIndex(0); setQuizAnswers({}); setSatisfaction(4);
    setFeedback(null); setError("");
  };
  const learnerLabel = useMemo(() => name || "Learner", [name]);

  return (
    <div className="app">
      <div className="shell">
        <header className="nav">
          <div className="brand">PEDAGOGY<span>IQ</span></div>
          {screen !== "welcome" && <div className="nav-right"><span className="learner-chip">{learnerLabel}</span>{history.length > 0 && <button className="btn secondary" onClick={goBack}>← Previous</button>}<button className="btn secondary" onClick={reset}>Restart</button></div>}
        </header>

        {error && <div className="error"><strong>We hit a snag.</strong><span>{error}</span><button onClick={() => setError("")}>×</button></div>}
        {loading && <div className="loading-line"><span /> Processing your learning state…</div>}

        {screen === "welcome" && <Welcome name={studentName} onNameChange={setStudentName} onStart={start} />}
        {screen === "quiz" && <ILSQuiz questions={questions} index={ilsIndex} answers={ilsAnswers} onIndexChange={setIlsIndex} onAnswersChange={setIlsAnswers} onComplete={submitProfile} />}
        {screen === "profile" && <ProfilePage profile={{ dimensions: profile?.dimensions || profile?.ui_profile || {}, recommended_styles: profile?.recommended_styles || [], profile_vector: profile?.profile_vector }} onContinue={() => navigate("subject")} />}
        {screen === "subject" && <SubjectPick subject={selectedSubject} onSubjectChange={setSelectedSubject} onContinue={startLearning} />}
        {screen === "graph" && <KnowledgeGraph data={{ ...topic.graph, learning_path: topic.learning_path }} topic={topic.topic} onContinue={() => navigate("agent")} />}
        {screen === "agent" && <RLAgent data={style} onStyleChange={selected => setStyle(previous => ({ ...previous, style: selected }))} onContinue={() => navigate("lessonSetup")} />}
        {screen === "lessonSetup" && <Lesson setupOnly sourceText={lessonSource} onSourceTextChange={setLessonSource} onGenerate={openLesson} topic={topic.topic} style={style.style} generationError={projectGenerationError} generationLoading={loading} />}
        {screen === "lesson" && <Lesson lesson={lesson} quiz={quiz} quizLoading={quizLoading} onChat={sendLessonChatMessage} onContinue={continueFromLesson} />}
        {screen === "project" && projectSession && <ProjectWorkbench session={projectSession} onSessionChange={setProjectSession} onRetryGeneration={retryProjectGeneration} onGuide={getProjectGuide} onRun={runProjectCode} onSubmit={submitProjectCode} onHint={getProjectHint} onTutor={askProjectTutor} onNext={nextProjectQuestion} onFinish={finishProjectSession} onContinue={continueToNextTopic} />}
        {screen === "quizLesson" && <QuizScreen quiz={quiz?.questions || []} status={quiz?.status || (quizLoading ? "generating" : "ready")} generationNotice={quiz?.generation_notice || ""} geminiUsed={quiz?.gemini_used || false} onRetry={retryQuizGeneration} onBackToMaterial={() => navigate("lessonSetup")} index={quizIndex} answers={quizAnswers} satisfaction={satisfaction} onIndexChange={setQuizIndex} onAnswersChange={setQuizAnswers} onSatisfactionChange={setSatisfaction} onComplete={submitQuiz} />}
        {screen === "results" && <Results profile={feedback?.profile} feedback={feedback} onContinue={continueToNextTopic} />}

        <footer><span>PedagogyIQ</span></footer>
      </div>
    </div>
  );
}

function dataProfileString(data) {
  if (data?.profile) return data.profile;
  const labels = Object.values(data?.ui_profile || {}).map(d => d?.dominant).filter(Boolean);
  return labels.length === 4 ? labels.join("-") : "Active-Sensing-Visual-Sequential";
}
