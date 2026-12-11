import { useRef, useState } from "react";

export default function QuizScreen({ quiz = [], status = "ready", generationNotice = "", geminiUsed = false, onRetry, onBackToMaterial, index, answers, satisfaction, onIndexChange, onAnswersChange, onSatisfactionChange, onComplete }) {
  const [confirming, setConfirming] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const startedAt = useRef(Date.now());
  const q = quiz[index];
  if (status === "pending" || status === "generating") return <section className="card" aria-live="polite">
    {geminiUsed && <div className="quiz-generation-notice" role="status">Your study material is sent to Google to build the quiz.</div>}
    <h2>Preparing your quiz...</h2>
    <p className="muted" role="status">{generationNotice || "Your quiz is being prepared from your study material."}</p>
    <div className="actions"><button className="btn secondary" onClick={onBackToMaterial}>Back to material input</button></div>
  </section>;
  if (!q) return <section className="card">
    {geminiUsed && <div className="quiz-generation-notice" role="status">Your study material is sent to Google to build the quiz.</div>}
    <h2>{status === "pending" || status === "generating" ? "Preparing your quiz..." : status === "failed" ? "Quiz preparation failed" : status === "no_material" ? "Add your study material" : "More material needed"}</h2>
    <p className="muted" role="status">{generationNotice || (status === "pending" || status === "generating" ? "Your quiz is being prepared from your study material." : "There are no questions to show yet.")}</p>
    <div className="actions">
      {(status === "no_material" || status === "insufficient_material") && <button className="btn" onClick={onBackToMaterial}>Back to material input</button>}
      {status === "failed" && <button className="btn" onClick={onRetry}>Retry</button>}
      {(status === "pending" || status === "generating") && <button className="btn secondary" onClick={onBackToMaterial}>Back to lesson</button>}
    </div>
  </section>;

  const selected = answers[q.id];
  const progress = ((index + 1) / quiz.length) * 100;
  const answeredCount = quiz.filter(question => answers[question.id] !== undefined).length;
  const allAnswered = answeredCount === quiz.length;
  const choose = (value) => onAnswersChange({ ...answers, [q.id]: value });
  const submit = async () => {
    setSubmitting(true);
    try {
      await onComplete(answers, satisfaction, Math.round((Date.now() - startedAt.current) / 1000));
    } finally {
      setSubmitting(false);
      setConfirming(false);
    }
  };

  return (
    <section className="card quiz-card">
      {geminiUsed && <div className="quiz-generation-notice" role="status">Your study material is sent to Google to build the quiz.</div>}
      {generationNotice && <div className="quiz-generation-notice" role="status">{generationNotice}</div>}
      <div className="progress"><div style={{ width: `${progress}%` }} /></div>
      <div className="quiz-meta"><span>Question {index + 1} of {quiz.length}</span><span>{q.difficulty_band || "Adaptive"} difficulty · {q.type?.replaceAll("_", " ") || "Question"}</span></div>
      <div className="question">{q.question}</div>
      <div className="choice-stack">
        {q.options.map((option, optionIndex) => <button key={optionIndex} className={`choice ${selected === optionIndex ? "selected" : ""}`} aria-pressed={selected === optionIndex} onClick={() => choose(optionIndex)}>
          <span className="choice-label">{String.fromCharCode(65 + optionIndex)}</span><span>{option}</span>
        </button>)}
      </div>
      <div className="actions quiz-actions">
        <button className="btn secondary" disabled={index === 0} onClick={() => onIndexChange(index - 1)}>← Previous</button>
        {index < quiz.length - 1 ? <button className="btn" onClick={() => onIndexChange(index + 1)}>Next →</button> : <button className="btn success" disabled={!allAnswered} onClick={() => setConfirming(true)}>Submit Quiz</button>}
      </div>
      {confirming && <div className="quiz-submit-confirm" role="alertdialog" aria-labelledby="quiz-confirm-title" aria-describedby="quiz-confirm-description">
        <div><strong id="quiz-confirm-title">Submit your quiz?</strong><p id="quiz-confirm-description">You answered {answeredCount} of {quiz.length} questions. Your score and answer explanations will appear after submission.</p></div>
        <div className="actions"><button className="btn secondary" disabled={submitting} onClick={() => setConfirming(false)}>Keep reviewing</button><button className="btn success" disabled={submitting} onClick={submit}>{submitting ? "Submitting…" : "Confirm submission"}</button></div>
      </div>}
      <div className="satisfaction">
        <label className="muted small">How useful was this learning cycle? <strong>{satisfaction}/5</strong></label>
        <input type="range" min="1" max="5" value={satisfaction} onChange={event => onSatisfactionChange(Number(event.target.value))} />
      </div>
    </section>
  );
}
