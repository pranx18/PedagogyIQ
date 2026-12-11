export default function ILSQuiz({ questions, index, answers, onIndexChange, onAnswersChange, onComplete }) {
  const q = questions[index];

  const choose = (value) => {
    const next = { ...answers, [q.id]: value };
    onAnswersChange(next);
    if (index < questions.length - 1) {
      setTimeout(() => onIndexChange(index + 1), 180);
    } else {
      // The API expects a 44-item binary list: 0 = A, 1 = B.
      const normalized = questions.map(question => next[question.id] === "b" ? 1 : 0);
      setTimeout(() => onComplete(normalized), 250);
    }
  };

  if (!q) return <div className="card">Loading questionnaire…</div>;

  const progress = ((index + 1) / questions.length) * 100;

  return (
    <section className="card quiz-card">
      <div className="progress"><div style={{ width: `${progress}%` }} /></div>
      <div className="quiz-meta">
        <span>Question {index + 1} of {questions.length}</span>
        <span>{q.dimension}</span>
      </div>
      <div className="question">{q.text}</div>
      <div className="choice-stack">
        <button className={`choice ${answers[q.id] === "a" ? "selected" : ""}`} onClick={() => choose("a")}>
          <span className="choice-label">A</span><span>{q.a}</span>
        </button>
        <button className={`choice ${answers[q.id] === "b" ? "selected" : ""}`} onClick={() => choose("b")}>
          <span className="choice-label">B</span><span>{q.b}</span>
        </button>
      </div>
      <div className="actions quiz-actions">
        <button className="btn secondary" disabled={index === 0} onClick={() => onIndexChange(Math.max(0, index - 1))}>← Back</button>
        <span className="muted small">Choose the option that feels more like you. There are no right or wrong answers.</span>
      </div>
    </section>
  );
}
