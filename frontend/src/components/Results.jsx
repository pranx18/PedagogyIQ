export default function Results({ profile, feedback, onContinue }) {
  if (!feedback) return null;
  const score = Math.round(Number(feedback.quiz_score || 0) * 100);
  return (
    <section className="card">
      <h2>Your next learning cycle is ready.</h2>
      <div className="result-hero"><div><span className="muted small">Quiz score</span><strong>{score}%</strong></div><div><span className="muted small">Mastery</span><strong>{Math.round(Number(feedback.mastery || 0) * 100)}%</strong></div></div>
      <div className="grid grid-2" style={{ marginTop: 18 }}>
        <div className="dim-card"><div className="muted small">Next concept</div><div className="stat compact accent">{feedback.next_topic}</div></div>
      </div>
      {feedback.evaluation?.feedback?.length > 0 && <section className="quiz-answer-review">
        <h3>Answer review</h3>
        <p className="muted">{feedback.evaluation.correct_count} of {feedback.evaluation.total_count} answers correct. Review each explanation below.</p>
        {feedback.evaluation.feedback.map((item, index) => <article className={`quiz-review-item ${item.is_correct ? "review-correct" : "review-incorrect"}`} key={item.question_id ?? index}>
          <div className="quiz-review-heading"><strong>Question {index + 1}</strong><span className={item.is_correct ? "case-pass" : "case-fail"}>{item.is_correct ? "Correct" : "Needs review"}</span></div>
          <div className="quiz-review-question">{item.question}</div>
          <p><strong>Your answer:</strong> {item.student_answer}</p>
          {!item.is_correct && <p><strong>Correct answer:</strong> {item.correct_answer}</p>}
          <p className="quiz-review-explanation"><strong>Explanation:</strong> {item.explanation}</p>
          {item.evidence && <p className="quiz-review-evidence"><strong>From your material:</strong> “{item.evidence}”</p>}
        </article>)}
      </section>}
      <h3 style={{ marginTop: 26 }}>Your learning preferences</h3>
      <div className="grid grid-2">{Object.entries(profile || {}).map(([k, d]) => <div className="dim-card" key={k}><strong>{d.label}</strong><div className="dimension-line"><div className="stat compact">{d.normalized > 0 ? "+" : ""}{Number(d.normalized || 0).toFixed(2)}</div><span className="pill">{d.dominant}</span></div></div>)}</div>
      <div className="actions"><button className="btn" onClick={onContinue}>Continue to next topic →</button></div>
    </section>
  );
}
