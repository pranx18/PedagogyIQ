import { useEffect, useMemo, useRef, useState } from "react";
import CodeEditor from "./CodeEditor.jsx";

function pythonString(value) {
  return `'${String(value).replaceAll("\\", "\\\\").replaceAll("'", "\\'").replaceAll("\n", "\\n")}'`;
}

function formatValue(value, nested = false) {
  if (value === null) return "None";
  if (value === true) return "True";
  if (value === false) return "False";
  if (typeof value === "string") return nested ? pythonString(value) : (value || "''");
  if (Array.isArray(value)) return `[${value.map(item => formatValue(item, true)).join(", ")}]`;
  if (typeof value === "object") {
    return `{${Object.entries(value).map(([key, item]) => `${pythonString(key)}: ${formatValue(item, true)}`).join(", ")}}`;
  }
  return String(value);
}

function parseSampleInput(question) {
  const sample = question.public_tests?.[0]?.input ?? question.sample_input;
  try {
    const parsed = typeof sample === "string" ? JSON.parse(sample) : sample;
    if (parsed && !Array.isArray(parsed) && typeof parsed === "object" && ("args" in parsed || "kwargs" in parsed)) {
      return { args: Array.isArray(parsed.args) ? parsed.args : parsed.args === undefined ? [] : [parsed.args], kwargs: parsed.kwargs && typeof parsed.kwargs === "object" ? parsed.kwargs : {} };
    }
    return { args: Array.isArray(parsed) ? parsed : [parsed], kwargs: {} };
  } catch {
    return { args: [sample ?? ""], kwargs: {} };
  }
}

function parseExpectedOutput(question) {
  const sample = question.public_tests?.[0]?.expected_output ?? question.expected_output;
  if (sample === undefined || sample === null) return "(no output)";
  try {
    const parsed = typeof sample === "string" ? JSON.parse(sample) : sample;
    return formatValue(parsed);
  } catch {
    return String(sample);
  }
}

function getParameterNames(question) {
  const signature = question.starter_code?.match(/^\s*def\s+[A-Za-z_]\w*\s*\(([^)]*)\)/m)?.[1] || "";
  return signature.split(",").map(part => part.trim().split(/[=:]/)[0].trim()).filter(Boolean);
}

function describeInput(value, name, index, count) {
  const shownValue = formatValue(value);
  if (name) return `The program receives ${shownValue} as ${name.replaceAll("_", " ")}.`;
  if (count === 1) return `The program receives ${shownValue} as its input.`;
  return `Input ${index + 1} is ${shownValue}; inputs are passed to the function in this order.`;
}

export default function ProjectWorkbench({ session, onSessionChange, onRetryGeneration, onGuide, onRun, onSubmit, onHint, onTutor, onNext, onFinish, onContinue }) {
  const questions = session.questions || [];
  const questionIndex = Math.min(session.progress?.current_index || 0, Math.max(questions.length - 1, 0));
  const question = questions[questionIndex];
  const sample = question ? parseSampleInput(question) : { args: [], kwargs: {} };
  const sampleInputs = sample.args;
  const sampleKeywordInputs = Object.entries(sample.kwargs);
  const sampleInputDisplay = [
    ...sampleInputs.map(formatValue),
    ...sampleKeywordInputs.map(([name, value]) => `${name}=${formatValue(value)}`),
  ].join("\n");
  const parameterNames = question ? getParameterNames(question) : [];
  const expectedOutput = question ? parseExpectedOutput(question) : "";
  const storageKey = `pedagogyiq.projectCode.${session.session_id}`;
  const [codeByQuestion, setCodeByQuestion] = useState(() => {
    try { return JSON.parse(localStorage.getItem(storageKey) || "{}"); } catch { return {}; }
  });
  const [runResult, setRunResult] = useState(null);
  const [submitResult, setSubmitResult] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [hint, setHint] = useState(null);
  const [guide, setGuide] = useState(session.progress?.concept_guides?.[String(questionIndex)] || null);
  const [guideLoading, setGuideLoading] = useState(!session.progress?.concept_guides?.[String(questionIndex)]);
  const [guideError, setGuideError] = useState("");
  const [chat, setChat] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const startedAt = useRef(Date.now());

  const code = codeByQuestion[question?.id] ?? question?.starter_code ?? "";
  const completed = new Set(session.progress?.completed_question_indices || []);
  const isAccepted = submitResult?.status === "Accepted" || completed.has(questionIndex);
  const attempt = session.progress?.attempts?.[questionIndex];
  const ratio = useMemo(() => questions.length ? completed.size / questions.length : 0, [questions.length, session.progress?.completed_question_indices]);

  useEffect(() => {
    localStorage.setItem(storageKey, JSON.stringify(codeByQuestion));
  }, [storageKey, codeByQuestion]);

  useEffect(() => {
    setRunResult(null);
    setSubmitResult(null);
    setHint(null);
    setChat([]);
    setError("");
    startedAt.current = Date.now();
  }, [question?.id]);

  useEffect(() => {
    if (!question) {
      setGuide(null);
      setGuideLoading(false);
      return;
    }
    const savedGuide = session.progress?.concept_guides?.[String(questionIndex)];
    let active = true;
    setGuide(savedGuide || null);
    setGuideLoading(!savedGuide);
    setGuideError("");
    if (savedGuide) return () => { active = false; };
    onGuide(questionIndex).then(result => {
      if (active) setGuide(result.guide);
    }).catch(cause => {
      if (active) setGuideError(cause.message || "The worked example could not be loaded.");
    }).finally(() => {
      if (active) setGuideLoading(false);
    });
    return () => { active = false; };
  }, [question?.id]);

  const updateCode = (value) => setCodeByQuestion(previous => ({ ...previous, [question.id]: value }));
  const call = async (name, action) => {
    setBusy(name); setError("");
    try { return await action(); }
    catch (cause) { setError(cause.message || "The request failed."); return null; }
    finally { setBusy(""); }
  };

  const run = () => call("run", async () => {
    const result = await onRun(questionIndex, code);
    setRunResult(result);
    return result;
  });

  const submit = () => call("submit", async () => {
    const elapsedSeconds = Math.max(0, Math.round((Date.now() - startedAt.current) / 1000));
    const result = await onSubmit(questionIndex, code, elapsedSeconds);
    startedAt.current = Date.now();
    setSubmitResult(result);
    onSessionChange(previous => ({ ...previous, progress: result.progress }));
    return result;
  });

  const getHint = () => call("hint", async () => {
    const result = await onHint(questionIndex, code);
    setHint(result);
    onSessionChange(previous => ({ ...previous, progress: result.progress }));
    return result;
  });

  const sendTutor = (event) => {
    event.preventDefault();
    const message = chatInput.trim();
    if (!message || busy) return;
    const history = [...chat, { role: "user", content: message }];
    setChat(history); setChatInput("");
    return call("tutor", async () => {
      const result = await onTutor(questionIndex, message, code);
      setChat(result.messages || [...history, { role: "assistant", content: result.reply }]);
      onSessionChange(previous => ({ ...previous, progress: result.progress }));
      return result;
    });
  };

  const next = () => call("next", async () => {
    const result = await onNext();
    if (result?.finished) return finish();
    if (result?.progress) onSessionChange(previous => ({ ...previous, progress: result.progress }));
    return result;
  });

  const finish = () => call("finish", async () => {
    const result = await onFinish();
    onSessionChange(previous => ({ ...previous, status: result.status, report: result.report, progress: result.progress }));
    localStorage.removeItem(storageKey);
    return result;
  });

  if (session.report) return (
    <section className="card coding-report">
      <h2>Project practice complete</h2>
      <p className="muted">Your coding progress for {session.topic}.</p>
      <div className="coding-report-grid">
        <div><strong>{session.report.questions_attempted}</strong><span>Questions attempted</span></div>
        <div><strong>{session.report.questions_completed}</strong><span>Questions completed</span></div>
        <div><strong>{Math.round((session.report.test_case_success_rate || 0) * 100)}%</strong><span>Test-case success</span></div>
        <div><strong>{session.report.hints_requested}</strong><span>Hints used</span></div>
      </div>
      <div className="grid grid-2" style={{ marginTop: 20 }}>
        <div className="dim-card"><strong>Areas of strength</strong><ul>{(session.report.strengths || []).map(item => <li key={item}>{item}</li>)}</ul></div>
        <div className="dim-card"><strong>Practice next</strong><ul>{(session.report.concepts_requiring_improvement || session.report.recommended_next_exercises || []).map(item => <li key={item}>{item}</li>)}</ul></div>
      </div>
      <div className="actions"><button className="btn" onClick={onContinue}>Continue to next topic →</button></div>
      <p className="muted small">Time: {Math.round((session.report.time_seconds || 0) / 60)} min · Attempts: {session.report.attempts} · Difficulty: {(session.report.difficulty_levels_attempted || []).join(", ") || "not attempted"}</p>
    </section>
  );

  if (!question) return <section className="card">
    <h2>{session.generation_status === "failed" ? "Couldn't build exercises this time" : "Preparing your coding exercises..."}</h2>
    <p className="muted" role="status">{session.generation_error || `${session.generation_progress?.ready_count || 0} of ${session.generation_progress?.requested_count || 4} exercises ready.`}</p>
    {session.generation_status === "failed" && <button className="btn" onClick={onRetryGeneration}>Retry</button>}
  </section>;

  return (
    <section className="card project-workbench">
      <div style={{ display: "flex", justifyContent: "flex-end" }}><span className="pill">{question.difficulty}</span></div>
      <h2 style={{ marginTop: 8 }}>{session.topic}</h2>
      <div className="coding-progress"><span>{completed.size} of {questions.length} questions completed</span><div className="progress"><div style={{ width: `${Math.round(ratio * 100)}%` }} /></div></div>
      <div className="workbench-grid">
        <article className="coding-problem">
          <section className="concept-lesson">
            <div className="learning-section-label">LEARN BY EXAMPLE</div>
            <div className="concept-topic-line"><span>{session.subject}</span><span aria-hidden="true">/</span><strong>{session.topic}</strong></div>
            {guideLoading && <p className="muted">Preparing a worked example for this question...</p>}
            {guideError && <p className="error-text" role="alert">{guideError}</p>}
            {guide && <>
              <h3 className="concept-intro-title">Concept introduction</h3>
              <p>{guide.concept_introduction}</p>
              <div className="concept-purpose"><strong>Why it is useful</strong><p>{guide.purpose}</p></div>
              <h4>Worked example</h4>
              <pre className="worked-example-code"><code>{guide.example_code}</code></pre>
              <div className="worked-example-output"><strong>Expected output</strong><pre>{guide.expected_output}</pre></div>
              <h4>Step-by-step explanation</h4>
              <ol className="worked-example-steps">{guide.explanation_steps?.map((step, index) => <li key={index}>{step}</li>)}</ol>
              <p className="why-output"><strong>Why this output?</strong> {guide.why_this_output}</p>
            </>}
          </section>
          <section className="challenge-section">
            <div className="coding-question-count">YOUR CHALLENGE · {questionIndex + 1} / {questions.length} <span>{question.difficulty}</span></div>
            <h3>{question.title}</h3>
            <p>{question.problem_statement}</p>
            {!!question.requirements?.length && <><h4>Requirements</h4><ul>{question.requirements.map((item, index) => <li key={index}>{item}</li>)}</ul></>}
            <h4>Sample input</h4>
            <pre className="coding-readable-value">{sampleInputs.length || sampleKeywordInputs.length ? sampleInputDisplay : "No input values"}</pre>
            <p className="coding-value-explanation">
              {sampleInputs.length || sampleKeywordInputs.length ? [
                ...sampleInputs.map((value, index) => describeInput(value, parameterNames[index], index, sampleInputs.length)),
                ...sampleKeywordInputs.map(([name, value]) => `The program receives ${formatValue(value)} for ${name.replaceAll("_", " ")}.`),
              ].join(" ") : "The function is called without input values."}
            </p>
            <h4>Expected output</h4>
            <pre className="coding-readable-value expected-value">{expectedOutput || "(no output)"}</pre>
            <p className="coding-value-explanation">Your function should return the expected value for these inputs. The workspace displays the returned value as output.</p>
            {!!question.constraints?.length && <><h4>Constraints</h4><ul>{question.constraints.map((item, index) => <li key={index}>{item}</li>)}</ul></>}
            {attempt?.attempt_count > 0 && <p className="muted small">Attempts: {attempt.attempt_count} · Latest: {attempt.latest_status}{attempt.attempt_count >= 2 && !isAccepted ? " · Try a hint or revisit this concept" : ""}</p>}
            <button className="btn secondary" onClick={getHint} disabled={Boolean(busy)}>Get progressive hint{hint ? ` ${Math.min(hint.hint_level + 1, 3)}` : " 1"}</button>
            {hint && <div className="coding-hint"><strong>Hint {hint.hint_level}</strong><p>{hint.reply}</p></div>}
          </section>
        </article>

        <div className="coding-editor-panel">
          <div className="coding-editor-heading"><strong>Python 3</strong><span>Ctrl + Enter to run</span></div>
          <CodeEditor value={code} onChange={updateCode} onRun={run} />
          <div className="coding-actions">
            <button className="btn secondary" onClick={run} disabled={Boolean(busy)}>{busy === "run" ? "Running…" : "Run Code"}</button>
            <button className="btn" onClick={submit} disabled={Boolean(busy)}>{busy === "submit" ? "Checking…" : "Submit Solution"}</button>
            <button className="btn secondary" onClick={() => { updateCode(question.starter_code || ""); setRunResult(null); setSubmitResult(null); }} disabled={Boolean(busy)}>Reset Code</button>
          </div>
          {runResult && <div className={`coding-output ${runResult.status === "Executed" ? "output-good" : "output-error"}`}><strong>Run result · {runResult.status}</strong><pre>{runResult.stdout || runResult.stderr || "No output"}</pre></div>}
          {submitResult && <div className={`coding-output ${submitResult.status === "Accepted" ? "output-good" : "output-error"}`}>
            <strong>Test Results: {submitResult.passed}/{submitResult.total} Passed</strong><div>Status: {submitResult.status}</div>
            <div className="coding-case-list">{submitResult.public_results?.map(item => <span key={item.case} className={item.passed ? "case-pass" : "case-fail"}>Sample {item.case}: {item.passed ? "Passed" : "Failed"}</span>)}<span>Hidden tests: {submitResult.hidden_results?.passed}/{submitResult.hidden_results?.total} passed</span></div>
            {submitResult.status !== "Accepted" && <p className="submission-feedback">{submitResult.status === "Wrong Answer" || submitResult.status === "Partially Accepted" ? "Compare the failed sample output with the expected value, then adjust your logic and try again." : "Check the error details below, fix the issue, and run your code again before submitting."}</p>}
            {submitResult.public_results?.filter(item => !item.passed).map(item => <div className="failed-case-detail" key={`detail-${item.case}`}><strong>Sample {item.case} · expected</strong><pre>{item.expected_output || "(no output)"}</pre><strong>Your output</strong><pre>{item.actual_output || "(no output)"}</pre></div>)}
            {submitResult.stderr && <pre>{submitResult.stderr}</pre>}
          </div>}
          {error && <p className="error-text" role="alert">{error}</p>}

          <div className="coding-tutor">
            <div className="coding-tutor-head"><strong>AI coding tutor</strong><span>Ask about the task or your code. It gives hints before solutions.</span></div>
            <div className="coding-tutor-messages">{chat.map((item, index) => <div key={index} className={`coding-tutor-message ${item.role}`}><strong>{item.role === "assistant" ? "Tutor" : "You"}</strong><p>{item.content}</p></div>)}{busy === "tutor" && <div className="muted small">Tutor is thinking…</div>}</div>
            <form className="coding-tutor-form" onSubmit={sendTutor}><textarea aria-label="Ask the coding tutor" rows={2} value={chatInput} onChange={event => setChatInput(event.target.value)} placeholder="Ask for an explanation or debugging help…" /><button className="btn" disabled={Boolean(busy) || !chatInput.trim()}>Ask</button></form>
          </div>
        </div>
      </div>
      <div className="actions coding-footer-actions">
        {isAccepted && questionIndex < questions.length - 1 && <button className="btn" onClick={next} disabled={Boolean(busy)}>{busy === "next" ? "Loading…" : "Continue to next question →"}</button>}
        {isAccepted && questionIndex === questions.length - 1 && <button className="btn" onClick={finish} disabled={Boolean(busy)}>{busy === "finish" ? "Preparing report…" : "Complete session & view report"}</button>}
        <button className="btn secondary" onClick={finish} disabled={Boolean(busy)}>End session</button>
      </div>
    </section>
  );
}
