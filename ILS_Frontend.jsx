import { useState } from "react";

// ─── Full 44-item ILS Questionnaire ───────────────────────────────────────────
const ILS_QUESTIONS = [
  // Format: { id, text, a, b, dimension }
  // Dimension: AR=Active/Reflective, SI=Sensing/Intuitive, VV=Visual/Verbal, SG=Sequential/Global
  { id: 1,  text: "I understand something better after I", a: "try it out", b: "think it through", dimension: "AR" },
  { id: 2,  text: "I would rather be considered", a: "realistic", b: "innovative", dimension: "SI" },
  { id: 3,  text: "When I think about what I did yesterday, I am most likely to get", a: "a picture", b: "words", dimension: "VV" },
  { id: 4,  text: "I tend to", a: "understand details of a subject but may be fuzzy on its overall structure", b: "understand the overall structure but may be fuzzy on details", dimension: "SG" },
  { id: 5,  text: "When learning new material, I prefer to first", a: "try things out", b: "think about how it's going to work", dimension: "AR" },
  { id: 6,  text: "If I were a teacher, I would rather teach a course", a: "that deals with facts and real situations", b: "that deals with ideas and theories", dimension: "SI" },
  { id: 7,  text: "I prefer to get new information in", a: "pictures, diagrams, graphs, or maps", b: "written directions or verbal information", dimension: "VV" },
  { id: 8,  text: "Once I understand", a: "all the parts, I understand the whole thing", b: "the whole thing, I see how the parts fit", dimension: "SG" },
  { id: 9,  text: "In a study group working on difficult material, I am more likely to", a: "jump in and contribute ideas", b: "sit back and listen", dimension: "AR" },
  { id: 10, text: "I find it easier", a: "to learn facts", b: "to learn concepts", dimension: "SI" },
  { id: 11, text: "In a book with lots of pictures and charts, I am likely to", a: "look over the pictures and charts carefully", b: "focus on the written text", dimension: "VV" },
  { id: 12, text: "When I solve math problems", a: "I usually work my way to the solutions one step at a time", b: "I often just see the solutions but then have to struggle to figure out the steps", dimension: "SG" },
  { id: 13, text: "In classes I have taken", a: "I have usually gotten to know many of the students", b: "I have rarely gotten to know many of the students", dimension: "AR" },
  { id: 14, text: "In reading nonfiction, I prefer", a: "something that teaches me new facts or tells me how to do something", b: "something that gives me new ideas to think about", dimension: "SI" },
  { id: 15, text: "I like teachers who", a: "put a lot of diagrams on the board", b: "spend a lot of time explaining", dimension: "VV" },
  { id: 16, text: "When I'm analyzing a story or a novel", a: "I think of the incidents and try to put them together to figure out the themes", b: "I just know what the themes are when I finish reading and then I have to go back and find the incidents that demonstrate them", dimension: "SG" },
  { id: 17, text: "When I start a homework problem, I am more likely to", a: "start working on the solution immediately", b: "try to fully understand the problem first", dimension: "AR" },
  { id: 18, text: "I prefer the idea of", a: "certainty", b: "theory", dimension: "SI" },
  { id: 19, text: "I remember best", a: "what I see", b: "what I hear", dimension: "VV" },
  { id: 20, text: "It is more important to me that an instructor", a: "lay out the material in clear sequential steps", b: "give me an overall picture and relate the material to other subjects", dimension: "SG" },
  { id: 21, text: "I prefer to study", a: "in a group", b: "alone", dimension: "AR" },
  { id: 22, text: "I am more likely to be considered", a: "careful about the details of my work", b: "creative about how to do my work", dimension: "SI" },
  { id: 23, text: "When I get directions to a new place, I prefer", a: "a map", b: "written instructions", dimension: "VV" },
  { id: 24, text: "I learn", a: "at a fairly regular pace. If I study hard, I'll get it", b: "in fits and starts. I'll be confused and then suddenly it all clicks", dimension: "SG" },
  { id: 25, text: "I would rather first", a: "try things out", b: "think about how I'm going to do it", dimension: "AR" },
  { id: 26, text: "When I am reading for enjoyment, I like writers who", a: "clearly say what they mean", b: "say things in creative, interesting ways", dimension: "SI" },
  { id: 27, text: "When I see a diagram or sketch in class, I am most likely to remember", a: "the picture", b: "what the instructor said about it", dimension: "VV" },
  { id: 28, text: "When considering a body of information, I am more likely to", a: "focus on details and miss the big picture", b: "try to understand the big picture before getting into the details", dimension: "SG" },
  { id: 29, text: "I more easily remember", a: "something I have done", b: "something I have thought a lot about", dimension: "AR" },
  { id: 30, text: "When I have to perform a task, I prefer to", a: "master one way of doing it", b: "come up with new ways of doing it", dimension: "SI" },
  { id: 31, text: "When someone is showing me data, I prefer", a: "charts or graphs", b: "text summarizing the results", dimension: "VV" },
  { id: 32, text: "When writing a paper, I am more likely to", a: "work on the beginning of the paper and progress forward", b: "work on different parts of the paper and then order them", dimension: "SG" },
  { id: 33, text: "When I have to work on a group project, I first want to", a: "have group brainstorming where everyone contributes ideas", b: "brainstorm individually and then come to the group with my ideas", dimension: "AR" },
  { id: 34, text: "I consider it higher praise to call someone", a: "sensible", b: "imaginative", dimension: "SI" },
  { id: 35, text: "When I meet people at a party, I am more likely to remember", a: "what they looked like", b: "what they said about themselves", dimension: "VV" },
  { id: 36, text: "When I am learning a new subject, I prefer to", a: "stay focused on that subject, learning as much about it as I can", b: "try to make connections between that subject and related subjects", dimension: "SG" },
  { id: 37, text: "I am more likely to be seen as", a: "outgoing", b: "reserved", dimension: "AR" },
  { id: 38, text: "I prefer courses that emphasize", a: "concrete material (facts, data)", b: "abstract material (concepts, theories)", dimension: "SI" },
  { id: 39, text: "For entertainment, I would rather", a: "watch television", b: "read a book", dimension: "VV" },
  { id: 40, text: "Some teachers start their lectures with an outline of what they will cover. Such outlines are", a: "somewhat helpful to me", b: "very helpful to me", dimension: "SG" },
  { id: 41, text: "The idea of doing homework in groups, with one grade for the entire group,", a: "appeals to me", b: "does not appeal to me", dimension: "AR" },
  { id: 42, text: "When I am doing long calculations,", a: "I tend to repeat all my steps and check my work carefully", b: "I find checking my work tiresome and have to force myself to do it", dimension: "SI" },
  { id: 43, text: "I tend to picture places I have been", a: "easily and fairly accurately", b: "with difficulty and without much detail", dimension: "VV" },
  { id: 44, text: "When solving problems in a group, I would rather", a: "think of the steps in the solution process", b: "think of the possible consequences or applications of the solution in a wide range of areas", dimension: "SG" },
];

const DIMENSION_MAP = {
  AR: { label: "Active / Reflective", a: "Active", b: "Reflective", color: "#6366f1" },
  SI: { label: "Sensing / Intuitive", a: "Sensing", b: "Intuitive", color: "#8b5cf6" },
  VV: { label: "Visual / Verbal",     a: "Visual",  b: "Verbal",    color: "#06b6d4" },
  SG: { label: "Sequential / Global", a: "Sequential", b: "Global", color: "#10b981" },
};

// ─── Score Calculation ────────────────────────────────────────────────────────
function calculateProfile(answers) {
  const scores = { AR: 0, SI: 0, VV: 0, SG: 0 };
  const counts = { AR: 0, SI: 0, VV: 0, SG: 0 };

  ILS_QUESTIONS.forEach((q) => {
    const ans = answers[q.id];
    if (ans !== undefined) {
      counts[q.dimension]++;
      scores[q.dimension] += ans === "a" ? 1 : -1; // a=positive pole, b=negative
    }
  });

  const profile = {};
  Object.keys(scores).forEach((dim) => {
    const raw = scores[dim]; // range roughly -11 to +11
    const normalized = counts[dim] > 0 ? raw / counts[dim] : 0; // -1 to +1
    const { a, b } = DIMENSION_MAP[dim];
    const dominant = normalized >= 0 ? a : b;
    const strength = Math.abs(normalized);
    const strengthLabel =
      strength < 0.33 ? "Balanced" : strength < 0.66 ? "Moderate" : "Strong";
    profile[dim] = { raw, normalized, dominant, strength, strengthLabel };
  });

  return profile;
}

// ─── Teaching Style Recommendation ───────────────────────────────────────────
function recommendStyles(profile) {
  const recommendations = [];

  const ar = profile.AR.dominant;
  const si = profile.SI.dominant;
  const vv = profile.VV.dominant;
  const sg = profile.SG.dominant;

  if (ar === "Active" && vv === "Visual") recommendations.push({ style: "Demonstration", reason: "You learn best by seeing and doing" });
  if (ar === "Active" && si === "Sensing") recommendations.push({ style: "Problem-Solving", reason: "You prefer hands-on, concrete challenges" });
  if (ar === "Reflective" && vv === "Verbal") recommendations.push({ style: "Lecture / Reading", reason: "You absorb well through text and explanation" });
  if (ar === "Active") recommendations.push({ style: "Collaborative Learning", reason: "You thrive in group environments" });
  if (si === "Intuitive" && sg === "Global") recommendations.push({ style: "Inquiry-Based Learning", reason: "You prefer exploring big ideas before details" });
  if (sg === "Global") recommendations.push({ style: "Flipped Classroom", reason: "You benefit from overview before deep dive" });
  if (sg === "Sequential") recommendations.push({ style: "Project Method", reason: "Step-by-step structured projects suit you" });
  if (vv === "Visual") recommendations.push({ style: "Blended Learning", reason: "Mixed media with diagrams works well for you" });

  return recommendations.slice(0, 3);
}

// ─── Progress Bar Component ───────────────────────────────────────────────────
function ProgressBar({ current, total }) {
  const pct = Math.round((current / total) * 100);
  return (
    <div style={{ marginBottom: 24 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
        <span style={{ fontSize: 13, color: "#94a3b8" }}>Question {current} of {total}</span>
        <span style={{ fontSize: 13, color: "#6366f1", fontWeight: 600 }}>{pct}% complete</span>
      </div>
      <div style={{ background: "#1e293b", borderRadius: 8, height: 8 }}>
        <div style={{ background: "linear-gradient(90deg,#6366f1,#8b5cf6)", width: `${pct}%`, height: "100%", borderRadius: 8, transition: "width 0.4s ease" }} />
      </div>
    </div>
  );
}

// ─── Score Gauge Component ────────────────────────────────────────────────────
function DimensionGauge({ dimKey, data }) {
  const dim = DIMENSION_MAP[dimKey];
  const pct = ((data.normalized + 1) / 2) * 100; // map -1..1 → 0..100
  return (
    <div style={{ background: "#1e293b", borderRadius: 12, padding: "16px 20px", marginBottom: 12 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
        <span style={{ color: "#e2e8f0", fontWeight: 600, fontSize: 14 }}>{dim.label}</span>
        <span style={{ color: dim.color, fontWeight: 700, fontSize: 14 }}>
          {data.strengthLabel} {data.dominant}
        </span>
      </div>
      <div style={{ position: "relative", height: 10, background: "#0f172a", borderRadius: 8 }}>
        {/* Center line */}
        <div style={{ position: "absolute", left: "50%", top: 0, width: 2, height: "100%", background: "#334155" }} />
        {/* Indicator */}
        <div style={{
          position: "absolute", top: 0, height: "100%", borderRadius: 8,
          background: dim.color,
          left: pct >= 50 ? "50%" : `${pct}%`,
          width: `${Math.abs(pct - 50)}%`,
          transition: "all 0.6s ease"
        }} />
      </div>
      <div style={{ display: "flex", justifyContent: "space-between", marginTop: 6 }}>
        <span style={{ fontSize: 11, color: "#64748b" }}>{dim.a}</span>
        <span style={{ fontSize: 11, color: "#64748b" }}>{dim.b}</span>
      </div>
    </div>
  );
}

// ─── Main App ─────────────────────────────────────────────────────────────────
export default function App() {
  const [screen, setScreen] = useState("welcome"); // welcome | quiz | results
  const [currentQ, setCurrentQ] = useState(0);
  const [answers, setAnswers] = useState({});
  const [profile, setProfile] = useState(null);
  const [userName, setUserName] = useState("");

  const handleAnswer = (choice) => {
    const q = ILS_QUESTIONS[currentQ];
    const newAnswers = { ...answers, [q.id]: choice };
    setAnswers(newAnswers);

    if (currentQ < ILS_QUESTIONS.length - 1) {
      setCurrentQ(currentQ + 1);
    } else {
      const result = calculateProfile(newAnswers);
      setProfile(result);
      setScreen("results");
    }
  };

  const handleBack = () => {
    if (currentQ > 0) setCurrentQ(currentQ - 1);
  };

  const restart = () => {
    setScreen("welcome");
    setCurrentQ(0);
    setAnswers({});
    setProfile(null);
    setUserName("");
  };

  // ── Welcome Screen ──────────────────────────────────────────────────────────
  if (screen === "welcome") return (
    <div style={styles.page}>
      <div style={styles.card}>
        <div style={styles.badge}>PedagogyIQ</div>
        <h1 style={styles.title}>Discover Your Learning Style</h1>
        <p style={styles.subtitle}>
          Take the validated <strong style={{ color: "#6366f1" }}>Felder-Silverman ILS</strong> questionnaire
          (44 questions) to generate your personalized cognitive learning profile.
        </p>

        <div style={styles.dimGrid}>
          {Object.entries(DIMENSION_MAP).map(([key, d]) => (
            <div key={key} style={{ ...styles.dimChip, borderColor: d.color }}>
              <span style={{ color: d.color, fontSize: 11, fontWeight: 700 }}>{d.label}</span>
            </div>
          ))}
        </div>

        <input
          placeholder="Enter your name (optional)"
          value={userName}
          onChange={e => setUserName(e.target.value)}
          style={styles.input}
        />

        <button style={styles.primaryBtn} onClick={() => setScreen("quiz")}>
          Start Assessment →
        </button>

        <p style={styles.hint}>~5 minutes · 44 questions · No right or wrong answers</p>
      </div>
    </div>
  );

  // ── Quiz Screen ─────────────────────────────────────────────────────────────
  if (screen === "quiz") {
    const q = ILS_QUESTIONS[currentQ];
    const dim = DIMENSION_MAP[q.dimension];
    const answered = answers[q.id];

    return (
      <div style={styles.page}>
        <div style={styles.card}>
          <ProgressBar current={currentQ + 1} total={ILS_QUESTIONS.length} />

          <div style={{ ...styles.dimTag, background: dim.color + "22", color: dim.color }}>
            {dim.label}
          </div>

          <h2 style={styles.question}>
            {q.id}. {q.text}
          </h2>

          <div style={{ display: "flex", flexDirection: "column", gap: 12, marginTop: 28 }}>
            {["a", "b"].map((choice) => (
              <button
                key={choice}
                onClick={() => handleAnswer(choice)}
                style={{
                  ...styles.choiceBtn,
                  borderColor: answered === choice ? dim.color : "#1e293b",
                  background: answered === choice ? dim.color + "18" : "#0f172a",
                  color: answered === choice ? dim.color : "#e2e8f0",
                }}
              >
                <span style={styles.choiceLabel}>{choice.toUpperCase()}</span>
                {q[choice]}
              </button>
            ))}
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", marginTop: 24 }}>
            <button
              onClick={handleBack}
              disabled={currentQ === 0}
              style={{ ...styles.ghostBtn, opacity: currentQ === 0 ? 0.3 : 1 }}
            >
              ← Back
            </button>
            <button onClick={restart} style={{ ...styles.ghostBtn, color: "#ef4444" }}>
              Restart
            </button>
          </div>
        </div>
      </div>
    );
  }

  // ── Results Screen ──────────────────────────────────────────────────────────
  if (screen === "results" && profile) {
    const styles_recs = recommendStyles(profile);

    // Build JSON output for backend
    const profileJSON = {
      name: userName || "Learner",
      timestamp: new Date().toISOString(),
      dimensions: Object.fromEntries(
        Object.entries(profile).map(([k, v]) => [k, {
          dominant: v.dominant,
          strength: v.strengthLabel,
          normalized_score: parseFloat(v.normalized.toFixed(3)),
          raw_score: v.raw
        }])
      ),
      recommended_styles: styles_recs.map(r => r.style)
    };

    return (
      <div style={styles.page}>
        <div style={styles.card}>
          <div style={styles.badge}>✓ Profile Complete</div>
          <h1 style={styles.title}>
            {userName ? `${userName}'s` : "Your"} Learning Profile
          </h1>

          <div style={{ marginTop: 24, marginBottom: 28 }}>
            {Object.entries(profile).map(([key, data]) => (
              <DimensionGauge key={key} dimKey={key} data={data} />
            ))}
          </div>

          <h3 style={{ color: "#e2e8f0", marginBottom: 14, fontSize: 15 }}>
            🎯 Recommended Teaching Styles
          </h3>
          <div style={{ display: "flex", flexDirection: "column", gap: 10, marginBottom: 28 }}>
            {styles_recs.map((r, i) => (
              <div key={i} style={styles.recCard}>
                <span style={{ color: "#6366f1", fontWeight: 700 }}>{r.style}</span>
                <span style={{ color: "#94a3b8", fontSize: 13, marginTop: 2 }}>{r.reason}</span>
              </div>
            ))}
          </div>

          <h3 style={{ color: "#e2e8f0", marginBottom: 10, fontSize: 15 }}>
            📋 Profile JSON (send to backend)
          </h3>
          <pre style={styles.codeBlock}>
            {JSON.stringify(profileJSON, null, 2)}
          </pre>

          <button style={styles.primaryBtn} onClick={restart}>
            Retake Assessment
          </button>
        </div>
      </div>
    );
  }

  return null;
}

// ─── Styles ───────────────────────────────────────────────────────────────────
const styles = {
  page: {
    minHeight: "100vh",
    background: "#020817",
    display: "flex",
    alignItems: "flex-start",
    justifyContent: "center",
    padding: "40px 16px",
    fontFamily: "'Inter', 'Segoe UI', sans-serif",
  },
  card: {
    background: "#0f172a",
    borderRadius: 20,
    padding: "36px 32px",
    width: "100%",
    maxWidth: 580,
    border: "1px solid #1e293b",
    boxShadow: "0 25px 60px rgba(0,0,0,0.5)",
  },
  badge: {
    display: "inline-block",
    background: "linear-gradient(135deg,#6366f1,#8b5cf6)",
    color: "#fff",
    fontSize: 11,
    fontWeight: 700,
    letterSpacing: 1.5,
    padding: "4px 12px",
    borderRadius: 20,
    marginBottom: 16,
    textTransform: "uppercase",
  },
  title: {
    color: "#f1f5f9",
    fontSize: 26,
    fontWeight: 800,
    margin: "0 0 12px",
    lineHeight: 1.3,
  },
  subtitle: {
    color: "#94a3b8",
    fontSize: 15,
    lineHeight: 1.6,
    margin: "0 0 24px",
  },
  dimGrid: {
    display: "flex",
    flexWrap: "wrap",
    gap: 8,
    marginBottom: 24,
  },
  dimChip: {
    border: "1px solid",
    borderRadius: 20,
    padding: "4px 12px",
    background: "transparent",
  },
  input: {
    width: "100%",
    background: "#1e293b",
    border: "1px solid #334155",
    borderRadius: 10,
    padding: "12px 16px",
    color: "#e2e8f0",
    fontSize: 15,
    marginBottom: 16,
    outline: "none",
    boxSizing: "border-box",
  },
  primaryBtn: {
    width: "100%",
    background: "linear-gradient(135deg,#6366f1,#8b5cf6)",
    color: "#fff",
    border: "none",
    borderRadius: 12,
    padding: "14px",
    fontSize: 16,
    fontWeight: 700,
    cursor: "pointer",
    marginBottom: 12,
  },
  hint: {
    color: "#475569",
    fontSize: 13,
    textAlign: "center",
    margin: 0,
  },
  dimTag: {
    display: "inline-block",
    fontSize: 12,
    fontWeight: 600,
    padding: "3px 10px",
    borderRadius: 12,
    marginBottom: 16,
  },
  question: {
    color: "#f1f5f9",
    fontSize: 18,
    fontWeight: 600,
    lineHeight: 1.5,
    margin: 0,
  },
  choiceBtn: {
    background: "#0f172a",
    border: "2px solid #1e293b",
    borderRadius: 12,
    padding: "16px 20px",
    textAlign: "left",
    cursor: "pointer",
    fontSize: 15,
    lineHeight: 1.5,
    display: "flex",
    alignItems: "flex-start",
    gap: 12,
    transition: "all 0.2s ease",
  },
  choiceLabel: {
    background: "#1e293b",
    borderRadius: 6,
    padding: "2px 8px",
    fontSize: 12,
    fontWeight: 800,
    flexShrink: 0,
    marginTop: 2,
  },
  ghostBtn: {
    background: "transparent",
    border: "none",
    color: "#64748b",
    cursor: "pointer",
    fontSize: 14,
    padding: "8px 12px",
  },
  recCard: {
    background: "#1e293b",
    borderRadius: 10,
    padding: "12px 16px",
    display: "flex",
    flexDirection: "column",
    borderLeft: "3px solid #6366f1",
  },
  codeBlock: {
    background: "#020817",
    border: "1px solid #1e293b",
    borderRadius: 10,
    padding: 16,
    fontSize: 11,
    color: "#10b981",
    overflowX: "auto",
    marginBottom: 20,
    lineHeight: 1.6,
  },
};
