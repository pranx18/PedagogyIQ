export default function KnowledgeGraph({ data, topic, onContinue }) {
  const nodes = data?.nodes || [];
  const edges = data?.edges || [];
  const path = data?.learning_path || [];
  return (
    <section className="card">
      <h2>Your next concept: <span className="accent">{topic}</span></h2>
      <div className="path-banner">
        <span className="muted small">Learning path</span>
        <strong>{path.length ? path.join("  →  ") : topic}</strong>
      </div>
      <div className="graph-grid" style={{ marginTop: 20 }}>
        {nodes.map(n => {
          const mastery = Number(n.mastery || 0);
          return <div className={`node ${n.label === topic ? "node-current" : ""}`} key={n.id}>
            <div className="node-top"><strong>{n.label}</strong><span className="node-status">{Math.round(mastery * 100)}%</span></div>
            <div className="mini-bar"><div style={{ width: `${mastery * 100}%` }} /></div>
            <div className="muted small">{mastery >= .7 ? "Mastered" : n.label === topic ? "Ready to learn" : "Prerequisite / upcoming"}</div>
          </div>
        })}
      </div>
      <div className="edge-box" style={{ marginTop: 22 }}>
        <strong>Dependencies</strong>
        <p className="muted small">{edges.length ? edges.map(e => `${e.source} → ${e.target}`).join(" • ") : "No prerequisite edges"}</p>
      </div>
      <div className="actions"><button className="btn" onClick={onContinue}>Use My Adaptive Teaching Style →</button></div>
    </section>
  );
}
