const colors = { AR: "#818cf8", SI: "#a78bfa", VV: "#22d3ee", SG: "#34d399" };

export default function Profile({ profile, onContinue }) {
  const entries = Object.entries(profile || {});
  return (
    <section className="card">
      <h2>Here’s how you learn best</h2>
      <p className="muted">PedagogyIQ uses these four dimensions to personalize the teaching approach. They describe preferences, not ability.</p>
      <div className="profile-summary">
        <div><span className="muted small">Profile</span><strong>{entries.map(([,d]) => d?.dominant).filter(Boolean).join(" • ")}</strong></div>
        <div><span className="muted small">Personalization</span><strong>Enabled</strong></div>
      </div>
      <div className="grid grid-2" style={{ marginTop: 22 }}>
        {entries.map(([key, d]) => (
          <div className="dim-card" key={key}>
            <div className="dim-title">{d.label}</div>
            <div className="dimension-line"><div className="stat">{d.normalized > 0 ? "+" : ""}{Number(d.normalized || 0).toFixed(2)}</div><span className="pill">{d.dominant}</span></div>
            <div className="bar"><div style={{ width: `${Math.abs(Number(d.normalized || 0)) * 100}%`, background: colors[key] || "#8b5cf6" }} /></div>
            <div className="muted small" style={{ marginTop: 10 }}>{d.strengthLabel || "Balanced preference"}</div>
            <p className="muted small">{d.interpretation}</p>
          </div>
        ))}
      </div>
      <div className="actions"><button className="btn" onClick={onContinue}>Continue to Adaptive Learning →</button></div>
    </section>
  );
}
