import React from "react";

const palette = {
  background: "#0f172a",
  surface: "#1e293b",
  accent: "#3b82f6",
  text: "#e2e8f0",
  muted: "#94a3b8",
  border: "#334155",
};

const dimensionInfo = {
  AR: { name: "Processing", left: "Active", right: "Reflective" },
  SI: { name: "Perception", left: "Sensing", right: "Intuitive" },
  VV: { name: "Input", left: "Visual", right: "Verbal" },
  SG: { name: "Understanding", left: "Sequential", right: "Global" },
};

const styles = {
  page: { color: palette.text, background: palette.background, padding: 28, borderRadius: 20, border: `1px solid ${palette.border}` },
  card: { background: palette.surface, border: `1px solid ${palette.border}`, borderRadius: 14, padding: 18 },
  sectionTitle: { margin: "28px 0 14px", fontSize: 21 },
  muted: { color: palette.muted },
  gauge: { height: 10, position: "relative", background: "linear-gradient(90deg, #2563eb, #475569 50%, #8b5cf6)", borderRadius: 99, margin: "14px 8px 8px" },
  marker: { position: "absolute", top: "50%", width: 18, height: 18, borderRadius: "50%", background: "#fff", border: `3px solid ${palette.accent}`, boxShadow: "0 0 0 3px #0f172a", transform: "translate(-50%, -50%)" },
  chip: { display: "inline-flex", padding: "9px 13px", margin: "5px 7px 5px 0", borderRadius: 999, border: `1px solid ${palette.border}`, color: palette.text, background: "#172033", fontSize: 14 },
  topChip: { background: palette.accent, borderColor: "#60a5fa", color: "white", fontWeight: 700 },
  button: { border: 0, borderRadius: 10, padding: "12px 18px", background: palette.accent, color: "white", fontWeight: 700, cursor: "pointer", marginTop: 24 },
};

export default function ProfilePage({ profile, onContinue }) {
  const dimensions = profile?.dimensions || {};
  const order = ["AR", "SI", "VV", "SG"];
  const recommendations = (profile?.recommended_styles || []).map((item) =>
    typeof item === "string" ? item : item?.name || item?.style || ""
  ).filter(Boolean);

  return (
    <section style={styles.page}>
      <h1 style={{ margin: "0 0 6px", fontSize: 32 }}>Your learning profile</h1>
      <p style={{ ...styles.muted, marginTop: 0 }}>These preferences help tailor teaching methods to you; they describe learning preferences, not ability.</p>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(235px, 1fr))", gap: 14, marginTop: 20 }}>
        {order.map((key) => {
          const info = dimensionInfo[key];
          const dimension = dimensions[key] || {};
          const score = Math.max(-1, Math.min(1, Number(dimension.normalized || 0)));
          // Positive values favor the left pole in the ILS profile returned by this app.
          const markerPosition = `${((1 - score) / 2) * 100}%`;
          return (
            <article key={key} style={styles.card}>
              <div style={{ fontSize: 12, ...styles.muted }}>{info.name} · {key}</div>
              <div style={{ display: "flex", justifyContent: "space-between", gap: 10, marginTop: 7 }}>
                <strong>{info.left}</strong><strong>{info.right}</strong>
              </div>
              <div style={styles.gauge} aria-label={`${info.left} to ${info.right} preference`}>
                <span style={{ ...styles.marker, left: markerPosition }} />
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13, ...styles.muted }}>
                <span>{dimension.dominant || info.left}</span>
                <span>{dimension.strength || dimension.strengthLabel || "Preference"} · {score.toFixed(2)}</span>
              </div>
            </article>
          );
        })}
      </div>

      <h2 style={styles.sectionTitle}>Your Recommended Teaching Styles</h2>
      <div style={styles.card}>
        {recommendations.length ? recommendations.map((style, index) => (
          <span key={`${style}-${index}`} style={{ ...styles.chip, ...(index === 0 ? styles.topChip : {}) }}>
            {index === 0 ? `★ ${style} · Top match` : style}
          </span>
        )) : <span style={styles.muted}>Recommendations will appear after the ILS assessment.</span>}
      </div>

      <button type="button" style={styles.button} onClick={() => onContinue?.()}>Start Learning</button>
    </section>
  );
}
