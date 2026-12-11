export default function Welcome({ onStart, name, onNameChange }) {
  return (
    <section className="card hero">
      <h1>Learn in the way that fits <span style={{color:"#a78bfa"}}>you.</span></h1>
      <p>
        New learners complete a 44-item Felder-Silverman profile. Returning learners
        can continue with their saved profile and learning progress.
      </p>
      <div className="grid grid-4" style={{marginTop:28}}>
        {[
          ["Active / Reflective","How you process information"],
          ["Sensing / Intuitive","Facts versus patterns"],
          ["Visual / Verbal","Diagrams versus words"],
          ["Sequential / Global","Steps versus big picture"]
        ].map(([a,b]) => <div className="dim-card" key={a}><div className="dim-title">{a}</div><div className="muted small">{b}</div></div>)}
      </div>
      <div style={{maxWidth:520, marginTop:28}}>
        <label className="muted small">Your name (optional)</label>
        <input id="studentName" value={name} onChange={event => onNameChange(event.target.value)} placeholder="e.g. Ananya" style={{marginTop:7}} />
      </div>
      <div className="actions">
        <button className="btn" onClick={() => onStart(name)}>Continue →</button>
      </div>
      <p className="muted small">New learners: ~5 minutes • no right or wrong answers</p>
    </section>
  );
}
