const teachingStyles = ["Lecture", "Project Method"];

export default function RLAgent({ data, onContinue, onStyleChange }) {
  return (
    <section className="card">
      <h2>Choose your teaching style</h2>
      <p className="muted">Choose Lecture for a guided conversation or Project Method for hands-on coding practice.</p>
      <div className="grid grid-2" style={{marginTop:22}}>
        <div className="dim-card">
          <label className="input-label" htmlFor="teaching-style">Recommended method (change if you prefer)</label>
          <select id="teaching-style" className="style-select" value={data.style} onChange={event => onStyleChange(event.target.value)}>
            {teachingStyles.map(style => <option key={style} value={style}>{style}</option>)}
          </select>
          <p>{data.reason}</p>
        </div>
      </div>
      <div style={{marginTop:22}}>
        <strong>Why this style?</strong>
        <p className="muted">{data.explanation}</p>
      </div>
      <div className="actions"><button className="btn" onClick={onContinue}>Generate Personalized Lesson →</button></div>
    </section>
  );
}
