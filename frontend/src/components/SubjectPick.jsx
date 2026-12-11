export default function SubjectPick({ subject, onSubjectChange, onContinue }) {
  return (
    <section className="card">
      <h2>Choose a learning domain</h2>
      <div className="grid grid-2" style={{marginTop:20}}>
        {["Python Programming","Machine Learning","Data Structures"].map(x =>
          <button key={x} className={`choice ${subject===x?"selected":""}`} onClick={()=>onSubjectChange(x)}>{x}</button>
        )}
      </div>
      <div className="actions"><button className="btn" onClick={()=>onContinue(subject)}>Build Learning Path →</button></div>
    </section>
  );
}
