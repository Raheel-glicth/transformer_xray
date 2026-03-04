export default function Panel({ title, tooltip, children, className = "" }) {
  return (
    <section className={`panel ${className}`}>
      <div className="panel-head">
        <h3>{title}</h3>
        {tooltip && <span className="tooltip" title={tooltip}>?</span>}
      </div>
      {children}
    </section>
  );
}
