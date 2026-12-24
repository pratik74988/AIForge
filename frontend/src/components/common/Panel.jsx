export function Panel({ title, icon: Icon, children, right }) {
  return (
    <section className="panel">
      <div className="panel-heading">
        <div className="panel-title">
          {Icon && <Icon size={17} />}
          <span>{title}</span>
        </div>
        {right}
      </div>
      {children}
    </section>
  );
}
