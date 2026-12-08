export default function PlaceholderBlock({ title, children }) {
  return (
    <section className="placeholder-block">
      <h2>{title}</h2>
      {children}
    </section>
  );
}

