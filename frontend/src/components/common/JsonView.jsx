export function JsonView({ value }) {
  return <pre className="json-view">{JSON.stringify(value, null, 2)}</pre>;
}
