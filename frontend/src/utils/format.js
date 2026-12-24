export function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString();
}

export function formatMetricValue(value) {
  return typeof value === "number" ? value.toFixed(4) : String(value);
}
