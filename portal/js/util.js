// Small helpers shared by the page's modules.

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "2018_04" -> "Apr 2018" */
export function monthShort(month) {
  const [year, number] = month.split("_").map(Number);
  return `${MONTHS[number - 1]} ${year}`;
}

export const group = (n) => Math.round(n).toLocaleString("en-US");
export const pct = (x, digits = 0) => `${(100 * x).toFixed(digits)}%`;

/** Compact area for the chart: 349000 -> "349k". */
export function compact(n) {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${Math.round(n / 1e3)}k`;
  return String(Math.round(n));
}

export function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (value === false || value == null) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) node.append(child);
  return node;
}

/** Read a colour token of the stylesheet as [r, g, b, alpha 0-255] by letting a canvas parse it. */
export function tokenColour(name, alpha = 217) {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const probe = document.createElement("canvas");
  probe.width = probe.height = 1;
  const ctx = probe.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = value;
  ctx.fillRect(0, 0, 1, 1);
  const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data;
  return [r, g, b, alpha];
}

export const prefersReducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
