// The explorer: pick an area, a network, a period and a photo; the canvas paints the layers.

import { loadFlags, loadImage, paintLayers } from "./flags.js";
import { compact, el, group, monthShort, pct } from "./util.js";

const SVG = "http://www.w3.org/2000/svg";

function svg(tag, attributes = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
  if (text != null) node.textContent = text;
  return node;
}

export function initExplorer({ areasDoc, places, firstArea }) {
  const root = document.getElementById("explorer");
  if (!root) return { select() {} };

  const { models, areas } = areasDoc;
  const bits = areasDoc.flag_bits;
  const byShort = new Map(areas.map((a) => [a.short, a]));
  const $ = (id) => document.getElementById(id);
  const ui = {
    area: $("ex-area"), model: $("ex-model"), step: $("ex-step"), stepText: $("ex-step-text"),
    canvas: $("ex-canvas"), frame: $("ex-frame"), nums: $("ex-nums"), note: root.querySelector(".view-foot .note"), chart: $("ex-chart"),
    truth: $("ly-truth"), flags: $("ly-flags"), ignored: $("ly-ignored"),
  };
  const radio = (name) => [...root.querySelectorAll(`input[name="${name}"]`)];
  const state = { short: firstArea, model: models[0].id, scope: "whole", step: 0, photo: "after" };
  const overlay = document.createElement("canvas");
  let token = 0;

  // controls ------------------------------------------------------------------------------
  for (const [label, split] of [["Test areas", "test"], ["Tuning areas", "val"]]) {
    const group_ = el("optgroup", { label });
    for (const a of areas.filter((x) => x.split === split)) {
      group_.append(el("option", { value: a.short, text: `${a.short}, ${places[a.short]}` }));
    }
    ui.area.append(group_);
  }
  for (const m of models) {
    ui.model.append(el("label", {}, el("input", { type: "radio", name: "ex-model", value: m.id }), el("span", { text: m.name })));
  }

  const area = () => byShort.get(state.short);
  const step = () => area().steps[state.step];

  function sync() {
    const a = area();
    ui.area.value = state.short;
    radio("ex-model").forEach((r) => { r.checked = r.value === state.model; });
    radio("ex-scope").forEach((r) => { r.checked = r.value === state.scope; });
    radio("ex-photo").forEach((r) => { r.checked = r.value === state.photo; });
    ui.step.max = String(a.steps.length - 1);
    ui.step.value = String(state.step);
    ui.step.disabled = state.scope === "whole";
    ui.stepText.textContent = state.scope === "step"
      ? `Step ${state.step + 1} of ${a.steps.length}: ${monthShort(step().earlier)} to ${monthShort(step().later)}`
      : `Whole period: ${monthShort(a.months[0])} to ${monthShort(a.months[a.months.length - 1])}`;
  }

  // numbers: four cards --------------------------------------------------------------------------
  function counts() {
    return state.scope === "step" ? step() : area().whole.counts;
  }
  const share = (a, b) => (b > 0 ? pct(a / b) : "None");
  const areaValue = (m2) => [`${group(m2)}`, el("span", { class: "unit", text: "\u00a0m²" })];

  function renderNumbers() {
    const c = counts();
    const m = c.models[state.model];
    const card = (label, ...value) => el("div", { class: "card stat" }, el("dt", { text: label }), el("dd", {}, ...value));
    ui.nums.replaceChildren(
      card("Real new buildings", ...areaValue(c.truth_m2)),
      card("Flagged by the network", ...areaValue(m.predicted_m2)),
      card("Real buildings found", share(m.tp, c.truth_px)),
      card("Flags that were right", share(m.tp, m.predicted_px)),
    );
  }

  // chart: cumulative real and flagged area ----------------------------------------------------
  function renderChart() {
    const a = area();
    const n = a.steps.length;
    const real = [0, ...a.steps.map((s) => s.cum.truth_m2)];
    const flagged = [0, ...a.steps.map((s) => s.cum.models[state.model].predicted_m2)];
    const W = 560, H = 240, left = 46, right = 88, top = 18, bottom = 34;
    const px = (i) => left + ((W - left - right) * i) / n;
    const top_ = Math.max(...real, ...flagged, 1);
    const py = (v) => top + (H - top - bottom) * (1 - v / top_);
    const line = (values) => values.map((v, i) => `${i ? "L" : "M"}${px(i).toFixed(1)} ${py(v).toFixed(1)}`).join(" ");
    const now = state.scope === "step" ? state.step + 1 : n;
    const nodes = [];
    for (const f of [0, 0.5, 1]) {
      nodes.push(svg("line", { class: "grid", x1: left, x2: W - right, y1: py(top_ * f), y2: py(top_ * f) }));
      nodes.push(svg("text", { x: left - 10, y: py(top_ * f) + 4, "text-anchor": "end" }, f === 0 ? "0" : compact(top_ * f)));
    }
    nodes.push(
      svg("line", { class: "ruler", x1: px(now), x2: px(now), y1: top, y2: H - bottom }),
      svg("path", { class: "line-truth", d: line(real) }),
      svg("path", { class: "line-model", d: line(flagged) }),
      svg("circle", { class: "dot-truth", cx: px(now), cy: py(real[now]), r: 6 }),
      svg("circle", { class: "dot-model", cx: px(now), cy: py(flagged[now]), r: 6 }),
      svg("text", { x: left, y: H - 8, "text-anchor": "start" }, monthShort(a.months[0])),
      svg("text", { x: W - right, y: H - 8, "text-anchor": "end" }, monthShort(a.months[n])),
    );
    let yReal = py(real[n]), yFlag = py(flagged[n]);
    if (Math.abs(yReal - yFlag) < 20) {
      const mid = (yReal + yFlag) / 2;
      [yReal, yFlag] = yReal <= yFlag ? [mid - 10, mid + 10] : [mid + 10, mid - 10];
    }
    for (const [kind, label, y] of [["truth", "Real", yReal], ["model", "Flagged", yFlag]]) {
      nodes.push(svg("circle", { class: `swatch-${kind}`, cx: W - right + 14, cy: y, r: 5 }));
      nodes.push(svg("text", { class: "tag-text", x: W - right + 26, y: y + 5 }, label));
    }
    ui.chart.replaceChildren(...nodes);
  }

  // canvas ----------------------------------------------------------------------------------
  async function renderCanvas() {
    const mine = ++token;
    const a = area();
    const s = step();
    const whole = state.scope === "whole";
    const photo = whole
      ? (state.photo === "before" ? a.steps[0].before : a.steps[a.steps.length - 1].after)
      : (state.photo === "before" ? s.before : s.after);
    const flagsFile = whole ? a.whole.flags : s.flags;
    const month = whole
      ? (state.photo === "before" ? a.months[0] : a.months[a.months.length - 1])
      : (state.photo === "before" ? s.earlier : s.later);
    try {
      const [image, flags] = await Promise.all([loadImage(`data/${photo}`), loadFlags(`data/${flagsFile}`)]);
      if (mine !== token) return;
      const canvas = ui.canvas;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      canvas.style.aspectRatio = `${canvas.width} / ${canvas.height}`;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(image, 0, 0);
      paintLayers(overlay, flags, bits[state.model], { truth: ui.truth.checked, flags: ui.flags.checked, ignored: ui.ignored.checked });
      ctx.drawImage(overlay, 0, 0);
      ui.frame.setAttribute("aria-label", `Satellite photo of area ${a.short}, ${places[a.short]}, taken in ${monthShort(month)}, with the chosen layers painted on top. Activate to zoom ${ui.frame.classList.contains("is-zoomed") ? "out" : "in"}.`);
    } catch (error) {
      ui.note.textContent = `The picture could not be loaded. ${error.message}`;
    }
  }

  function render() {
    sync();
    renderNumbers();
    renderChart();
    renderCanvas();
  }

  // events -------------------------------------------------------------------------------------
  ui.area.addEventListener("change", () => { state.short = ui.area.value; state.step = 0; render(); });
  root.addEventListener("change", (event) => {
    const t = event.target;
    if (!(t instanceof HTMLInputElement)) return;
    if (t.name === "ex-model") state.model = t.value;
    else if (t.name === "ex-scope") state.scope = t.value;
    else if (t.name === "ex-photo") state.photo = t.value;
    else if (t.type !== "checkbox") return;
    render();
  });
  const setZoomOrigin = (event) => {
    const box = ui.frame.getBoundingClientRect();
    if (!box.width || event.clientX === 0 && event.clientY === 0) return;
    ui.frame.style.setProperty("--zx", `${Math.min(100, Math.max(0, ((event.clientX - box.left) / box.width) * 100)).toFixed(1)}%`);
    ui.frame.style.setProperty("--zy", `${Math.min(100, Math.max(0, ((event.clientY - box.top) / box.height) * 100)).toFixed(1)}%`);
  };
  ui.frame.addEventListener("click", (event) => {
    const zoomed = ui.frame.classList.toggle("is-zoomed");
    ui.frame.setAttribute("aria-pressed", String(zoomed));
    if (zoomed) setZoomOrigin(event);
    renderCanvas();
  });
  ui.frame.addEventListener("pointermove", (event) => { if (ui.frame.classList.contains("is-zoomed") && event.pointerType === "mouse") setZoomOrigin(event); });
  ui.step.addEventListener("input", () => { state.step = Number(ui.step.value); render(); });

  render();
  return {
    select(short) {
      if (!byShort.has(short)) return;
      state.short = short;
      state.step = 0;
      render();
    },
  };
}
