// Starts the page: loads the data once, then wires the pieces together.

import { initExplorer } from "./explorer.js";
import { initSwipe } from "./swipe.js";
import { initTask } from "./task.js";
import { group, monthShort } from "./util.js";

initSwipe();

// the bar slides away while reading down and comes back on the way up
function initBar() {
  const bar = document.getElementById("bar");
  if (!bar) return;
  let last = window.scrollY;
  let waiting = false;
  window.addEventListener("scroll", () => {
    if (waiting) return;
    waiting = true;
    requestAnimationFrame(() => {
      const now = window.scrollY;
      const down = now > last + 4;
      const up = now < last - 4;
      if (down && now > 240 && !bar.contains(document.activeElement)) bar.classList.add("is-hidden");
      else if (up || now < 240) bar.classList.remove("is-hidden");
      last = now;
      waiting = false;
    });
  }, { passive: true });
  bar.addEventListener("focusin", () => bar.classList.remove("is-hidden"));
}
initBar();

async function getJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`could not load ${path}`);
  return response.json();
}

function initMap({ areasDoc, places, explorer }) {
  const read = document.getElementById("map-read");
  const byShort = new Map(areasDoc.areas.map((a) => [a.short, a]));
  const describe = (short) => {
    const a = byShort.get(short);
    const months = `${monthShort(a.months[0])} to ${monthShort(a.months[a.months.length - 1])}`;
    return `${short}, ${places[short]}. ${a.split === "test" ? "Test area" : "Tuning area"}, ${months}, ${group(a.whole.counts.truth_m2)}\u00a0m² of new buildings in the labels.`;
  };
  for (const pin of document.querySelectorAll(".pin[data-area]")) {
    const short = pin.dataset.area;
    const show = () => { read.textContent = describe(short); };
    pin.addEventListener("pointerenter", show);
    pin.addEventListener("focus", show);
    pin.addEventListener("click", () => explorer.select(short));
  }
}

try {
  const [areasDoc, places] = await Promise.all([getJson("data/areas.json"), getJson("data/places.json")]);
  const firstArea = areasDoc.areas.reduce((best, a) => (a.whole.counts.truth_px > best.whole.counts.truth_px ? a : best)).short;
  const explorer = initExplorer({ areasDoc, places, firstArea });
  initMap({ areasDoc, places, explorer });
  initTask({ areasDoc });
} catch (error) {
  for (const id of ["explorer"]) {
    const box = document.getElementById(id);
    if (box) box.prepend(Object.assign(document.createElement("p"), { className: "lead", textContent: `The data could not be loaded. Serve this folder with a local web server, as the README describes. (${error.message})` }));
  }
}
