// Builds index.html from tools/template.html and the files of data/.
// Everything the page prints that is a number comes from data/*.json: nothing is typed in twice.
//
//   cd portal/tools && npm install && node build.mjs
//
// It also writes data/places.json (the country of each area, found by point in polygon on the
// Natural Earth 110 m map) so that the page can name a place from its coordinates.

import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
import { geoContains, geoDistance, geoNaturalEarth1, geoPath } from "d3-geo";
import { feature } from "topojson-client";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..");
const require = createRequire(import.meta.url);
const read = (p) => JSON.parse(readFileSync(p, "utf8"));

const HERO_AREA = "1335E-1166N"; // the area with the most new building area in the whole set
const NUMBER_WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen", "Twenty"];
const MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

const areasDoc = read(join(root, "data/areas.json"));
const scores = read(join(root, "data/scores.json"));
const areas = areasDoc.areas;
const [b3, h1] = areasDoc.models.map((m) => m.id);

// countries ---------------------------------------------------------------------------------
const countriesTopo = read(require.resolve("world-atlas/countries-110m.json"));
const landTopo = read(require.resolve("world-atlas/land-110m.json"));
const countries = feature(countriesTopo, countriesTopo.objects.countries).features;
const land = feature(landTopo, landTopo.objects.land);

function vertices(geometry) {
  const out = [];
  const walk = (c) => (typeof c[0] === "number" ? out.push(c) : c.forEach(walk));
  walk(geometry.coordinates);
  return out;
}
function countryOf(area) {
  const point = [area.lon, area.lat];
  const hit = countries.find((c) => geoContains(c, point));
  if (hit) return { name: hit.properties.name, exact: true };
  // the 110 m coastline is coarse: take the country whose outline has the nearest vertex
  const nearest = countries.reduce((best, c) => {
    const d = Math.min(...vertices(c.geometry).map((v) => geoDistance(v, point)));
    return d < best.d ? { d, c } : best;
  }, { d: Infinity, c: null });
  return { name: nearest.c.properties.name, exact: false };
}
const places = {};
for (const a of areas) {
  places[a.short] = countryOf(a);
  if (!places[a.short].exact) console.warn(`note: ${a.short} is outside every 110 m polygon, nearest country used: ${places[a.short].name}`);
}
writeFileSync(join(root, "data/places.json"), JSON.stringify(Object.fromEntries(Object.entries(places).map(([k, v]) => [k, v.name])), null, 1) + "\n");
const countryCount = new Set(Object.values(places).map((p) => p.name)).size;

// map ---------------------------------------------------------------------------------------
// The land is a grid of dots (every DOT px, every other row shifted by half), kept where the
// Natural Earth land polygons contain the point. One path, one round dot per "M x y h0".
const W = 960;
const DOT = 9;
const projection = geoNaturalEarth1().fitWidth(W, { type: "Sphere" });
const path = geoPath(projection);
const top = projection([0, 84])[1];
const bottom = projection([0, -57])[1];
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
const dots = [];
for (let row = 0, y = top; y <= bottom; row += 1, y += DOT * 0.866) {
  for (let x = (row % 2) * (DOT / 2); x <= W; x += DOT) {
    const lonLat = projection.invert([x, y]);
    if (lonLat && geoContains(land, lonLat)) dots.push(`M${x.toFixed(1)} ${y.toFixed(1)}h0`);
  }
}
const pins = areas
  .map((a) => {
    const [x, y] = projection([a.lon, a.lat]);
    const kind = a.split === "test" ? "test" : "val";
    const label = `${a.short}, ${places[a.short].name}, ${a.split === "test" ? "test area" : "tuning area"}`;
    const at = `cx="${x.toFixed(1)}" cy="${y.toFixed(1)}"`;
    return `<a class="pin ${kind}" href="#explore" data-area="${a.short}" aria-label="${esc(label)}"><circle class="halo" ${at} r="16"/><circle class="dot" ${at} r="6"/></a>`;
  })
  .join("");
const map = `<svg class="map-data" viewBox="0 ${(top - 12).toFixed(1)} ${W} ${(bottom - top + 24).toFixed(1)}" role="group" aria-label="World map with the 16 areas as pins"><path class="map-dots" d="${dots.join("")}"/>${pins}</svg>`;
const mapHeading = `${NUMBER_WORDS[areas.length]} places in ${NUMBER_WORDS[countryCount].toLowerCase()} countries`;

// hero ---------------------------------------------------------------------------------------
const hero = areas.find((a) => a.short === HERO_AREA);
if (!hero) throw new Error(`the hero area ${HERO_AREA} is not in areas.json`);
const monthLabel = (m) => { const [y, mo] = m.split("_").map(Number); return `${MONTH_NAMES[mo - 1]} ${y}`; };
const sig3 = (x) => { const e = 10 ** (Math.floor(Math.log10(x)) - 2); return Math.round(x / e) * e; };
const group = (n) => Math.round(n).toLocaleString("en-US");

// scores -------------------------------------------------------------------------------------
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const mA = scores.models[b3], mB = scores.models[h1];
const row = (label, a, b) => `<tr><th scope="row">${label}</th><td class="num">${a}</td><td class="num">${b}</td></tr>`;
const table = `<table class="score"><caption class="visually-hidden">Scores of the two networks, in percent</caption><thead><tr><th scope="col"><span class="visually-hidden">Measure</span></th><th scope="col">${esc(mA.name)}</th><th scope="col">${esc(mB.name)}</th></tr></thead><tbody>`
  + row("Test score", pct(mA.test.f1), pct(mB.test.f1))
  + row("Flags that were right", pct(mA.test.precision), pct(mB.test.precision))
  + row("Real buildings found", pct(mA.test.recall), pct(mB.test.recall))
  + row("Tuning score", pct(mA.val.f1), pct(mB.val.f1))
  + `</tbody></table>`;

const big = scores.largest_area;
const lead = big.f1[h1] - big.f1[b3];
const without = big.f1_without[b3] - big.f1_without[h1];
if (!(lead > 0.05 && Math.abs(without) < 0.02)) {
  throw new Error(`the caveat sentence no longer fits the numbers (with: ${lead}, without: ${without}); rewrite it in tools/build.mjs`);
}
const caveat = `Area ${big.short} holds ${Math.round(100 * big.share)}% of the test pixels. There the ${mB.name} scores ${pct(big.f1[h1])} and the ${mA.name} ${pct(big.f1[b3])}. Without it, ${pct(big.f1_without[h1])} and ${pct(big.f1_without[b3])}.`;

const px = areas.map((a) => a.pixel_m2);
const pixelRange = `${Math.floor(Math.min(...px))} to ${Math.ceil(Math.max(...px))}`;

// fill the template --------------------------------------------------------------------------
const fills = {
  HERO_BEFORE: `data/images/${hero.short}/${hero.months[0]}.jpg`,
  HERO_AFTER: `data/images/${hero.short}/${hero.months[hero.months.length - 1]}.jpg`,
  HERO_BEFORE_LABEL: monthLabel(hero.months[0]),
  HERO_AFTER_LABEL: monthLabel(hero.months[hero.months.length - 1]),
  HERO_SHORT: hero.short,
  HERO_COUNTRY: places[hero.short].name,
  HERO_NUMBER: group(sig3(hero.whole.counts.truth_m2)),
  MAP: map,
  MAP_HEADING: mapHeading,
  TRUST_TABLE: table,
  CAVEAT: caveat,
  PIXEL_RANGE: pixelRange,
};
let html = readFileSync(join(here, "template.html"), "utf8");
for (const [key, value] of Object.entries(fills)) html = html.replaceAll(`{{${key}}}`, value);
const left = html.match(/\{\{[A-Z_]+\}\}/g);
if (left) throw new Error(`unfilled markers: ${[...new Set(left)].join(", ")}`);
writeFileSync(join(root, "index.html"), html);
console.log(`index.html written: ${areas.length} areas, ${countryCount} countries, hero ${hero.short}`);
