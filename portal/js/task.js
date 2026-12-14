// The third picture of the task card: the later photo with the hybrid network's flags and the real
// new buildings painted on top, for the same area as the hero. It stays hidden if anything fails,
// so the card still reads with its two photos.

import { loadFlags, loadImage, paintLayers } from "./flags.js";

export async function initTask({ areasDoc }) {
  const figure = document.getElementById("task-flags");
  const card = document.getElementById("task");
  if (!figure || !card) return;
  const area = areasDoc.areas.find((a) => a.short === card.dataset.area);
  if (!area) return;
  const network = areasDoc.models[areasDoc.models.length - 1].id;
  try {
    const [image, flags] = await Promise.all([
      loadImage(`data/${area.steps[area.steps.length - 1].after}`),
      loadFlags(`data/${area.whole.flags}`),
    ]);
    const canvas = figure.querySelector("canvas");
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0);
    const overlay = document.createElement("canvas");
    paintLayers(overlay, flags, areasDoc.flag_bits[network], { truth: true, flags: true, ignored: false });
    ctx.drawImage(overlay, 0, 0);
    figure.hidden = false;
  } catch {
    figure.hidden = true;
  }
}
