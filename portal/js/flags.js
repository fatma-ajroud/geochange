// Reading the flags pictures and painting their layers.
//
// A flags picture is a grey PNG. Each bit of a pixel is one yes/no map (see geochange/portal.py):
// 1 a real new building, 2 flagged by the first network, 4 flagged by the second, 8 unusable.

import { tokenColour } from "./util.js";

export const BIT = { truth: 1, ignore: 8 };

const pictures = new Map();
const maps = new Map();

/** Load a picture once. */
export function loadImage(url) {
  if (!pictures.has(url)) {
    pictures.set(
      url,
      new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error(`could not load ${url}`));
        image.src = url;
      }),
    );
  }
  return pictures.get(url);
}

/** Decode a flags PNG into {width, height, data: Uint8Array of the bit values}. Exact: no colour conversion. */
export function loadFlags(url) {
  if (!maps.has(url)) maps.set(url, decode(url));
  return maps.get(url);
}

async function decode(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not load ${url}`);
  const bitmap = await createImageBitmap(await response.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const canvas = document.createElement("canvas");
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  const data = new Uint8Array(canvas.width * canvas.height);
  for (let i = 0; i < data.length; i += 1) data[i] = rgba[i * 4];
  return { width: canvas.width, height: canvas.height, data };
}

let colours = null;
/** The four layer colours, read from the stylesheet's tokens once. */
export function layerColours() {
  if (!colours) {
    colours = {
      found: tokenColour("--color-found", 240),
      missed: tokenColour("--color-missed", 235),
      extra: tokenColour("--color-extra", 235),
      ignored: tokenColour("--color-ignored", 140),
    };
  }
  return colours;
}

/**
 * Paint the layers of one flags map for one network on a transparent canvas.
 * layers: {truth, flags, ignored} (booleans); bit: the network's bit.
 * Real-only, flagged-only and both are grown by one pixel (a plus shape) so that
 * small buildings show at the size of the page; the counts never use this picture.
 */
export function paintLayers(target, flags, bit, layers) {
  const { width, height, data } = flags;
  if (target.width !== width || target.height !== height) {
    target.width = width;
    target.height = height;
  }
  const ctx = target.getContext("2d");
  const out = ctx.createImageData(width, height);
  const pixels = out.data;
  const c = layerColours();
  const palette = [null, c.missed, c.extra, c.found, c.ignored];
  const grown = new Uint8Array(width * height);
  const mark = (index, value) => { if (grown[index] < value) grown[index] = value; };
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = y * width + x;
      const f = data[i];
      const real = layers.truth && (f & BIT.truth) !== 0;
      const flagged = layers.flags && (f & bit) !== 0;
      const value = real && flagged ? 3 : flagged ? 2 : real ? 1 : 0;
      if (value === 0) continue;
      mark(i, value);
      if (x > 0) mark(i - 1, value);
      if (x < width - 1) mark(i + 1, value);
      if (y > 0) mark(i - width, value);
      if (y < height - 1) mark(i + width, value);
    }
  }
  for (let i = 0; i < grown.length; i += 1) {
    let value = grown[i];
    if (layers.ignored && (data[i] & BIT.ignore) !== 0) value = 4;
    const colour = palette[value];
    if (colour) {
      const j = i * 4;
      pixels[j] = colour[0];
      pixels[j + 1] = colour[1];
      pixels[j + 2] = colour[2];
      pixels[j + 3] = colour[3];
    }
  }
  ctx.putImageData(out, 0, 0);
  return target;
}
