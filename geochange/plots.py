"""Figures for the report and for looking at the data.

    python -m geochange.plots <area folder> [months ...]

Makes a contact sheet for ONE SpaceNet 7 area: monthly images with the building outlines
drawn on top. With no months given, it shows the first, middle and last month. Red outlines
are the building labels of that month; a cloudy or hazy image with few or no outlines means
the labels were dropped for that month.

The area folder needs images/*.tif and labels_match_pix/*.geojson, for example
data/interim/sample/<area> or an area unpacked under data/interim.
"""

import glob
import json
import os
from pathlib import Path
from typing import Annotated

from loguru import logger
from PIL import Image, ImageDraw
import typer

from geochange.config import FIGURES_DIR
from geochange.labels import MONTH_RE

SIZE = 512
BAR = 22
MAX_COLUMNS = 3

app = typer.Typer(add_completion=False)


def month_of(path):
    """The month in a file name as 2018_06, or None."""
    match = MONTH_RE.search(os.path.basename(path))
    return f"{match.group(1)}_{match.group(2)}" if match else None


def load_image(path):
    """Open a TIFF as an RGB picture. Falls back to rasterio when installed."""
    try:
        img = Image.open(path)
        img.load()
        return img.convert("RGB")
    except (OSError, ValueError, NotImplementedError):  # Pillow cannot read this TIFF
        import rasterio

        with rasterio.open(path) as src:
            arr = src.read([1, 2, 3]).transpose(1, 2, 0)
        if arr.dtype != "uint8":
            arr = (255 * (arr / max(1, arr.max()))).astype("uint8")
        return Image.fromarray(arr)


def load_outlines(aoi, month):
    """Outer rings of every building polygon of one month, in pixel coordinates."""
    files = glob.glob(os.path.join(aoi, "labels_match_pix", f"global_monthly_{month}_*.geojson"))
    if not files:
        return []
    with open(files[0]) as fh:
        features = json.load(fh).get("features", [])
    rings = []
    for feature in features:
        geom = feature.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if geom.get("type") == "Polygon":
            polygons = [coords]
        elif geom.get("type") == "MultiPolygon":
            polygons = coords
        else:
            continue
        for polygon in polygons:
            if polygon:
                rings.append([tuple(p[:2]) for p in polygon[0]])
    return rings


def contact_sheet(aoi, months=None):
    """Return (picture, months shown) for one area."""
    images = {
        month_of(p): p for p in glob.glob(os.path.join(aoi, "images", "*.tif")) if month_of(p)
    }
    if not images:
        raise FileNotFoundError(
            f"No images found in {aoi}/images. Did you extract the images for this area?"
        )
    available = sorted(images)
    chosen = list(months) or [available[0], available[len(available) // 2], available[-1]]
    missing = [m for m in chosen if m not in images]
    if missing:
        raise ValueError(f"Months not found: {missing}. Available months: {available}")

    columns = min(MAX_COLUMNS, len(chosen))
    rows = (len(chosen) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * SIZE, rows * (SIZE + BAR)), "white")
    for index, month in enumerate(chosen):
        img = load_image(images[month])
        scale = SIZE / img.width
        img = img.resize((SIZE, int(img.height * scale)))
        draw = ImageDraw.Draw(img)
        outlines = load_outlines(aoi, month)
        for ring in outlines:
            pts = [(x * scale, y * scale) for x, y in ring]
            if len(pts) > 1:
                draw.line(pts + [pts[0]], fill=(255, 0, 0), width=1)
        tile = Image.new("RGB", (SIZE, SIZE + BAR), "white")
        tile.paste(img, (0, BAR))
        ImageDraw.Draw(tile).text(
            (6, 5), f"{month}   labelled buildings: {len(outlines)}", fill=(0, 0, 0)
        )
        sheet.paste(tile, ((index % columns) * SIZE, (index // columns) * (SIZE + BAR)))
    return sheet, chosen


@app.command()
def main(
    aoi: Annotated[Path, typer.Argument(help="Path to one area folder")],
    months: Annotated[
        list[str] | None,
        typer.Argument(help="Months like 2018_06; default first, middle, last"),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(help="Output PNG; default reports/figures/preview_<area>.png"),
    ] = None,
):
    """Make a contact sheet of monthly images with building outlines for ONE area."""
    try:
        sheet, chosen = contact_sheet(str(aoi), months or [])
    except (FileNotFoundError, ValueError) as err:
        typer.echo(str(err), err=True)
        raise typer.Exit(1)
    out = out or FIGURES_DIR / f"preview_{aoi.resolve().name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    logger.success(f"Wrote {out}  (months: {', '.join(chosen)})")


if __name__ == "__main__":
    app()
