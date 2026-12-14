"""Make the files that the web portal reads, from the saved demo predictions and the images.

The portal is a static website: it runs no network and reads no GeoTIFF. This module turns the
files of `demo/` (the saved predictions) and the satellite images into small files that a
browser opens directly, and checks on the way that nothing was changed.

What it writes, all below one folder (default `portal/data`):

    areas.json        the 16 areas: place, size of a pixel, the months of the chain, and for each
                      step the counts of both networks and the total so far
    images/<area>/<month>.jpg      the picture of each month of the chain
    flags/<area>/<earlier>_<later>.png    four maps in one picture (see below), one per step
    flags/<area>/whole.png        the same four maps for the whole period
    scores.json       the scores of the reports, and the one-area caveat

Four maps in one picture. A flags picture is a grey picture of 8 bits per pixel. Each bit is one
yes/no map of the same size as the image:

    1  a real new building (the answer key)
    2  flagged by the first network (b3_e60)
    4  flagged by the second network (h1_e60)
    8  not usable (a cloud, or outside the image): left out of every count

The browser reads the values and paints the layers it is asked for. One picture holds all four
maps, so the files stay small, and PNG is lossless, so the maps are exact.

The whole period. A pixel that is new in two steps of the chain must count once, not twice, so
the total so far is the union of the steps: a pixel is counted if any step marks it.

Checks. Before anything is kept, every count made here is compared with `demo/pairs.csv`, which
was made from the same predictions by `demo.py`; the frozen cut-offs in the demo's manifest are
compared with the ones in the reports; the two networks must agree on the answer key and on the
number of positive pixels. A disagreement stops the export with a message. The new folder is
built next to the old one and takes its place only when everything is done, so a stopped run
never leaves half a portal.

Run it from the project root with the conda environment active:

    python -m geochange.portal
"""

import csv
from itertools import pairwise
import json
import math
from pathlib import Path
import re
import shutil
from typing import Annotated

import numpy as np
from PIL import Image
import rasterio
import typer

from geochange.config import INTERIM_DATA_DIR, PROJ_ROOT, REPORTS_DIR

PORTAL_DIR = PROJ_ROOT / "portal"
EARTH_RADIUS = 6378137.0  # metres: the radius of the sphere that Web Mercator is drawn on

FLAG_TRUTH = 1
FLAG_IGNORE = 8
MODEL_FLAGS = {"b3_e60": 2, "h1_e60": 4}
MODEL_NAMES = {"b3_e60": "Siamese U-Net", "h1_e60": "U-Net with an attention layer"}

COUNT_KEYS = ("predicted_px", "true_px", "tp", "fp", "fn", "ignored_px")

app = typer.Typer(help="Make the files that the web portal reads.")


# --- places -------------------------------------------------------------------------------------


def short_name(area):
    """Return the two map coordinates of an area name: "L15-0357E-1223N_1429_3296_13" -> "0357E-1223N"."""
    found = re.search(r"L15-(\d{4}E-\d{4}N)_", str(area))
    if found is None:
        raise ValueError(f"{area!r} is not an area name like L15-0357E-1223N_1429_3296_13")
    return found.group(1)


def mercator_to_lonlat(x, y):
    """Turn a point of Web Mercator (metres) into (longitude, latitude) in degrees."""
    longitude = math.degrees(x / EARTH_RADIUS)
    latitude = math.degrees(math.atan(math.sinh(y / EARTH_RADIUS)))
    return longitude, latitude


def centre_lonlat(path):
    """Return (longitude, latitude), in degrees, of the middle of the image at `path`.

    Raises ValueError for an image with no coordinate system, so that a pin is never put in the
    wrong place quietly.
    """
    with rasterio.open(path) as src:
        crs, transform, rows, columns = src.crs, src.transform, src.height, src.width
    if crs is None:
        raise ValueError(f"{path} has no coordinate system, so it cannot be placed on a map")
    x = transform.c + transform.a * columns / 2 + transform.b * rows / 2
    y = transform.f + transform.d * columns / 2 + transform.e * rows / 2
    if crs.to_epsg() == 3857:
        return mercator_to_lonlat(x, y)
    from rasterio.warp import transform as warp

    longitudes, latitudes = warp(crs, "EPSG:4326", [x], [y])
    return longitudes[0], latitudes[0]


# --- the four maps in one picture -----------------------------------------------------------------


def _flag_of(model):
    if model not in MODEL_FLAGS:
        raise ValueError(f"there is no flag for the model {model!r}; known: {sorted(MODEL_FLAGS)}")
    return MODEL_FLAGS[model]


def pack_flags(truth, predicted, ignore):
    """Put the answer key, the flagged pixels of each network and the unusable pixels in one map.

    `truth` is a 0/1 map, `predicted` is {model: Boolean map} and `ignore` a Boolean map, all of
    one size. Returns a uint8 map; the bits are the ones in the module description.
    """
    for model in predicted:
        _flag_of(model)
    truth = np.asarray(truth)
    ignore = np.asarray(ignore, dtype=bool)
    sizes = {truth.shape, ignore.shape, *(np.shape(p) for p in predicted.values())}
    if len(sizes) != 1:
        raise ValueError(f"the maps must have the same size, got {sorted(sizes)}")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("the truth map must hold only 0 or 1")
    flags = (truth == 1).astype(np.uint8) * np.uint8(FLAG_TRUTH)
    flags |= ignore.astype(np.uint8) * np.uint8(FLAG_IGNORE)
    for model, mask in predicted.items():
        flags |= np.asarray(mask, dtype=bool).astype(np.uint8) * np.uint8(MODEL_FLAGS[model])
    return flags


def unpack_flags(flags, model):
    """Return (truth, predicted, ignore) as Boolean maps, for one model."""
    flags = np.asarray(flags, dtype=np.uint8)
    return (
        (flags & FLAG_TRUTH) > 0,
        (flags & _flag_of(model)) > 0,
        (flags & FLAG_IGNORE) > 0,
    )


def count_flags(flags, model):
    """Count the pixels of one model in a flags map, leaving out every unusable pixel.

    The numbers and their names are those of `demo.count_pair`: `predicted_px`, `true_px`,
    `tp`, `fp`, `fn` and `ignored_px`.
    """
    truth, predicted, ignore = unpack_flags(flags, model)
    valid = ~ignore
    tp = int((predicted & truth & valid).sum())
    fp = int((predicted & ~truth & valid).sum())
    fn = int((~predicted & truth & valid).sum())
    return {
        "predicted_px": tp + fp,
        "true_px": tp + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ignored_px": int(ignore.sum()),
    }


def union_flags(maps):
    """Return the flags map where a bit is set if it is set in any of `maps`.

    This is how a whole period is counted: a pixel that is new in two steps counts once.
    """
    maps = [np.asarray(m, dtype=np.uint8) for m in maps]
    if not maps:
        raise ValueError("union_flags needs at least one map")
    if len({m.shape for m in maps}) != 1:
        raise ValueError("the maps must have the same size")
    total = maps[0].copy()
    for other in maps[1:]:
        total |= other
    return total


# --- reading the inputs ---------------------------------------------------------------------------


def read_table(path):
    """Read a CSV file into a list of dictionaries of strings."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_json(path, document):
    """Write `document` as JSON, creating the folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")


def image_file(images_dir, area, month):
    """Path of the image of one area in one month written "2018_06"."""
    return Path(images_dir) / area / "images" / f"global_monthly_{month}_mosaic_{area}.tif"


def read_picture(path):
    """Read the three colour bands of an image as a (rows, columns, 3) uint8 array."""
    with rasterio.open(path) as src:
        bands = src.read([1, 2, 3])
    if bands.dtype != np.uint8:
        raise ValueError(f"{path} must hold 8-bit bands, got {bands.dtype}")
    return np.moveaxis(bands, 0, -1)


def f1(counts):
    """Return the F1 score from tp, fp and fn (0 when nothing is flagged and nothing is new)."""
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def read_scores(reports_dir, manifest):
    """Read the scores of the reports and the one-area caveat; check them against the manifest.

    Returns the document of `scores.json`. Raises ValueError when a report was made with
    another cut-off or epoch than the demo files, when a network's per-area counts do not add
    up to the totals of its report, or when the two networks disagree on the number of
    positive pixels of an area (they are scored on the same answer key).
    """
    reports_dir = Path(reports_dir)
    models, areas = {}, {}
    for name, info in manifest["models"].items():
        report = json.loads((reports_dir / name / f"{name}_test.json").read_text())
        if abs(report["threshold"] - info["threshold"]) > 1e-9 or report["epoch"] != info["epoch"]:
            raise ValueError(
                f"{name} was scored with another cut-off or epoch ({report['threshold']}, epoch "
                f"{report['epoch']}) than the demo files ({info['threshold']}, epoch "
                f"{info['epoch']})"
            )
        rows = [
            r
            for r in read_table(reports_dir / name / f"{name}_test_areas.csv")
            if r["mode"] == "model"
        ]
        by_area = {
            r["area"]: {k: int(r[k]) for k in ("positive_px", "tp", "fp", "fn")} for r in rows
        }
        for key in ("tp", "fp", "fn"):
            if sum(r[key] for r in by_area.values()) != report[key]:
                raise ValueError(
                    f"the per-area {key} of {name} do not add up to the total of its report"
                )
        if len(by_area) != report["areas"]:
            raise ValueError(
                f"the report of {name} counts {report['areas']} areas, the table has {len(by_area)}"
            )
        areas[name] = by_area
        models[name] = {
            "name": MODEL_NAMES.get(name, name),
            "epoch": report["epoch"],
            "threshold": report["threshold"],
            "val": {k: report["val"][k] for k in ("precision", "recall", "f1", "iou")},
            "test": {
                k: report[k]
                for k in ("precision", "recall", "f1", "iou", "tp", "fp", "fn", "patches", "areas")
            },
        }
    names = list(areas)
    first = areas[names[0]]
    for name in names[1:]:
        same = set(areas[name]) == set(first) and all(
            areas[name][a]["positive_px"] == first[a]["positive_px"] for a in first
        )
        if not same:
            raise ValueError(
                f"{name} and {names[0]} disagree on the positive pixels of the test areas"
            )
    positives = {a: v["positive_px"] for a, v in first.items()}
    biggest = max(sorted(positives), key=lambda a: positives[a])
    caveat = {
        "area": biggest,
        "short": short_name(biggest),
        "share": positives[biggest] / sum(positives.values()),
        "f1": {n: f1(areas[n][biggest]) for n in names},
        "f1_without": {
            n: f1(
                {
                    k: sum(v[k] for a, v in areas[n].items() if a != biggest)
                    for k in ("tp", "fp", "fn")
                }
            )
            for n in names
        },
    }
    return {"models": models, "largest_area": caveat}


def plan_chains(demo_dir, manifest):
    """Read areas.csv and pairs.csv and return, for each area, its steps in order.

    Each area is a dictionary with `id`, `split`, `pixel_m2`, `months` and `steps`; a step is
    {"earlier", "later", "rows": {model: row of pairs.csv}}. Raises ValueError when a chain has
    a hole, or when pairs.csv lacks a row for a model.
    """
    demo_dir = Path(demo_dir)
    models = list(manifest["models"])
    rows = {}
    for row in read_table(demo_dir / "pairs.csv"):
        rows[(row["model"], row["area"], row["earlier"], row["later"])] = row
    plan = []
    for info in read_table(demo_dir / "areas.csv"):
        area = info["area"]
        chain = sorted(
            (r["earlier"], r["later"])
            for (model, a, _, _), r in rows.items()
            if model == models[0] and a == area and int(r["in_timeline"]) == 1
        )
        if not chain:
            raise ValueError(f"{area} has no step in its chain in pairs.csv")
        for before, after in pairwise(chain):
            if before[1] != after[0]:
                raise ValueError(
                    f"the chain of {area} has a hole between {before[1]} and {after[0]}"
                )
        if len(chain) != int(info["timeline_pairs"]):
            raise ValueError(
                f"{area}: areas.csv says {info['timeline_pairs']} steps, pairs.csv has {len(chain)}"
            )
        steps = []
        for earlier, later in chain:
            try:
                by_model = {m: rows[(m, area, earlier, later)] for m in models}
            except KeyError as error:
                raise ValueError(f"pairs.csv has no row {error.args[0]}") from None
            steps.append({"earlier": earlier, "later": later, "rows": by_model})
        plan.append(
            {
                "id": area,
                "split": info["split"],
                "pixel_m2": float(info["pixel_m2"]),
                "months": [chain[0][0], *(later for _, later in chain)],
                "steps": steps,
            }
        )
    return plan


def check_inputs(plan, demo_dir, images_dir, models):
    """Raise FileNotFoundError, naming the first, when an image or a saved prediction is missing."""
    images = [
        image_file(images_dir, area["id"], month) for area in plan for month in area["months"]
    ]
    missing = sorted(p for p in images if not p.exists())
    if missing:
        raise FileNotFoundError(f"{len(missing)} image files are missing, first: {missing[0]}")
    saved = [
        Path(demo_dir) / model / area["id"] / f"{s['earlier']}_to_{s['later']}.npz"
        for area in plan
        for s in area["steps"]
        for model in models
    ]
    missing = sorted(p for p in saved if not p.exists())
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} saved predictions are missing, first: {missing[0]}"
        )


# --- the export -----------------------------------------------------------------------------------


def summarise(flags, models, pixel_m2):
    """Counts of a flags map for each model, and the new area in m2: what the page prints."""
    counts = {m: count_flags(flags, m) for m in models}
    first = counts[models[0]]
    return {
        "truth_px": first["true_px"],
        "truth_m2": round(first["true_px"] * pixel_m2, 2),
        "ignored_px": first["ignored_px"],
        "models": {
            m: {
                "predicted_px": c["predicted_px"],
                "predicted_m2": round(c["predicted_px"] * pixel_m2, 2),
                "tp": c["tp"],
                "fp": c["fp"],
                "fn": c["fn"],
            }
            for m, c in counts.items()
        },
    }


def check_against_pairs(flags, models, step, area):
    """Raise ValueError when a count made here differs from the row of pairs.csv."""
    for model in models:
        mine = count_flags(flags, model)
        for key in COUNT_KEYS:
            theirs = int(step["rows"][model][key])
            if mine[key] != theirs:
                raise ValueError(
                    f"{key} of {model} for {area} {step['earlier']} to {step['later']} "
                    f"disagrees with pairs.csv: {mine[key]} here, {theirs} there"
                )


def save_picture(array, path, **options):
    """Write an array as an image file, creating the folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, **options)


def build_portal(
    demo_dir,
    images_dir,
    reports_dir,
    out_dir,
    *,
    jpeg_quality=82,
    progress=iter,
):
    """Write the files of the portal below `out_dir`, and return the document of areas.json.

    Everything is checked before the old folder is touched: the reports against the demo's
    manifest, the images and saved predictions on disk, and (area by area, while the files are
    made) every count against pairs.csv. Any failure raises and leaves `out_dir` as it was.
    """
    demo_dir, images_dir = Path(demo_dir), Path(images_dir)
    reports_dir, out_dir = Path(reports_dir), Path(out_dir)
    manifest = json.loads((demo_dir / "manifest.json").read_text())
    models = list(manifest["models"])
    for model in models:
        _flag_of(model)
    scores = read_scores(reports_dir, manifest)
    plan = plan_chains(demo_dir, manifest)
    check_inputs(plan, demo_dir, images_dir, models)

    part = out_dir.with_name(out_dir.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    try:
        areas = [
            export_area(area, demo_dir, images_dir, part, models, jpeg_quality)
            for area in progress(plan)
        ]
        document = {
            "gap_months": manifest["gaps"][0],
            "flag_bits": {"truth": FLAG_TRUTH, "ignore": FLAG_IGNORE, **MODEL_FLAGS},
            "models": [
                {"id": m, "name": MODEL_NAMES.get(m, m), **manifest["models"][m]} for m in models
            ],
            "areas": areas,
        }
        write_json(part / "areas.json", document)
        write_json(part / "scores.json", scores)
        shutil.rmtree(out_dir, ignore_errors=True)
        part.replace(out_dir)
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    return document


def export_area(area, demo_dir, images_dir, part, models, jpeg_quality):
    """Write the pictures and flags of one area and return its entry for areas.json."""
    short = short_name(area["id"])
    first = models[0]
    steps, flags_so_far, shape = [], [], None
    for step in area["steps"]:
        earlier, later = step["earlier"], step["later"]
        stored = {}
        for model in models:
            file = Path(demo_dir) / model / area["id"] / f"{earlier}_to_{later}.npz"
            with np.load(file) as arrays:
                stored[model] = (arrays["predicted"], arrays["truth"], arrays["ignore"])
        truth, ignore = stored[first][1], stored[first][2]
        for model in models[1:]:
            if not (
                np.array_equal(stored[model][1], truth)
                and np.array_equal(stored[model][2], ignore)
            ):
                raise ValueError(
                    f"{model} and {first} disagree on the answer key of {area['id']} {earlier} to {later}"
                )
        flags = pack_flags(truth, {m: stored[m][0] for m in models}, ignore)
        check_against_pairs(flags, models, step, area["id"])
        shape = flags.shape
        flags_path = f"flags/{short}/{earlier}_{later}.png"
        save_picture(flags, part / flags_path)
        flags_so_far.append(flags)
        union = union_flags(flags_so_far)
        steps.append(
            {
                "earlier": earlier,
                "later": later,
                "before": f"images/{short}/{earlier}.jpg",
                "after": f"images/{short}/{later}.jpg",
                "flags": flags_path,
                **summarise(flags, models, area["pixel_m2"]),
                "cum": summarise(union, models, area["pixel_m2"]),
            }
        )
    whole = union_flags(flags_so_far)
    save_picture(whole, part / f"flags/{short}/whole.png")
    for month in area["months"]:
        picture = read_picture(image_file(images_dir, area["id"], month))
        if picture.shape[:2] != shape:
            raise ValueError(
                f"the image of {area['id']} in {month} is {picture.shape[:2]}, its maps are {shape}"
            )
        save_picture(
            picture, part / f"images/{short}/{month}.jpg", format="JPEG", quality=jpeg_quality
        )
    longitude, latitude = centre_lonlat(image_file(images_dir, area["id"], area["months"][0]))
    entry = {
        "id": area["id"],
        "short": short,
        "split": area["split"],
        "pixel_m2": area["pixel_m2"],
        "width": int(shape[1]),
        "height": int(shape[0]),
        "lon": round(longitude, 5),
        "lat": round(latitude, 5),
        "months": area["months"],
        "steps": steps,
        "whole": {"flags": f"flags/{short}/whole.png", "counts": steps[-1]["cum"]},
    }
    return entry


@app.command()
def main(
    demo_dir: Annotated[
        Path, typer.Option(help="Folder made by `python -m geochange.demo`")
    ] = PROJ_ROOT / "demo",
    images_dir: Annotated[
        Path, typer.Option(help="Folder of the satellite images")
    ] = INTERIM_DATA_DIR / "images",
    reports_dir: Annotated[Path, typer.Option(help="Folder of the reports")] = REPORTS_DIR,
    out_dir: Annotated[Path, typer.Option(help="Folder for the portal's files")] = PORTAL_DIR
    / "data",
    jpeg_quality: Annotated[int, typer.Option(help="JPEG quality of the pictures")] = 82,
):
    """Make the files that the web portal reads and check them against the demo tables."""
    from tqdm import tqdm

    document = build_portal(
        demo_dir,
        images_dir,
        reports_dir,
        out_dir,
        jpeg_quality=jpeg_quality,
        progress=lambda items: tqdm(items, unit="area"),
    )
    steps = sum(len(a["steps"]) for a in document["areas"])
    typer.echo(f"{len(document['areas'])} areas, {steps} steps written to {out_dir}")


if __name__ == "__main__":
    app()
