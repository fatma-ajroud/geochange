"""Predict the held-out areas once and save everything the demo shows.

The demo never runs a network. This module does that work ahead of time, for the val and test
areas (16 in all) and for each network, and writes plain files that a viewer can read on any
laptop:

    demo/<model>/<area>/<earlier>_to_<later>.npz   predicted, truth, ignore: Boolean maps
    demo/pairs.csv      one row per model and pair: the pixel counts and the new area in m2
    demo/timeline.csv   the running total of new area along one chain of steps per area
    demo/areas.csv      one row per area: the size of a pixel on the ground, the chain
    demo/manifest.json  which networks and which frozen cut-offs made the files

What is predicted. Every pair of valid months exactly 3 months apart (the gap the reports
call "gap 3"). The prediction is the one the reports score: same patches, same frozen cut-off
(`modeling.predict`). Nothing here chooses anything on the test areas; the files only show, for
every pair, what the frozen network flagged.

The timeline. Summing the new area of every pair would count a building twice, because pairs
overlap (January to April and February to May share two months). So each area gets one chain: a
run of pairs where each starts in the month the previous one ended (January to April, April to
July, and so on). The longest run is used; if two are as long, the earlier one. The running
total of the new area along the chain is the timeline. A chain stops at a month with no valid
image, so an area with a gap in its record shows only its longest unbroken stretch.

The area of a pixel. The images are in Web Mercator, which stretches the map away from the
equator: a pixel is 4.78 m wide on the map but only 4.78 x cos(latitude) m on the ground (about
4.0 m in the areas of this project). `pixel_area_m2` makes that correction, with the latitude
read from the middle of the tile.

A run can be stopped and started again: a pair that is already saved is not predicted again.
Run it from the project root with the conda environment active:

    python -m geochange.demo
"""

import json
import math
from pathlib import Path
from typing import Annotated

import numpy as np
import rasterio
import typer

from geochange.baselines import write_table
from geochange.config import MODELS_DIR, PROJ_ROOT, REPORTS_DIR
from geochange.final_test import progress_bar, show_refusal_and_exit
from geochange.labels import month_index
from geochange.loader import (
    CHANGES_DIR,
    EXPECTED_MASK_FILES,
    IMAGES_DIR,
    VALID_MONTHS,
    change_path,
    check_mask_files,
    image_path,
    month_name,
)
from geochange.loader import (
    SPLIT as SPLIT_FILE,
)
from geochange.modeling.predict import load_predictor, read_pair
from geochange.pairs import SPLITS, pairs_for_split
from geochange.patches import PATCH, TILE

DEMO_DIR = PROJ_ROOT / "demo"
GAP = 3  # months between the two dates of a pair (the gap the reports use first)
MODELS = ("b3_e60", "h1_e60")
EARTH_RADIUS = 6378137.0  # metres: the radius of the sphere that Web Mercator is drawn on
COUNT_NAMES = ("predicted_px", "true_px", "tp", "fp", "fn", "ignored_px")

app = typer.Typer(help="Predict the val and test areas once and save what the demo shows.")


def pixel_area_m2(path):
    """Return the ground area of one pixel of the image at `path`, in square metres.

    Web Mercator (EPSG:3857) is corrected for the latitude of the middle of the image: lengths
    on the ground are the lengths on the map times cos(latitude), so an area is times
    cos(latitude) squared. A map in metres of another kind (a UTM zone) is taken as it is.
    Raises ValueError for an image with no coordinate system or one that is not in metres, so
    that a wrong area is never written quietly.
    """
    with rasterio.open(path) as src:
        crs, transform, rows = src.crs, src.transform, src.height
    if crs is None:
        raise ValueError(f"{path} has no coordinate system, so its pixel size is unknown")
    if crs.to_epsg() == 3857:
        y_middle = transform.f + transform.e * rows / 2
        latitude = math.atan(math.sinh(y_middle / EARTH_RADIUS))
        scale = math.cos(latitude) ** 2
    elif crs.is_projected and crs.linear_units_factor[1] == 1.0:
        scale = 1.0
    else:
        raise ValueError(f"{path} must be in Web Mercator or another map in metres, got {crs}")
    return abs(transform.a * transform.e) * scale


def count_pair(predicted, truth, ignore):
    """Count the pixels of one pair, leaving out every ignored pixel.

    `predicted` and `ignore` are Boolean maps and `truth` a 0/1 map of the same size.
    Returns a dictionary with the pixels flagged (`predicted_px`), the pixels that really are
    new buildings (`true_px`), `tp`, `fp`, `fn`, and the number of ignored pixels.
    """
    predicted = np.asarray(predicted, dtype=bool)
    truth = np.asarray(truth) == 1
    ignore = np.asarray(ignore, dtype=bool)
    if not predicted.shape == truth.shape == ignore.shape:
        raise ValueError(
            "the three maps must have the same size, got "
            f"{predicted.shape}, {truth.shape} and {ignore.shape}"
        )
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


def chain_pairs(pairs):
    """Return the longest run of pairs where each one starts where the previous one ended.

    `pairs` are (earlier, later) with months as (year, month), all of one gap, in any order.
    Of two runs as long, the one that starts earlier is taken. Returns [] for no pairs and
    raises ValueError if a month starts two pairs (more than one gap), where "the run" would
    fork.
    """
    by_start = {}
    for earlier, later in pairs:
        if earlier in by_start:
            raise ValueError(
                f"the month {month_name(earlier)} starts two pairs: a chain needs one gap only"
            )
        by_start[earlier] = (earlier, later)
    ends = {later for _, later in by_start.values()}
    chains = []
    for start in sorted(by_start, key=month_index):
        if start in ends:
            continue  # this month belongs to a run that began earlier
        chain, step = [], by_start[start]
        while step is not None:
            chain.append(step)
            step = by_start.get(step[1])
        chains.append(chain)
    if not chains:
        return []
    return max(chains, key=lambda chain: (len(chain), -month_index(chain[0][0])))


def timeline_rows(rows):
    """Turn the rows of pairs.csv into the running total of new area along each chain.

    Only rows with `in_timeline` equal to 1 are used. Every model and area gets one row for
    the month its chain starts (all zero) and one row for the end of every step, with the area
    of that step and the total so far, in pixels and in square metres.
    """
    groups = {}
    for row in rows:
        if int(row["in_timeline"]) == 1:
            groups.setdefault((row["model"], row["area"]), []).append(row)
    table = []
    for (model, area), steps in sorted(groups.items()):
        steps = sorted(steps, key=lambda r: r["later"])
        zero = dict.fromkeys(
            (
                "step_true_px",
                "step_predicted_px",
                "step_true_m2",
                "step_predicted_m2",
                "cum_true_px",
                "cum_predicted_px",
                "cum_true_m2",
                "cum_predicted_m2",
            ),
            0,
        )
        head = {"model": model, "area": area, "split": steps[0]["split"]}
        table.append({**head, "month": min(r["earlier"] for r in steps), **zero})
        total = dict(zero)
        for r in steps:
            step = {
                "step_true_px": int(r["true_px"]),
                "step_predicted_px": int(r["predicted_px"]),
                "step_true_m2": float(r["true_m2"]),
                "step_predicted_m2": float(r["predicted_m2"]),
            }
            for name in ("true_px", "predicted_px", "true_m2", "predicted_m2"):
                total[f"cum_{name}"] = round(total[f"cum_{name}"] + step[f"step_{name}"], 2)
            table.append(
                {
                    **head,
                    "month": r["later"],
                    **step,
                    **{k: v for k, v in total.items() if k.startswith("cum")},
                }
            )
    return table


def pair_file(out_dir, model, area, earlier, later):
    """Path of the saved prediction of one model for one pair; months are (year, month)."""
    name = f"{month_name(earlier)}_to_{month_name(later)}.npz"
    return Path(out_dir) / model / area / name


def save_pair(path, predicted, truth, ignore):
    """Write the three maps of a pair, whole or not at all (a file that exists is complete)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + "_part.npz")
    np.savez_compressed(temporary, predicted=predicted, truth=truth, ignore=ignore)
    temporary.replace(path)


def load_pair(path):
    """Read a saved pair: returns (predicted, truth, ignore)."""
    with np.load(path) as stored:
        return stored["predicted"], stored["truth"], stored["ignore"]


def model_summary(predictor):
    """What identifies a model's predictions: the weights' epoch and the frozen cut-off."""
    return {
        "epoch": predictor.epoch,
        "threshold": predictor.threshold,
        "k": predictor.k,
        "bins": predictor.bins,
    }


def refuse_stale_folder(out_dir, name, predictor):
    """Raise ValueError when `out_dir/name` holds predictions of other weights or cut-off.

    Predictions are kept from one run to the next, so a folder made for another epoch or
    another cut-off would be shown as if it belonged to this network. The identifying numbers
    are saved in the folder (`model.json`) and compared.
    """
    folder = Path(out_dir) / name
    marker = folder / "model.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved != model_summary(predictor):
            raise ValueError(
                f"{folder} was made with other weights or another cut-off ({saved}, "
                f"now {model_summary(predictor)}). Delete that folder to build it again."
            )


def check_files(pairs, images_dir, changes_dir):
    """Raise FileNotFoundError, naming the first, when an image or change mask is missing."""
    images = {(area, month) for _, area, *months in pairs for month in months}
    missing = sorted(
        path
        for path in (image_path(images_dir, area, month) for area, month in images)
        if not path.exists()
    )
    if missing:
        raise FileNotFoundError(f"{len(missing)} image files are missing, first: {missing[0]}")
    masks = (change_path(changes_dir, *pair[1:]) for pair in pairs)
    missing = sorted(path for path in masks if not path.exists())
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} change mask files are missing, first: {missing[0]}. "
            "Draw them with build_change_masks."
        )


def build_demo(
    predictors,
    out_dir,
    *,
    splits=("val", "test"),
    gaps=(GAP,),
    images_dir=IMAGES_DIR,
    changes_dir=CHANGES_DIR,
    valid_months_path=VALID_MONTHS,
    split_path=SPLIT_FILE,
    tile=TILE,
    patch=PATCH,
    expected_masks=EXPECTED_MASK_FILES,
    pixel_area=pixel_area_m2,
    batch_size=16,
    progress=iter,
):
    """Predict every pair of `splits` with every predictor, save the files, return the rows.

    `predictors` is {name: Predictor}. Each pair is read from disk once, however many models
    there are, and a pair already saved is not predicted again. The returned rows are those of
    `pairs.csv`. Every refusal (an unknown split, a wrong number of cloud-mask files, no pairs,
    a missing image or change mask, a folder made by other weights) happens before a pair is
    predicted and before anything is written.
    """
    out_dir = Path(out_dir)
    unknown = [split for split in splits if split not in SPLITS]
    if unknown:
        raise ValueError(f"Unknown split {unknown[0]!r}; use one of {SPLITS}.")
    check_mask_files(images_dir, expected_masks)
    pairs = [
        (split, area, earlier, later)
        for split in splits
        for area, earlier, later in pairs_for_split(split, valid_months_path, split_path, gaps)
    ]
    if not pairs:
        raise ValueError(f"There are no pairs of the gaps {tuple(gaps)} in the splits {splits}.")
    check_files(pairs, images_dir, changes_dir)
    for name, predictor in predictors.items():
        refuse_stale_folder(out_dir, name, predictor)
    for name, predictor in predictors.items():
        (out_dir / name).mkdir(parents=True, exist_ok=True)
        (out_dir / name / "model.json").write_text(json.dumps(model_summary(predictor)) + "\n")

    by_area = {}
    for split, area, earlier, later in pairs:
        by_area.setdefault(area, {"split": split, "pairs": []})["pairs"].append((earlier, later))
    pixel_m2 = {
        area: pixel_area(image_path(images_dir, area, info["pairs"][0][0]))
        for area, info in by_area.items()
    }
    chains = {area: chain_pairs(info["pairs"]) for area, info in by_area.items()}

    rows = []
    for split, area, earlier, later in progress(pairs):
        files = {name: pair_file(out_dir, name, area, earlier, later) for name in predictors}
        todo = [name for name, file in files.items() if not file.exists()]
        if todo:
            raw_a, raw_b, ignore = read_pair(images_dir, area, earlier, later)
            with np.load(change_path(changes_dir, area, earlier, later)) as stored:
                truth = stored["change"]
            if truth.shape != raw_a.shape[-2:]:
                raise ValueError(
                    f"the change mask {truth.shape} does not fit its image {raw_a.shape[-2:]} "
                    f"for {area} {month_name(earlier)} to {month_name(later)}"
                )
            for name in todo:
                predicted = predictors[name].predict(
                    raw_a, raw_b, tile=tile, patch=patch, batch_size=batch_size
                )
                save_pair(files[name], predicted, truth, ignore)
        for name in predictors:
            predicted, truth, ignore = load_pair(files[name])
            counts = count_pair(predicted, truth, ignore)
            rows.append(
                {
                    "model": name,
                    "area": area,
                    "split": split,
                    "earlier": month_name(earlier),
                    "later": month_name(later),
                    "in_timeline": int((earlier, later) in chains[area]),
                    **counts,
                    "ignored_share": round(counts["ignored_px"] / ignore.size, 6),
                    "predicted_m2": round(counts["predicted_px"] * pixel_m2[area], 2),
                    "true_m2": round(counts["true_px"] * pixel_m2[area], 2),
                }
            )
    rows = [row for name in predictors for row in rows if row["model"] == name]

    write_table(rows, out_dir / "pairs.csv")
    write_table(timeline_rows(rows), out_dir / "timeline.csv")
    write_table(
        [
            {
                "area": area,
                "split": info["split"],
                "pixel_m2": round(pixel_m2[area], 4),
                "pairs": len(info["pairs"]),
                "timeline_pairs": len(chains[area]),
                "timeline_start": month_name(chains[area][0][0]),
                "timeline_end": month_name(chains[area][-1][1]),
            }
            for area, info in sorted(by_area.items())
        ],
        out_dir / "areas.csv",
    )
    manifest = {
        "gaps": list(gaps),
        "splits": list(splits),
        "tile": tile,
        "patch": patch,
        "models": {name: model_summary(predictor) for name, predictor in predictors.items()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return rows


@app.command()
def main(
    models: Annotated[
        list[str] | None, typer.Option(help="The runs to predict with (default: b3_e60, h1_e60)")
    ] = None,
    out_dir: Annotated[Path, typer.Option(help="Folder for the saved files")] = DEMO_DIR,
    splits: Annotated[
        list[str] | None, typer.Option(help="Which areas to predict (default: val and test)")
    ] = None,
    models_dir: Annotated[Path, typer.Option(help="Folder with one folder per run")] = MODELS_DIR,
    reports_dir: Annotated[
        Path, typer.Option(help="Folder with one folder per run, holding the frozen cut-off")
    ] = REPORTS_DIR,
    images_dir: Annotated[
        Path, typer.Option(help="Folder with one sub-folder per area")
    ] = IMAGES_DIR,
    changes_dir: Annotated[
        Path, typer.Option(help="Folder with the saved change masks")
    ] = CHANGES_DIR,
    expected_masks: Annotated[
        int, typer.Option(help="Number of cloud-mask files that must exist in images_dir")
    ] = EXPECTED_MASK_FILES,
    batch_size: Annotated[int, typer.Option(help="Patches per batch")] = 16,
):
    """Predict every 3-month pair of the val and test areas and save what the demo shows."""
    predictors = {}
    for name in models or MODELS:
        try:
            predictors[name] = load_predictor(name, models_dir=models_dir, reports_dir=reports_dir)
        except (FileNotFoundError, ValueError) as error:
            typer.echo(f"{name}: {error}")
            raise typer.Exit(1)
    try:
        rows = build_demo(
            predictors,
            out_dir,
            splits=tuple(splits or ("val", "test")),
            images_dir=images_dir,
            changes_dir=changes_dir,
            expected_masks=expected_masks,
            batch_size=batch_size,
            progress=progress_bar(),
        )
    except (FileNotFoundError, ValueError) as error:
        show_refusal_and_exit(error)
    typer.echo(f"Saved {len(rows)} predictions of {len(predictors)} networks in {out_dir}")


if __name__ == "__main__":
    app()
