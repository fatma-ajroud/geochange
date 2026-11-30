"""B1, the baseline that needs no training: subtract the two dates and threshold the result.

For every pixel we measure how much the colours changed between the two dates, and call the
pixel a new building when that number is above one threshold. This is image differencing, the
simplest classic change-detection method (Singh, 1989, "Digital change detection techniques
using remotely-sensed data", Int. J. Remote Sensing 10(6), 989-1003).

Two ways to measure the change, both on the three colour bands and both in [0, 1]:

    abs      the mean over the bands of |later - earlier|
    matched  the same, after taking away the typical brightness change of each band in the
             patch (the median over the pixels that are not ignored). Season, haze and sun
             angle shift the colours of a whole patch, and this removes that shift.

The threshold is chosen once, on the validation areas, as the one with the best F1 (see
`best_threshold`). The test split is never read here: it is scored once, at the end, with the
threshold frozen on validation.

How the scan works. Trying 1,000 thresholds one after the other would read every patch 1,000
times. Instead each pixel is dropped into one of `BINS` score bins, separately for pixels that
are new buildings and for pixels that are not, and a threshold k / BINS then simply flags every
pixel in bin k or above. Counts for all thresholds come from running sums over the bins.

Run it from the project root with the conda environment active:

    python -m geochange.baselines
"""

import csv
import json
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from geochange.config import FIGURES_DIR, REPORTS_DIR
from geochange.figures import curve_figure
from geochange.loader import PatchDataset

MODES = ("abs", "matched")
BINS = 1000  # our choice: a step of 0.001 in the score is finer than any score can be trusted
TUNING_SPLITS = ("train", "val")  # the only splits this module may look at
BASELINES_DIR = REPORTS_DIR / "baselines"
CURVE_COLUMNS = (
    "split",
    "mode",
    "threshold",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1",
    "iou",
)


def difference_map(image_a, image_b, ignore, mode="abs"):
    """Return how much each pixel changed between two dates, as a (rows, columns) array in [0, 1].

    `image_a` and `image_b` are (3, rows, columns) with values in [0, 1], `ignore` is a boolean
    (rows, columns) array that is True for pixels that must not count, and `mode` is "abs" or
    "matched" (see the top of this file).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    change = image_b.astype(np.float32) - image_a.astype(np.float32)
    if mode == "matched":
        valid = ~ignore
        if valid.any():  # a patch with nothing left to look at has nothing to correct
            change = change - np.median(change[:, valid], axis=1)[:, None, None]
    return np.clip(np.abs(change).mean(axis=0), 0.0, 1.0).astype(np.float32)


def score_bins(score, bins=BINS):
    """Return the bin of every score: 0 for [0, 1/bins), 1 for [1/bins, 2/bins) and so on.

    A score of exactly 1.0 goes into the last bin, and an edge belongs to the bin above it.
    """
    index = np.floor(np.asarray(score, dtype=np.float64) * bins).astype(np.int64)
    return np.clip(index, 0, bins - 1)


def tally(score, change, ignore, bins=BINS):
    """Count the pixels of a patch in each score bin: a (2, bins) array of integers.

    Row 0 counts the pixels that are new buildings, row 1 all other pixels. Ignored pixels are
    left out of both rows.
    """
    index = score_bins(score, bins)
    valid = ~ignore
    new = valid & (change == 1)
    other = valid & ~new
    return np.stack(
        [np.bincount(index[new], minlength=bins), np.bincount(index[other], minlength=bins)]
    )


def pool(by_area):
    """Add up the tallies of several areas into one (2, bins) tally."""
    return sum(by_area.values())


def scores(tp, fp, fn):
    """Return precision, recall, F1 and IoU from the three counts, as a dictionary.

    Every ratio whose bottom is 0 is 0. Works on single numbers and on whole arrays.
    """
    tp, fp, fn = (np.asarray(count, dtype=np.float64) for count in (tp, fp, fn))

    def ratio(top, bottom):
        out = np.divide(top, bottom, out=np.zeros(np.shape(bottom)), where=bottom > 0)
        return float(out) if out.ndim == 0 else out

    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),  # the same number as Dice
        "iou": ratio(tp, tp + fp + fn),
    }


def sweep(counts):
    """Return the counts (tp, fp, fn) for every bin k, flagging the pixels in bin k or above."""
    new, other = counts
    tp = np.cumsum(new[::-1])[::-1]
    fp = np.cumsum(other[::-1])[::-1]
    return tp, fp, new.sum() - tp


def curve_rows(counts, split, mode):
    """Turn a (2, bins) tally into one row per threshold k / bins, from 0 up."""
    bins = counts.shape[1]
    tp, fp, fn = sweep(counts)
    measured = scores(tp, fp, fn)
    return [
        {
            "split": split,
            "mode": mode,
            "threshold": k / bins,
            "tp": int(tp[k]),
            "fp": int(fp[k]),
            "fn": int(fn[k]),
            **{name: float(values[k]) for name, values in measured.items()},
        }
        for k in range(bins)
    ]


def best_threshold(rows):
    """Pick the row with the highest F1; when two tie, the higher (stricter) threshold wins.

    The tie rule is our choice. It only matters when two thresholds flag exactly the same
    pixels or score exactly the same, which is rare on real data.
    """
    return max(rows, key=lambda row: (row["f1"], row["threshold"]))


def area_rows(by_area, k):
    """Score every area on its own at bin k, the threshold k / bins: one row per area."""
    rows = []
    for area, counts in sorted(by_area.items()):
        tp, fp, fn = (int(count[k]) for count in sweep(counts))
        rows.append(
            {
                "area": area,
                "threshold": k / counts.shape[1],
                "positive_px": int(counts[0].sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                **scores(tp, fp, fn),
            }
        )
    return rows


def evaluate(dataset, modes=MODES, bins=BINS, progress=iter):
    """Read every patch of a `PatchDataset` once and tally its scores, per mode and per area.

    Returns {mode: {area: (2, bins) tally}}. `progress` wraps the loop over patches, for example
    with a progress bar.
    """
    by_area = {mode: {} for mode in modes}
    for index in progress(range(len(dataset))):
        example = dataset[index]
        area, change, ignore = example["area"], example["change"], example["ignore"]
        for mode in modes:
            score = difference_map(example["image_a"], example["image_b"], ignore, mode)
            counts = tally(score, change, ignore, bins)
            by_area[mode][area] = by_area[mode].get(area, 0) + counts
    return by_area


def baseline(datasets, modes=MODES, bins=BINS, progress=iter):
    """Run B1 on the tuning splits and freeze one threshold per mode on "val".

    `datasets` maps a split name to its `PatchDataset`. Asking for any split outside
    `TUNING_SPLITS` is an error, so the test areas cannot be looked at by accident.
    Returns the curves (one row per split, mode and threshold), the chosen row per mode, and
    one row per split, mode and area scored at the chosen threshold.
    """
    forbidden = [split for split in datasets if split not in TUNING_SPLITS]
    if forbidden:
        raise ValueError(f"only {TUNING_SPLITS} may be used to tune B1, got {forbidden}")
    if "val" not in datasets:
        raise ValueError("the threshold is chosen on the 'val' split, which is missing")
    results = {
        split: evaluate(dataset, modes, bins, progress) for split, dataset in datasets.items()
    }
    curves = [
        row
        for split, by_mode in results.items()
        for mode, by_area in by_mode.items()
        for row in curve_rows(pool(by_area), split, mode)
    ]
    chosen = {
        mode: best_threshold([r for r in curves if r["split"] == "val" and r["mode"] == mode])
        for mode in modes
    }
    areas = []
    for split, by_mode in results.items():
        for mode, by_area in by_mode.items():
            k = round(chosen[mode]["threshold"] * bins)
            areas += [{"split": split, "mode": mode, **row} for row in area_rows(by_area, k)]
    return {"curves": curves, "chosen": chosen, "areas": areas}


def write_table(rows, path):
    """Save a list of dictionaries as a CSV table, with a header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(
    out_dir: Annotated[
        Path, typer.Option(help="Folder for the tables and the frozen threshold")
    ] = BASELINES_DIR,
    figure: Annotated[Path, typer.Option(help="Where to save the F1 curves")] = FIGURES_DIR
    / "b1_curves.png",
):
    """Run B1 on train and val, freeze the threshold on val, and save the tables and a figure."""
    try:
        from tqdm import tqdm

        def progress(items):
            return tqdm(items, mininterval=10)

    except ModuleNotFoundError:
        progress = iter
    result = baseline({split: PatchDataset(split) for split in TUNING_SPLITS}, progress=progress)
    write_table(result["curves"], out_dir / "b1_curves.csv")
    write_table(result["areas"], out_dir / "b1_areas.csv")
    frozen = {
        mode: {
            "threshold": row["threshold"],
            "chosen_on": "val",
            **{name: row[name] for name in ("precision", "recall", "f1", "iou")},
        }
        for mode, row in result["chosen"].items()
    }
    (out_dir / "b1_threshold.json").write_text(json.dumps(frozen, indent=2) + "\n")
    typer.echo(json.dumps(frozen, indent=2))
    curve_figure(
        result["curves"], {mode: row["threshold"] for mode, row in frozen.items()}, figure
    )
    typer.echo(f"Wrote {out_dir} and {figure}")


if __name__ == "__main__":
    typer.run(main)
