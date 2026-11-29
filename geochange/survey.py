"""Numbers that describe the data a model will see: how rare are new buildings?

`pair_statistics` makes one row of counts per pair of dates, from the saved change masks and
the cloud masks alone (no image is read), and `summarise` adds the rows up per split.

A pixel is "positive" when a new building stands on it and it is not ignored. A patch is
counted as positive for a threshold k when it holds at least k positive pixels. One new pixel
is enough to count as a change at k = 1, so the share of patches with a clearly visible change
is read at larger k.

Run it from the project root with the conda environment active:

    python -m geochange.survey
"""

import csv
from pathlib import Path
import statistics
from typing import Annotated

import typer

from geochange.config import PROCESSED_DATA_DIR
from geochange.loader import PatchDataset, month_name
from geochange.pairs import SPLITS
from geochange.patches import cut_patch, patch_corners

THRESHOLDS = (1, 10, 50)  # our choice: a lone pixel, a small building, a few buildings
TEXT_COLUMNS = ("split", "area", "earlier", "later")  # every other column is a count


def pair_statistics(dataset, thresholds=THRESHOLDS):
    """Return one dictionary of counts per pair of a `PatchDataset`, in the order of its pairs."""
    corners = patch_corners(dataset.tile, dataset.patch)
    rows = []
    for pair, (area, earlier, later) in enumerate(dataset.pairs):
        change, ignore = dataset.masks(pair)
        positive = (change == 1) & ~ignore
        per_patch = [int(cut_patch(positive, r, c, dataset.patch).sum()) for r, c in corners]
        row = {
            "split": dataset.split,
            "area": area,
            "earlier": month_name(earlier),
            "later": month_name(later),
            "change_px": int((change == 1).sum()),
            "positive_px": int(positive.sum()),
            "ignored_px": int(ignore.sum()),
            "valid_px": int((~ignore).sum()),
            "patches": len(corners),
        }
        for k in thresholds:
            row[f"patches_ge_{k}"] = sum(count >= k for count in per_patch)
        rows.append(row)
    return rows


def summarise(rows, thresholds=THRESHOLDS):
    """Add up the rows of `pair_statistics` into one dictionary of numbers per split."""
    summary = {}
    for split in dict.fromkeys(row["split"] for row in rows):  # splits in order of appearance
        mine = [row for row in rows if row["split"] == split]
        positive = sum(row["positive_px"] for row in mine)
        valid = sum(row["valid_px"] for row in mine)
        ignored = sum(row["ignored_px"] for row in mine)
        patches = sum(row["patches"] for row in mine)
        summary[split] = {
            "pairs": len(mine),
            "patches": patches,
            "positive_px": positive,
            "positive_share": positive / valid,
            "ignored_share": ignored / (valid + ignored),
            "median_positive_px": statistics.median(row["positive_px"] for row in mine),
        }
        for k in thresholds:
            summary[split][f"share_ge_{k}"] = sum(row[f"patches_ge_{k}"] for row in mine) / patches
    return summary


def write_rows(rows, path):
    """Save the rows of `pair_statistics` as a CSV table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    """Read a table saved by `write_rows` back into rows: names stay text, counts become ints."""
    with open(path, newline="", encoding="utf-8") as fh:
        return [
            {name: value if name in TEXT_COLUMNS else int(value) for name, value in row.items()}
            for row in csv.DictReader(fh)
        ]


def main(
    out: Annotated[
        Path, typer.Option(help="Where to write the table, one row per pair")
    ] = PROCESSED_DATA_DIR / "sn7_pair_stats.csv",
):
    """Count new-building pixels and positive patches in every split, and save the table."""
    rows = []
    for split in SPLITS:
        rows += pair_statistics(PatchDataset(split))
    write_rows(rows, out)
    for split, numbers in summarise(rows).items():
        typer.echo(f"\n{split}")
        for name, value in numbers.items():
            typer.echo(
                f"  {name:20s} {value:,.4f}"
                if isinstance(value, float)
                else f"  {name:20s} {value:,}"
            )
    typer.echo(f"\nWrote {out}")


if __name__ == "__main__":
    typer.run(main)
