"""Commands that build the SpaceNet 7 data tables and unpack the images.

Run them from the project root with the conda environment active, in this order:

    python -m geochange.dataset summary   # one row per area: is it usable? (a few minutes)
    python -m geochange.dataset months    # which months of each usable area are valid?
    python -m geochange.dataset split     # train / validation / test split of the areas
    python -m geochange.dataset unpack    # pull images and cloud masks out of the archive
    python -m geochange.dataset changes   # draw and save the change mask of every pair (minutes)
    python -m geochange.dataset inspect <area folder>   # a text report on ONE area

Where things live (see config.py): the original archive in data/raw, unpacked labels and
images in data/interim, and the small result tables in data/processed.
"""

import csv
import os
from pathlib import Path
import shutil
import statistics
import tarfile
import time
from typing import Annotated

from loguru import logger
import typer

from geochange.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from geochange.labels import (
    MONTH_RE,
    TILE_PIXELS,
    VANISH_SHARE,
    analyse,
    describe_area,
    find_areas,
    frame_validity,
    load_frames,
    month_key,
)
from geochange.loader import CHANGES_DIR, build_change_masks
from geochange.loader import LABELS_DIR as PAIR_LABELS_DIR
from geochange.pairs import SPLITS, pairs_for_split
from geochange.splits import DEFAULT_SEED, assign_splits, tile_xy

LABELS_DIR = INTERIM_DATA_DIR / "labels"
IMAGES_DIR = INTERIM_DATA_DIR / "images"
ARCHIVE = RAW_DATA_DIR / "SN7_buildings_train.tar.gz"
SUMMARY_CSV = PROCESSED_DATA_DIR / "sn7_summary.csv"
MONTHS_CSV = PROCESSED_DATA_DIR / "sn7_valid_months.csv"
SPLIT_CSV = PROCESSED_DATA_DIR / "sn7_split.csv"

app = typer.Typer(help="Build the SpaceNet 7 data tables and unpack the images.")

# Options shared by several commands
RootOpt = Annotated[Path, typer.Option(help="Folder that contains the extracted areas")]
SummaryOpt = Annotated[Path, typer.Option("--summary", help="Table written by `summary`")]
GapsOpt = Annotated[
    list[int] | None, typer.Option("--gaps", help="Month gaps; repeat the option.")
]


# ---------------------------------------------------------------- shared helpers
def usable_rows(summary_csv):
    """Rows of the summary table for the areas marked usable."""
    with open(summary_csv, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["usable"] == "yes"]
    if not rows:
        raise typer.BadParameter(f"No usable areas found in {summary_csv}. Run `summary` first.")
    return rows


def load_valid_months(months_csv):
    """Read the valid-months table into {area: {"2018_01", ...}} (valid months only)."""
    valid = {}
    with open(months_csv, newline="") as fh:
        for rec in csv.DictReader(fh):
            if rec["valid"] == "1":
                valid.setdefault(rec["area"], set()).add(rec["month"])
    return valid


# ---------------------------------------------------------------- inspect (one area)
@app.command("inspect")
def inspect_area(
    area: Annotated[Path, typer.Argument(help="Path to one area folder")],
    gaps: GapsOpt = None,
):
    """Print a text report on ONE area: label flicker, dropout frames, new buildings."""
    try:
        describe_area(str(area), gaps or [1, 3, 6], echo=typer.echo)
    except FileNotFoundError as err:
        typer.echo(str(err), err=True)
        raise typer.Exit(1)


# ---------------------------------------------------------------- summary (all areas)
@app.command()
def summary(
    root: RootOpt = LABELS_DIR,
    gaps: GapsOpt = None,
    tol: Annotated[
        float, typer.Option(help="Dropout share that invalidates a frame")
    ] = VANISH_SHARE,
    min_valid_frames: Annotated[int, typer.Option(help="Valid frames an area needs")] = 12,
    min_pairs: Annotated[int, typer.Option(help="Valid pairs needed at the first gap")] = 8,
    min_px: Annotated[
        int, typer.Option(help="Median positive pixels needed at the first gap")
    ] = 100,
    csv_path: Annotated[
        Path, typer.Option("--csv", help="Where to write the table")
    ] = SUMMARY_CSV,
):
    """Summarise ALL areas: dropout frames, usable pairs, positive pixels, usable yes/no."""
    gaps = gaps or [3, 6]
    areas = find_areas(root)
    if not areas:
        raise typer.BadParameter(f"No folders containing labels_match_pix under {root}.")
    logger.info(f"Found {len(areas)} areas under {root}. Analysing (a few minutes)...")

    rows = []
    for a in areas:
        r = analyse(a, gaps, tol)
        if r:
            rows.append(r)
            typer.echo(f"  done {r['area']}")

    g0 = gaps[0]
    for r in rows:
        reasons = []
        if r["valid_frames"] < min_valid_frames:
            reasons.append("few valid frames")
        if r[f"pairs_g{g0}"] < min_pairs:
            reasons.append("few valid pairs")
        if r[f"px_g{g0}"] < min_px:
            reasons.append("few positive pixels")
        r["usable"] = "yes" if not reasons else "no: " + ", ".join(reasons)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    short = ["area", "frames", "valid_frames", "footprint_px", "flicker_pct", "distinct_new"]
    for g in gaps:
        short += [f"pairs_g{g}", f"new_g{g}", f"px_g{g}"]
    short += ["usable"]
    typer.echo("\n" + " | ".join(short))
    for r in rows:
        typer.echo(" | ".join(str(r[c]) for c in short))

    usable = [r for r in rows if r["usable"] == "yes"]
    typer.echo(
        f"\nAreas analysed: {len(rows)}   usable: {len(usable)}   excluded: {len(rows) - len(usable)}"
    )
    all_frames = sum(r["frames"] for r in rows)
    bad_frames = sum(r["frames"] - r["valid_frames"] for r in rows)
    with_invalid = sum(1 for r in rows if r["valid_frames"] < r["frames"])
    typer.echo(
        f"Areas with at least one invalid frame: {with_invalid} of {len(rows)}; "
        f"invalid frames overall: {bad_frames} of {all_frames} ({100 * bad_frames / all_frames:.1f}%)"
    )
    if usable:
        for g in gaps:
            px = [r[f"px_g{g}"] for r in usable]
            q = (
                statistics.quantiles(px, n=4)
                if len(px) >= 4
                else [min(px), statistics.median(px), max(px)]
            )
            typer.echo(
                f"Gap {g}: valid pairs {sum(r[f'pairs_g{g}'] for r in usable)}; positive pixels per "
                f"tile, usable-area median {statistics.median(px):.0f} (quartiles {q[0]:.0f} to "
                f"{q[-1]:.0f}); share of tile {100 * statistics.median(px) / TILE_PIXELS:.3f}%"
            )
        typer.echo(
            f"Distinct new buildings across usable areas: {sum(r['distinct_new'] for r in usable)}"
        )
    logger.success(f"Wrote {csv_path}")


# ---------------------------------------------------------------- months
@app.command()
def months(
    root: RootOpt = LABELS_DIR,
    summary_csv: SummaryOpt = SUMMARY_CSV,
    out: Annotated[Path, typer.Option(help="Where to write the valid-months table")] = MONTHS_CSV,
    tol: Annotated[
        float, typer.Option(help="Dropout share that invalidates a month")
    ] = VANISH_SHARE,
):
    """Mark every month of every usable area as valid (1) or not (0)."""
    rows = usable_rows(summary_csv)
    paths = {os.path.basename(p): p for p in find_areas(root)}
    records, mismatches = [], 0
    logger.info(f"Marking valid months for {len(rows)} usable areas...")
    for r in rows:
        area = r["area"]
        if area not in paths:
            raise typer.BadParameter(f"Area folder not found under {root}: {area}")
        frames, _ = load_frames(paths[area])
        valid = frame_validity(frames, tol)
        if sum(valid) != int(r["valid_frames"]):
            mismatches += 1
            logger.warning(
                f"{area}: {sum(valid)} valid here but {r['valid_frames']} in the summary"
            )
        for ((year, month), buildings), v in zip(frames, valid):
            records.append([area, month_key(year, month), int(v), len(buildings)])
        typer.echo(f"  {area}: {sum(valid)} valid of {len(frames)} months")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["area", "month", "valid", "labelled_buildings"])
        writer.writerows(records)
    good = sum(rec[2] for rec in records)
    typer.echo(
        f"\n{good} valid months of {len(records)} ({100 * good / len(records):.1f}%) across {len(rows)} areas."
    )
    typer.echo(
        "Check against the summary: "
        + ("all areas match." if not mismatches else f"{mismatches} area(s) differ.")
    )
    logger.success(f"Wrote {out}")


# ---------------------------------------------------------------- split
@app.command()
def split(
    summary_csv: SummaryOpt = SUMMARY_CSV,
    out: Annotated[Path, typer.Option(help="Where to write the split table")] = SPLIT_CSV,
    seed: Annotated[
        int, typer.Option(help="Fixed seed so the split never changes")
    ] = DEFAULT_SEED,
    near: Annotated[int, typer.Option(help="Tile numbers this close make areas neighbours")] = 2,
    val_frac: Annotated[float, typer.Option(help="Share of areas for validation")] = 0.15,
    test_frac: Annotated[float, typer.Option(help="Share of areas for testing")] = 0.15,
):
    """Split the usable areas into train / val / test, keeping neighbours together."""
    rows = usable_rows(summary_csv)
    by_area = {r["area"]: r for r in rows}
    xy = {area: tile_xy(area) for area in by_area}
    split_of, group_of, groups = assign_splits(xy, seed, near, val_frac, test_frac)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["area", "tile_x", "tile_y", "group", "split", "valid_frames", "pairs_g3", "px_g3"]
        )
        for area in sorted(by_area, key=lambda k: (split_of[k], k)):
            r = by_area[area]
            writer.writerow(
                [
                    area,
                    xy[area][0],
                    xy[area][1],
                    group_of[area],
                    split_of[area],
                    r["valid_frames"],
                    r.get("pairs_g3", ""),
                    r.get("px_g3", ""),
                ]
            )

    typer.echo(
        f"{len(rows)} usable areas -> {len(groups)} groups of neighbours (tile numbers within {near}), seed {seed}"
    )
    for g in groups:
        if len(g) > 1:
            typer.echo(
                f"  kept together in '{split_of[g[0]]}': "
                + ", ".join(f"{xy[x][0]}_{xy[x][1]}" for x in g)
            )
    typer.echo(
        f"\n{'split':<6} {'areas':>5} {'valid months':>12} {'valid pairs(3m)':>15} {'median new px (3m)':>19}"
    )
    for name in ("train", "val", "test"):
        members = [r for r in rows if split_of[r["area"]] == name]
        valid_months = sum(int(r["valid_frames"]) for r in members)
        pairs = sum(int(r["pairs_g3"]) for r in members)
        med = statistics.median(int(r["px_g3"]) for r in members)
        typer.echo(f"{name:<6} {len(members):>5} {valid_months:>12} {pairs:>15} {med:>19.0f}")
    logger.success(f"Wrote {out}")


# ---------------------------------------------------------------- unpack
def unpack_archive(archive, out_dir, wanted, valid_months=None, report_every=15.0):
    """Read the .tar.gz once and save only what we need.

    Saves the images of the valid months (all months if `valid_months` is None) and every
    cloud-mask file (UDM_masks) of the areas in `wanted`. Skips everything else. Files that
    are already there with the right size are skipped, so an interrupted run can be repeated.

    Returns a dict: wrote, skipped, nbytes, seen ({area: {months with an image}}), damaged
    (None, or the error if the archive ended early). Spotting a cut-off archive is best
    effort: Python's tarfile can miss a cut that falls between two small files. That is why
    the caller also compares the images found with the images expected.
    """
    archive, out_dir = Path(archive), Path(out_dir)
    total = archive.stat().st_size
    started = last = time.time()
    wrote = skipped = nbytes = 0
    seen = {}
    damaged = None
    with open(archive, "rb") as raw:
        try:
            with tarfile.open(fileobj=raw, mode="r|gz") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    parts = member.name.split("/")
                    idx = next((i for i, p in enumerate(parts) if p in wanted), None)
                    if idx is None or len(parts) < idx + 3:
                        continue
                    area, sub, fname = parts[idx], parts[idx + 1], parts[-1]
                    if sub not in ("images", "UDM_masks"):
                        continue
                    match = MONTH_RE.search(fname)
                    if not match:
                        continue
                    month = f"{match.group(1)}_{match.group(2)}"
                    if (
                        sub == "images"
                        and valid_months is not None
                        and month not in valid_months.get(area, ())
                    ):
                        continue
                    dest = out_dir / area / sub / fname
                    if dest.exists() and dest.stat().st_size == member.size:
                        skipped += 1
                    else:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        tmp = dest.with_name(dest.name + ".part")
                        with tf.extractfile(member) as src, open(tmp, "wb") as dst:
                            shutil.copyfileobj(src, dst, 1024 * 1024)
                        tmp.replace(dest)
                        wrote += 1
                        nbytes += member.size
                    if sub == "images":
                        seen.setdefault(area, set()).add(month)
                    now = time.time()
                    if now - last >= report_every:
                        last = now
                        logger.info(
                            f"{100 * raw.tell() / total:5.1f}% of the archive read | {wrote} files saved "
                            f"({nbytes / 1e9:.2f} GB), {skipped} already there | {(now - started) / 60:.1f} min"
                        )
        except (EOFError, tarfile.ReadError, OSError) as err:
            damaged = err
    return {"wrote": wrote, "skipped": skipped, "nbytes": nbytes, "seen": seen, "damaged": damaged}


@app.command()
def unpack(
    archive: Annotated[Path, typer.Option(help="The big SpaceNet 7 .tar.gz")] = ARCHIVE,
    out: Annotated[Path, typer.Option(help="Where the images and cloud masks go")] = IMAGES_DIR,
    summary_csv: SummaryOpt = SUMMARY_CSV,
    months_csv: Annotated[
        Path, typer.Option("--months", help="Table written by `months`")
    ] = MONTHS_CSV,
    all_months: Annotated[
        bool, typer.Option(help="Also extract images of invalid months")
    ] = False,
    min_free_gb: Annotated[float, typer.Option(help="Free disk space needed, in GB")] = 8.0,
    force: Annotated[
        bool, typer.Option(help="Continue even if free space looks too small")
    ] = False,
):
    """Extract images (valid months) and all cloud masks of the usable areas."""
    wanted = {r["area"] for r in usable_rows(summary_csv)}
    valid_months = None
    if not all_months:
        if not months_csv.exists():
            raise typer.BadParameter(
                f"{months_csv} not found. Run `months` first (or use --all-months)."
            )
        valid_months = load_valid_months(months_csv)

    out.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out).free / 1e9
    logger.info(
        f"Free disk space where the images will go: {free_gb:.1f} GB (we need about {min_free_gb:.0f} GB)"
    )
    if free_gb < min_free_gb and not force:
        raise typer.BadParameter(
            "Not enough free space. Free some up, choose another --out, or add --force."
        )

    logger.info(
        f"Reading {archive.name} ({archive.stat().st_size / 1e9:.1f} GB) from start to end. "
        "This takes a while; Ctrl+C stops it and you can run it again."
    )
    started = time.time()
    result = unpack_archive(archive, out, wanted, valid_months)
    if result["damaged"]:
        logger.warning(
            f"The archive stopped early or is damaged ({result['damaged']}). Download it again if it was cut off."
        )
    logger.info(
        f"Saved {result['wrote']} new files ({result['nbytes'] / 1e9:.2f} GB), skipped "
        f"{result['skipped']} already there, in {(time.time() - started) / 60:.1f} min."
    )

    if valid_months is not None:
        seen = result["seen"]
        missing = {
            a: sorted(valid_months[a] - seen.get(a, set()))
            for a in sorted(wanted)
            if a in valid_months
        }
        missing = {a: ms for a, ms in missing.items() if ms}
        expected = sum(len(valid_months[a]) for a in wanted if a in valid_months)
        found = sum(len(seen.get(a, ())) for a in wanted)
        typer.echo(f"Images for valid months: {found} found of {expected} expected.")
        shown = list(missing.items())[:15]
        for a, ms in shown:
            more = f" (+{len(ms) - 4} more)" if len(ms) > 4 else ""
            typer.echo(f"  {a}: {len(ms)} month(s) missing, e.g. {', '.join(ms[:4])}{more}")
        if len(missing) > len(shown):
            typer.echo(f"  ... and {len(missing) - len(shown)} more areas with missing months")
        if not missing and not result["damaged"]:
            logger.success("Everything expected is there.")
    logger.info(f"Images are in {out}")


# ---------------------------------------------------------------- changes
@app.command()
def changes(
    images_dir: Annotated[Path, typer.Option(help="Folder with the unpacked images")] = IMAGES_DIR,
    labels_dir: Annotated[
        Path, typer.Option(help="Folder with one folder of labels per area")
    ] = PAIR_LABELS_DIR,
    out: Annotated[Path, typer.Option(help="Where to save the change masks")] = CHANGES_DIR,
):
    """Draw and save the change mask of every pair of every split.

    Masks that already exist are skipped, so an interrupted run can be started again.
    """
    pairs = [pair for name in SPLITS for pair in pairs_for_split(name, MONTHS_CSV, SPLIT_CSV)]
    logger.info(f"Drawing change masks for {len(pairs)} pairs...")
    drawn = 0
    for area in sorted({area for area, _, _ in pairs}):
        mine = [pair for pair in pairs if pair[0] == area]
        count = build_change_masks(mine, images_dir, labels_dir, out)
        drawn += count
        typer.echo(f"  {area}: {count} drawn, {len(mine) - count} already there")
    typer.echo(f"\n{drawn} change masks drawn, {len(pairs) - drawn} were already there.")
    logger.success(f"Change masks are in {out}")


if __name__ == "__main__":
    app()
