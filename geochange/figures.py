"""Pictures of the data: what a training example looks like, and how rare new buildings are.

Run it from the project root with the conda environment active (it needs the saved change
masks, see `python -m geochange.dataset changes`, and the table from `python -m geochange.survey`):

    python -m geochange.figures

It writes four kinds of PNG into `reports/figures`: three example patches (one with a clearly
visible change, one with only a few new pixels, one with none), a zoom that compares a patch
before and after the 2x enlargement, and a summary of the counts per split. `curve_figure`
draws the F1 curves of the B1 baseline and is called by `python -m geochange.baselines`.

Colours: new buildings are red and ignored pixels (cloud, shadow, padding) are washed blue.
The split colours are the dataviz skill's categorical colours, in fixed order; two of them are
pale on white, so every bar also carries its value as text.
"""

from pathlib import Path
from typing import Annotated

from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import typer

from geochange.config import FIGURES_DIR, PROCESSED_DATA_DIR
from geochange.loader import PatchDataset
from geochange.survey import read_rows, summarise

RED = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # a new building that counts
BLUE = np.array([0.0, 0.0, 1.0], dtype=np.float32)  # the wash over ignored pixels
SPLIT_COLOURS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
UNKNOWN_COLOUR = "#888888"
INK = "#222222"  # text never takes the colour of a series
GRID = "#e6e6e6"
CLEAR_PIXELS = 50  # a "clear" change: at least this many new pixels in the patch (our choice)
SEED = 495  # same number as the split, so the same patches are drawn every time
DPI = 150
MODE_TITLES = {
    "abs": "Plain difference",
    "matched": "Difference after brightness matching",
    "model": "Siamese U-Net",
}
B1_TITLE = "B1, image differencing: F1 against the threshold"
REFERENCE_STYLES = ("--", ":", "-.")  # one per reference line, so lines tell apart without colour
FLOOR_COLOUR = "#6b6b6b"  # the dashed "flag everything" line: a reference, not a series


def overlay(image, change, ignore):
    """Return a picture (rows, columns, 3) of a patch with its masks drawn on top.

    New buildings that count are painted red. Ignored pixels are washed blue (half image,
    half blue) and win over everything: a new building under a cloud is not counted, so it is
    not painted red either. `image` is (3, rows, columns); the input is left unchanged.
    """
    base = np.moveaxis(image, 0, -1).astype(np.float32)
    out = base.copy()
    out[change == 1] = RED
    out[ignore] = 0.5 * base[ignore] + 0.5 * BLUE  # drawn last, so it covers red under a cloud
    return out


def crop_corner(change, size):
    """Return the (row, column) of the corner of a `size` x `size` crop around the new buildings.

    The crop is centred on the middle of the new-building pixels and pushed back inside the
    array when it would stick out; with no new building it is centred on the patch. Raises
    ValueError when the crop is bigger than the patch.
    """
    rows, columns = np.shape(change)
    if size > min(rows, columns):
        raise ValueError(f"The crop size {size} is bigger than the {rows} x {columns} patch.")
    where = np.argwhere(np.asarray(change) == 1)
    centre = where.mean(axis=0).astype(int) if len(where) else np.array([rows // 2, columns // 2])
    top = min(max(int(centre[0]) - size // 2, 0), rows - size)
    left = min(max(int(centre[1]) - size // 2, 0), columns - size)
    return top, left


def zoom(example, top, left, size, scale=1):
    """Return the image, change mask and ignore mask of a `size` x `size` window of an example.

    `top` and `left` count original pixels. For an example enlarged `scale` times the window
    covers the same spot, so it is `size * scale` pixels wide and starts at `top * scale`.
    """
    rows = slice(top * scale, (top + size) * scale)
    columns = slice(left * scale, (left + size) * scale)
    return (
        example["image_b"][:, rows, columns],
        example["change"][rows, columns],
        example["ignore"][rows, columns],
    )


def pick_examples(some, many, seed=SEED):
    """Pick the index of one clear, one small and one empty patch, the same ones for a seed.

    `some` and `many` are the lists from `PatchDataset.flags` for "at least one new pixel" and
    "at least CLEAR_PIXELS new pixels". Raises ValueError, naming the kind, if there is none.
    """
    groups = {
        "clear": [i for i, many_pixels in enumerate(many) if many_pixels],
        "small": [i for i, (any_, lots) in enumerate(zip(some, many)) if any_ and not lots],
        "empty": [i for i, any_ in enumerate(some) if not any_],
    }
    rng = np.random.default_rng(seed)
    picked = {}
    for kind, indices in groups.items():
        if not indices:
            raise ValueError(f"There is no {kind} patch to pick.")
        picked[kind] = int(rng.choice(indices))
    return picked


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor="white")
    return path


def _legend(fig):
    wash = 0.5 * np.array([0.4, 0.4, 0.4]) + 0.5 * BLUE
    fig.legend(
        handles=[
            Patch(color=tuple(RED), label="new building (counted)"),
            Patch(color=tuple(wash), label="ignored: cloud, shadow or padding"),
        ],
        loc="outside lower center",
        ncols=2,
        frameon=False,
        labelcolor=INK,
    )


def _show(ax, picture, title):
    ax.imshow(np.clip(picture, 0, 1), interpolation="nearest")  # nearest: show real pixels
    ax.set_title(title, color=INK, fontsize=11)
    ax.set_axis_off()


def example_figure(example, path):
    """Save the earlier image, the later image and the later image with the masks drawn on it."""
    fig = Figure(figsize=(12, 5.2), layout="constrained")
    axes = fig.subplots(1, 3)
    marked = overlay(example["image_b"], example["change"], example["ignore"])
    _show(axes[0], np.moveaxis(example["image_a"], 0, -1), f"Earlier: {example['earlier']}")
    _show(axes[1], np.moveaxis(example["image_b"], 0, -1), f"Later: {example['later']}")
    _show(axes[2], marked, "Later, with the masks drawn on it")
    counted = int(((example["change"] == 1) & ~example["ignore"]).sum())
    ignored = example["ignore"].mean()
    fig.suptitle(
        f"{example['area']}, patch at row {example['row']}, column {example['column']}: "
        f"{counted:,} new-building pixels, {ignored:.1%} of the patch ignored",
        color=INK,
        fontsize=12,
    )
    _legend(fig)
    return _save(fig, path)


def enlargement_figure(plain, big, path, size=32):
    """Save a zoom on the same spot before and after enlarging, in original pixels and enlarged.

    `plain` and `big` are the same example from a factor-1 and a factor-n `PatchDataset`. The
    crop is `size` original pixels wide, centred on the new buildings, and both versions are
    drawn pixel by pixel so the smoothing of the enlargement can be seen.
    """
    factor = big["image_b"].shape[-1] // plain["image_b"].shape[-1]
    top, left = crop_corner(plain["change"], size)
    fig = Figure(figsize=(9, 9.6), layout="constrained")
    axes = fig.subplots(2, 2)
    for column, (example, scale, name) in enumerate(
        [(plain, 1, "original pixels"), (big, factor, f"enlarged {factor}x")]
    ):
        image, change, ignore = zoom(example, top, left, size, scale)
        _show(axes[0, column], np.moveaxis(image, 0, -1), f"Later image, {name}")
        _show(axes[1, column], overlay(image, change, ignore), f"With the masks, {name}")
    fig.suptitle(
        f"{plain['area']}, {plain['later']}: the same {size} x {size} pixels before and after",
        color=INK,
        fontsize=12,
    )
    _legend(fig)
    return _save(fig, path)


def _style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=INK, length=0)


def survey_figure(rows, path):
    """Save two bar charts: how many patches hold a new building, and how rare the pixels are."""
    thresholds = sorted(int(n.rsplit("_", 1)[1]) for n in rows[0] if n.startswith("patches_ge_"))
    summary = summarise(rows, thresholds)
    splits = list(summary)
    fig = Figure(figsize=(12, 5.2), layout="constrained")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [3, 2]})

    width = 0.26
    for number, split in enumerate(splits):
        colour = SPLIT_COLOURS.get(split, UNKNOWN_COLOUR)
        shares = [summary[split][f"share_ge_{k}"] for k in thresholds]
        x = np.arange(len(thresholds)) + (number - (len(splits) - 1) / 2) * width
        bars = left.bar(x, shares, width * 0.92, color=colour, edgecolor="white", label=split)
        left.bar_label(bars, labels=[f"{s:.0%}" for s in shares], padding=3, color=INK, fontsize=9)
    left.set_xticks(np.arange(len(thresholds)), [f"at least {k} px" for k in thresholds])
    left.set_ylim(0, 1.0)
    left.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    left.set_title("Patches that hold new buildings", color=INK, fontsize=11)
    left.set_xlabel("new-building pixels in the patch", color=INK)
    left.legend(title="split", frameon=False, labelcolor=INK)
    _style(left)

    shares = [summary[split]["positive_share"] for split in splits]
    colours = [SPLIT_COLOURS.get(split, UNKNOWN_COLOUR) for split in splits]
    bars = right.bar(splits, shares, 0.5, color=colours, edgecolor="white")
    right.bar_label(bars, labels=[f"{s:.2%}" for s in shares], padding=3, color=INK, fontsize=9)
    right.set_ylim(0, max(shares) * 1.2)
    right.yaxis.set_major_formatter(lambda value, _: f"{value:.2%}")
    right.set_title("Pixels that are new buildings", color=INK, fontsize=11)
    right.set_xlabel("share of the pixels that are not ignored", color=INK)
    _style(right)

    fig.suptitle("How rare are new buildings?", color=INK, fontsize=12)
    return _save(fig, path)


def curve_figure(curves, chosen, path, title=B1_TITLE):
    """Save F1 against the threshold, one panel per way of measuring the change.

    `curves` are the rows of `baselines.baseline` (split, mode, threshold, tp, fp, fn, f1, ...)
    and `chosen` maps each mode to the threshold frozen on val, which is marked on the val
    curve. The dashed line is the F1 of flagging every pixel as new, the floor that any method
    has to beat. The x axis stops where no pixel of any split scores higher. `title` heads the
    whole figure; it says B1 unless the caller (the B3 report, say) gives another.
    """
    modes = list(dict.fromkeys(row["mode"] for row in curves))
    splits = list(dict.fromkeys(row["split"] for row in curves))
    fig = Figure(figsize=(6.2 * len(modes), 4.8), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(modes), sharey=True))
    top = 1.2 * max(row["f1"] for row in curves)  # the same height for every panel, with room
    for ax, mode in zip(axes, modes):
        mine = [row for row in curves if row["mode"] == mode]
        step = mine[1]["threshold"] - mine[0]["threshold"]  # the width of one score bin
        right = max(row["threshold"] for row in mine if row["tp"] + row["fp"] > 0) + step
        for split in splits:
            rows = [row for row in mine if row["split"] == split]
            colour = SPLIT_COLOURS.get(split, UNKNOWN_COLOUR)
            ax.plot(
                [row["threshold"] for row in rows],
                [row["f1"] for row in rows],
                color=colour,
                linewidth=2,
                label=split,
            )
        val = [row for row in mine if row["split"] == "val"]
        floor = val[0]["f1"]  # threshold 0 flags every pixel
        ax.axhline(
            floor, color=FLOOR_COLOUR, linewidth=1.2, linestyle="--", label="flag everything"
        )
        best = min(val, key=lambda row: abs(row["threshold"] - chosen[mode]))
        ax.plot(
            best["threshold"],
            best["f1"],
            marker="o",
            markersize=9,
            color=SPLIT_COLOURS["val"],
            markeredgecolor="white",
            markeredgewidth=1.5,
            linestyle="none",
        )
        ax.annotate(
            f"val best: threshold {best['threshold']:.3f}, F1 {best['f1']:.3f}",
            xy=(best["threshold"], best["f1"]),
            xytext=(12, 12),
            textcoords="offset points",
            color=INK,
            fontsize=9,
        )
        ax.set_xlim(0, right)
        ax.set_ylim(0, top)
        ax.set_title(MODE_TITLES.get(mode, mode), color=INK, fontsize=11)
        ax.set_xlabel("threshold on the change score", color=INK)
        _style(ax)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("F1 on new-building pixels", color=INK)
    axes[0].legend(title="split", frameon=False, labelcolor=INK, loc="center right")
    fig.suptitle(title, color=INK, fontsize=12)
    return _save(fig, path)


def training_figure(history, path, references=None, title="Training: loss and validation F1"):
    """Save two panels, epoch by epoch: the training loss, and the F1 on the validation areas.

    `history` is the rows of a training run's `history.csv` (at least `epoch`, `train_loss` and
    `val_f1`). The best epoch, the one whose checkpoint is kept as `best.pt`, is marked on the F1
    panel; when two epochs tie the first wins, as it does when the checkpoint is kept.
    `references` maps a label to a validation F1 (the B1 baselines, say) and is drawn as dashed
    lines: the scores the model has to beat. The best epoch is named in the F1 panel's title and
    the legend sits below the panels, so neither can cover the lines.
    """
    if not history:
        raise ValueError("history is empty: there is nothing to draw")
    references = references or {}
    epochs = [row["epoch"] for row in history]
    scores = [row["val_f1"] for row in history]
    fig = Figure(figsize=(11, 4.6), layout="constrained")
    loss_ax, f1_ax = fig.subplots(1, 2)

    loss_ax.plot(
        epochs,
        [row["train_loss"] for row in history],
        color=SPLIT_COLOURS["train"],
        linewidth=2,
        marker="o",
        markersize=4,
    )
    loss_ax.set_ylim(bottom=0)
    loss_ax.set_title("Training loss (focal + Dice)", color=INK, fontsize=11)

    f1_ax.plot(
        epochs,
        scores,
        color=SPLIT_COLOURS["val"],
        linewidth=2,
        marker="o",
        markersize=4,
        label="Siamese U-Net, validation",
    )
    for style, (label, value) in zip(REFERENCE_STYLES, references.items()):
        f1_ax.axhline(
            value,
            color=FLOOR_COLOUR,
            linewidth=1.2,
            linestyle=style,
            label=f"{label}: {value:.3f}",
        )
    best = max(history, key=lambda row: row["val_f1"])  # the first of any tie
    f1_ax.plot(
        best["epoch"],
        best["val_f1"],
        marker="o",
        markersize=9,
        color=SPLIT_COLOURS["val"],
        markeredgecolor="white",
        markeredgewidth=1.5,
        linestyle="none",
    )
    highest = max([*scores, *references.values()])
    f1_ax.set_ylim(0, 1.2 * highest if highest > 0 else 1.0)
    f1_ax.set_title(
        f"F1 on the validation areas (best: epoch {best['epoch']}, F1 {best['val_f1']:.3f})",
        color=INK,
        fontsize=11,
    )
    if references:  # one series needs no legend; below the panels it cannot hide the lines
        handles, labels = f1_ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside lower center",
            ncols=len(labels),
            frameon=False,
            labelcolor=INK,
        )

    for ax in (loss_ax, f1_ax):
        ax.set_xlabel("epoch", color=INK)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _style(ax)
    fig.suptitle(title, color=INK, fontsize=12)
    return _save(fig, path)


def main(
    out_dir: Annotated[Path, typer.Option(help="Folder for the PNG files")] = FIGURES_DIR,
    stats: Annotated[
        Path, typer.Option(help="Table written by geochange.survey")
    ] = PROCESSED_DATA_DIR / "sn7_pair_stats.csv",
    split: Annotated[str, typer.Option(help="Split the example patches come from")] = "train",
):
    """Write the example patches, the enlargement zoom and the survey chart."""
    typer.echo(f"Wrote {survey_figure(read_rows(stats), out_dir / 'survey.png')}")
    plain, big = PatchDataset(split), PatchDataset(split, factor=2)
    picked = pick_examples(plain.flags(1), plain.flags(CLEAR_PIXELS))
    for kind, index in picked.items():
        typer.echo(f"Wrote {example_figure(plain[index], out_dir / f'example_{kind}.png')}")
    clear = picked["clear"]
    typer.echo(
        f"Wrote {enlargement_figure(plain[clear], big[clear], out_dir / 'enlargement.png')}"
    )


if __name__ == "__main__":
    typer.run(main)
