"""The report of a run: tables, a frozen threshold and figures from a finished (or part-finished) run.

Training (`geochange.modeling.train`) writes checkpoints and a `history.csv`. This module turns
them into what goes in the report, with the same layout as B1's (`geochange.baselines`). The
files start with the name of the run (`b3` for B3, `h1_e60` for a run called that, and so on):

- `b3_curves.csv`: the F1 curve of the model, one row per threshold (mode "model");
- `b3_areas.csv`: every area scored on its own at the frozen threshold;
- `b3_threshold.json`: the threshold frozen on the val areas, with the scores it gives, the epoch
  and the checkpoint it belongs to (the final test scoring will use exactly this threshold);
- `b3_curves.png`: the F1 curve against the threshold, like B1's figure;
- `b3_training.png`: the training loss and the validation F1 epoch by epoch, with the F1 of the
  two B1 baselines drawn as dashed lines to beat.

The model is run again here on the val areas (and on the train areas too with `--with-train`)
rather than trusted from the history, so the curve is complete. As a check, the F1 found here is
compared with the one recorded during training for the same checkpoint: they should agree to
within a few thousandths. If they do not, the data or the enlargement factor is probably not the
one the run used.

Only the train and val areas can be scored here; the test areas are refused. Run it from the
project root, after downloading the whole `models/<name>` folder from where it was trained:

    python -m geochange.modeling.report --name h1_e60 --title "Hybrid CNN-Transformer"

It reads `models/<name>` and writes `reports/<name>`; without `--name` it means B3.

Scoring the val areas (3,584 patches) on a computer without a GPU takes a few minutes.
"""

import csv
import json
from pathlib import Path
from typing import Annotated

import torch
import typer

from geochange.baselines import BASELINES_DIR, BINS, TUNING_SPLITS, area_rows, write_table
from geochange.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from geochange.figures import curve_figure, training_figure
from geochange.loader import CHANGES_DIR, EXPECTED_MASK_FILES, IMAGES_DIR, PatchDataset
from geochange.modeling.train import load_checkpoint, score_model

B3_NAME = "b3"
B3_TITLE = "B3, Siamese U-Net"
REFERENCE_LABELS = {"abs": "B1 plain difference", "matched": "B1 matched difference"}
AGREEMENT_TOLERANCE = 0.005  # our choice: a few thousandths of F1 cover CPU against GPU rounding


def read_history(path):
    """Read a run's `history.csv`: one dictionary per epoch, `epoch` a whole number, the rest decimals."""
    with open(path, newline="", encoding="utf-8") as fh:
        return [
            {name: int(value) if name == "epoch" else float(value) for name, value in row.items()}
            for row in csv.DictReader(fh)
        ]


def read_references(path):
    """The val F1 of the B1 baselines, by label, from B1's frozen-threshold file.

    Returns an empty dictionary when the file does not exist (B1 has not been run here).
    """
    path = Path(path)
    if not path.is_file():
        return {}
    frozen = json.loads(path.read_text())
    return {
        label: frozen[mode]["f1"] for mode, label in REFERENCE_LABELS.items() if mode in frozen
    }


def matches_training(recomputed, recorded, tolerance=AGREEMENT_TOLERANCE):
    """Whether the F1 found by the report is the one training recorded, give or take `tolerance`."""
    return abs(recomputed - recorded) <= tolerance


def make_report(
    checkpoint,
    history,
    datasets,
    out_dir,
    figures_dir,
    *,
    references=None,
    name=B3_NAME,
    title=B3_TITLE,
    batch_size=8,
    workers=0,
    device="cpu",
    progress=iter,
):
    """Score `checkpoint` on `datasets`, freeze the threshold on val, and write the report.

    `datasets` maps "train" and/or "val" to a dataset; "val" is required, because the threshold
    is chosen there and only there. `history` is the list from `read_history`. `references` maps
    a label to a val F1 to draw in the training figure. The number of bins is the one the run was
    trained with, so a threshold means the same thing everywhere.

    `name` starts the name of every file written (`<name>_curves.csv` and so on) and `title`
    heads the two figures, so any run can be reported, not only B3.

    Returns {"frozen": what was written to `<name>_threshold.json`, "recorded_f1": the val F1
    that training recorded for this checkpoint, "agrees": whether the F1 found here matches it}.
    """
    if not history:
        raise ValueError("the history is empty: there is nothing to report on")
    forbidden = [split for split in datasets if split not in TUNING_SPLITS]
    if forbidden:
        raise ValueError(f"only {TUNING_SPLITS} may be scored here, got {forbidden}")
    if "val" not in datasets:
        raise ValueError("the threshold is chosen on the 'val' split, which is missing")

    model, info = load_checkpoint(checkpoint, device)
    bins = info["settings"].get("bins", BINS)
    curves, by_area, best = [], {}, None
    for split, dataset in datasets.items():
        result = score_model(
            model,
            dataset,
            batch_size=batch_size,
            workers=workers,
            device=device,
            bins=bins,
            progress=progress,
        )
        curves += result["curve"]
        by_area[split] = result["by_area"]
        if split == "val":
            best = result["best"]

    k = round(best["threshold"] * bins)
    areas = [
        {"split": split, "mode": "model", **row}
        for split, scored in by_area.items()
        for row in area_rows(scored, k)
    ]
    frozen = {
        "model": {
            "threshold": float(best["threshold"]),
            "chosen_on": "val",
            **{name: float(best[name]) for name in ("precision", "recall", "f1", "iou")},
            "epoch": info["epoch"],
            "checkpoint": Path(checkpoint).name,
        }
    }

    out_dir, figures_dir = Path(out_dir), Path(figures_dir)
    write_table(curves, out_dir / f"{name}_curves.csv")
    write_table(areas, out_dir / f"{name}_areas.csv")
    (out_dir / f"{name}_threshold.json").write_text(json.dumps(frozen, indent=2) + "\n")
    curve_figure(
        curves,
        {"model": frozen["model"]["threshold"]},
        figures_dir / f"{name}_curves.png",
        title=f"{title}: F1 against the threshold",
    )
    training_figure(
        history,
        figures_dir / f"{name}_training.png",
        references=references,
        title=f"{title}: training",
    )
    return {
        "frozen": frozen,
        "recorded_f1": info["val_f1"],
        "agrees": matches_training(best["f1"], info["val_f1"]),
    }


def main(
    name: Annotated[
        str, typer.Option(help="The run: names its folders and every file written")
    ] = B3_NAME,
    title: Annotated[str, typer.Option(help="Heads the two figures")] = B3_TITLE,
    checkpoint_dir: Annotated[
        Path | None,
        typer.Option(help="Folder with the checkpoints and history.csv (default: models/<name>)"),
    ] = None,
    checkpoint: Annotated[str, typer.Option(help="Which checkpoint in that folder")] = "best.pt",
    out_dir: Annotated[
        Path | None,
        typer.Option(
            help="Folder for the tables and the frozen threshold (default: reports/<name>)"
        ),
    ] = None,
    figures_dir: Annotated[Path, typer.Option(help="Folder for the two figures")] = FIGURES_DIR,
    references_file: Annotated[
        Path, typer.Option(help="B1's frozen-threshold file, for the reference lines")
    ] = BASELINES_DIR / "b1_threshold.json",
    with_train: Annotated[bool, typer.Option(help="Score the train areas too (slow)")] = False,
    images_dir: Annotated[
        Path, typer.Option(help="Folder with one sub-folder per area")
    ] = IMAGES_DIR,
    changes_dir: Annotated[
        Path, typer.Option(help="Folder with the saved change masks")
    ] = CHANGES_DIR,
    expected_masks: Annotated[
        int,
        typer.Option(help="Number of cloud-mask files that must exist in images_dir"),
    ] = EXPECTED_MASK_FILES,
    batch_size: Annotated[int, typer.Option(help="Patches per batch")] = 8,
    workers: Annotated[int, typer.Option(help="Data loading processes")] = 0,
):
    """Score a checkpoint, freeze its threshold on val, and write the tables and figures."""
    checkpoint_dir = MODELS_DIR / name if checkpoint_dir is None else checkpoint_dir
    out_dir = REPORTS_DIR / name if out_dir is None else out_dir
    weights = checkpoint_dir / checkpoint
    if not weights.is_file():
        typer.echo(
            f"No checkpoint {checkpoint} in {checkpoint_dir}: download the models/{name} folder."
        )
        raise typer.Exit(1)
    history_file = checkpoint_dir / "history.csv"
    if not history_file.is_file():
        typer.echo(f"No history.csv in {checkpoint_dir}: download it with the checkpoints.")
        raise typer.Exit(1)
    try:
        from tqdm import tqdm

        def progress(items):
            return tqdm(items, mininterval=10)

    except ModuleNotFoundError:
        progress = iter
    _, info = load_checkpoint(weights)
    data = {
        "images_dir": images_dir,
        "changes_dir": changes_dir,
        "expected_masks": expected_masks,
        "factor": info["settings"].get("factor", 1),  # the images were enlarged like in training
    }
    splits = ("train", "val") if with_train else ("val",)
    datasets = {split: PatchDataset(split, **data) for split in splits}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = make_report(
        weights,
        read_history(history_file),
        datasets,
        out_dir,
        figures_dir,
        references=read_references(references_file),
        name=name,
        title=title,
        batch_size=batch_size,
        workers=workers,
        device=device,
        progress=progress,
    )
    typer.echo(json.dumps(result["frozen"], indent=2))
    if not result["agrees"]:
        typer.echo(
            f"Warning: the F1 found here ({result['frozen']['model']['f1']:.4f}) does not match "
            f"the {result['recorded_f1']:.4f} recorded in training. Check that the data and "
            "--expected-masks are the ones the run used."
        )
    typer.echo(f"Wrote {out_dir} and {figures_dir}")


if __name__ == "__main__":
    typer.run(main)
