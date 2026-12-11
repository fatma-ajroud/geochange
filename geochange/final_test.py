"""The final scoring of the test areas: once, at a threshold frozen beforehand on val.

Everything else in the project (training, the reports, B1) is only allowed to look at the train
and val areas. This module is the one place that reads the test areas, and it is built so that
the score cannot be improved by looking at it:

- the threshold is read from the file frozen on val (`<name>_threshold.json` for a network,
  `b1_threshold.json` for B1). It is never searched for on the test areas, and no "best
  threshold on test" is computed or reported;
- the network that is scored must be the very checkpoint the threshold was frozen for (same file
  name, same epoch), otherwise the frozen number would not mean anything for it;
- each model can be scored once. The result file (`<name>_test.json`, `b1_test.json`) is written
  last and is also the sign that the scoring was done: while it exists, a second attempt is
  refused before a single test patch is read. Delete it by hand only if the scoring never
  finished for a reason that has nothing to do with the numbers.

Run it from the project root, after the reports have frozen the thresholds:

    python -m geochange.final_test b1
    python -m geochange.final_test network --name h1_e60

Each command asks for a yes before it reads anything.
"""

import json
from pathlib import Path
from typing import Annotated

import torch
import typer

from geochange.baselines import (
    BASELINES_DIR,
    BINS,
    MODES,
    area_rows,
    evaluate,
    pool,
    scores,
    sweep,
    write_table,
)
from geochange.config import MODELS_DIR, REPORTS_DIR
from geochange.loader import CHANGES_DIR, EXPECTED_MASK_FILES, IMAGES_DIR, PatchDataset
from geochange.modeling.train import load_checkpoint, score_model

SPLIT = "test"
GRID_TOLERANCE = 1e-9  # a frozen threshold must be k / bins to within rounding of the JSON file

app = typer.Typer(help="Score the test areas once, at the thresholds frozen on val.")


def require_test(dataset):
    """Raise ValueError unless `dataset` is the test split."""
    split = getattr(dataset, "split", None)
    if split != SPLIT:
        raise ValueError(f"only the test areas are scored here, got the {split!r} split")


def refuse_second_scoring(result_file):
    """Raise FileExistsError if this model's test result is already on disk."""
    if Path(result_file).exists():
        raise FileExistsError(
            f"the test areas were already scored: {result_file} exists. "
            "They are scored once, so that the number is not tuned by looking at it."
        )


def bin_of(threshold, bins):
    """Return k, the bin a frozen threshold stands for (pixels in bin k or above are flagged).

    Raises ValueError when the threshold is not a step of 1 / bins: it was then frozen with a
    different number of bins than the one used here, and would flag different pixels.
    """
    k = round(threshold * bins)
    if not 0 <= k < bins or abs(k / bins - threshold) > GRID_TOLERANCE:
        raise ValueError(
            f"the frozen threshold {threshold} is not a step of 1/{bins}: "
            "it was frozen with a different number of bins"
        )
    return k


def result_at(by_area, k, frozen, patches, **more):
    """Pool the areas, score them at bin k, and describe the result next to what was frozen."""
    tp, fp, fn = (int(count[k]) for count in sweep(pool(by_area)))
    return {
        "split": SPLIT,
        **more,
        "threshold": float(frozen["threshold"]),
        "chosen_on": "val",
        **scores(tp, fp, fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "patches": patches,
        "areas": len(by_area),
    }


def save(result, rows, folder, name):
    """Write the per-area table, then the result file, which has to be last (see the top)."""
    folder = Path(folder)
    write_table(rows, folder / f"{name}_test_areas.csv")
    (folder / f"{name}_test.json").write_text(json.dumps(result, indent=2) + "\n")


def score_network(
    checkpoint,
    frozen_file,
    dataset,
    out_dir,
    *,
    name,
    batch_size=8,
    workers=0,
    device="cpu",
    progress=iter,
):
    """Score a trained network on the test areas at its frozen threshold, and write the result.

    `checkpoint` is the weights file, `frozen_file` the `<name>_threshold.json` made by the
    report command, `dataset` the test `PatchDataset` and `out_dir` the folder for
    `<name>_test.json` (the result, also returned) and `<name>_test_areas.csv` (one row per
    area). Every refusal happens before a test patch is read, and nothing is written unless
    the whole scoring succeeded.
    """
    require_test(dataset)
    out_dir, checkpoint = Path(out_dir), Path(checkpoint)
    refuse_second_scoring(out_dir / f"{name}_test.json")
    frozen_file = Path(frozen_file)
    if not frozen_file.is_file():
        raise FileNotFoundError(
            f"{frozen_file} not found: freeze the threshold on val first, with "
            f"`python -m geochange.modeling.report --name {name}`"
        )
    frozen = json.loads(frozen_file.read_text())["model"]
    model, info = load_checkpoint(checkpoint, device)
    if frozen["checkpoint"] != checkpoint.name:
        raise ValueError(
            f"the threshold was frozen for the checkpoint {frozen['checkpoint']}, "
            f"not {checkpoint.name}"
        )
    if frozen["epoch"] != info["epoch"]:
        raise ValueError(
            f"the threshold was frozen for epoch {frozen['epoch']}, "
            f"but this checkpoint is from epoch {info['epoch']}"
        )
    bins = info["settings"]["bins"]
    k = bin_of(frozen["threshold"], bins)
    scored = score_model(
        model,
        dataset,
        batch_size=batch_size,
        workers=workers,
        device=device,
        bins=bins,
        split=SPLIT,
        progress=progress,
    )
    result = result_at(
        scored["by_area"],
        k,
        frozen,
        len(dataset),
        name=name,
        epoch=info["epoch"],
        checkpoint=checkpoint.name,
        val=frozen,
    )
    rows = [{"split": SPLIT, "mode": "model", **row} for row in area_rows(scored["by_area"], k)]
    save(result, rows, out_dir, name)
    return result


def score_b1(frozen_file, dataset, out_dir, *, progress=iter):
    """Score baseline B1 on the test areas at the threshold frozen on val for each of its modes.

    Returns {mode: result} and writes `b1_test.json` and `b1_test_areas.csv` in `out_dir`,
    with the same refusals as `score_network`.
    """
    require_test(dataset)
    out_dir, frozen_file = Path(out_dir), Path(frozen_file)
    refuse_second_scoring(out_dir / "b1_test.json")
    if not frozen_file.is_file():
        raise FileNotFoundError(
            f"{frozen_file} not found: freeze B1's thresholds on val first, with "
            "`python -m geochange.baselines`"
        )
    frozen = json.loads(frozen_file.read_text())
    modes = [mode for mode in MODES if mode in frozen]
    if not modes:
        raise ValueError(f"{frozen_file} holds none of the modes {MODES}")
    ks = {mode: bin_of(frozen[mode]["threshold"], BINS) for mode in modes}
    by_mode = evaluate(dataset, modes, BINS, progress)
    result = {
        mode: result_at(by_mode[mode], ks[mode], frozen[mode], len(dataset), val=frozen[mode])
        for mode in modes
    }
    rows = [
        {"split": SPLIT, "mode": mode, **row}
        for mode in modes
        for row in area_rows(by_mode[mode], ks[mode])
    ]
    save(result, rows, out_dir, "b1")
    return result


def progress_bar():
    """A progress bar when tqdm is installed, else nothing."""
    try:
        from tqdm import tqdm

        def progress(items):
            return tqdm(items, mininterval=10)

        return progress
    except ModuleNotFoundError:
        return iter


def confirm_once(what):
    """Ask for a yes before the test areas are read; anything else stops the command."""
    typer.confirm(f"The test areas can be scored only once. Score {what} on them now?", abort=True)


def show_refusal_and_exit(error):
    typer.echo(str(error))
    raise typer.Exit(1)


@app.command()
def network(
    name: Annotated[str, typer.Option(help="The run, as named in models/ and reports/")],
    checkpoint: Annotated[str, typer.Option(help="Which checkpoint in its folder")] = "best.pt",
    checkpoint_dir: Annotated[
        Path | None, typer.Option(help="Folder with the checkpoint (default: models/<name>)")
    ] = None,
    report_dir: Annotated[
        Path | None,
        typer.Option(help="Folder with <name>_threshold.json (default: reports/<name>)"),
    ] = None,
    out_dir: Annotated[
        Path | None, typer.Option(help="Folder for the result (default: the report folder)")
    ] = None,
    images_dir: Annotated[
        Path, typer.Option(help="Folder with one sub-folder per area")
    ] = IMAGES_DIR,
    changes_dir: Annotated[
        Path, typer.Option(help="Folder with the saved change masks")
    ] = CHANGES_DIR,
    expected_masks: Annotated[
        int, typer.Option(help="Number of cloud-mask files that must exist in images_dir")
    ] = EXPECTED_MASK_FILES,
    batch_size: Annotated[int, typer.Option(help="Patches per batch")] = 8,
    workers: Annotated[int, typer.Option(help="Data loading processes")] = 0,
):
    """Score a trained network on the test areas, once, at the threshold frozen on val."""
    checkpoint_dir = MODELS_DIR / name if checkpoint_dir is None else checkpoint_dir
    report_dir = REPORTS_DIR / name if report_dir is None else report_dir
    out_dir = report_dir if out_dir is None else out_dir
    weights = checkpoint_dir / checkpoint
    frozen_file = report_dir / f"{name}_threshold.json"
    if not weights.is_file():
        typer.echo(
            f"No checkpoint {checkpoint} in {checkpoint_dir}: download the models/{name} folder."
        )
        raise typer.Exit(1)
    if not frozen_file.is_file():
        typer.echo(
            f"No {frozen_file.name} in {report_dir}: freeze the threshold on val first, with "
            f"python -m geochange.modeling.report --name {name}"
        )
        raise typer.Exit(1)
    confirm_once(name)
    _, info = load_checkpoint(weights)
    dataset = PatchDataset(
        SPLIT,
        images_dir=images_dir,
        changes_dir=changes_dir,
        expected_masks=expected_masks,
        factor=info["settings"].get("factor", 1),  # enlarged like in training
    )
    try:
        result = score_network(
            weights,
            frozen_file,
            dataset,
            out_dir,
            name=name,
            batch_size=batch_size,
            workers=workers,
            device="cuda" if torch.cuda.is_available() else "cpu",
            progress=progress_bar(),
        )
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        show_refusal_and_exit(error)
    typer.echo(json.dumps(result, indent=2))
    typer.echo(f"Wrote {out_dir}")


@app.command()
def b1(
    frozen_file: Annotated[
        Path | None,
        typer.Option(help="B1's frozen thresholds (default: reports/baselines/b1_threshold.json)"),
    ] = None,
    out_dir: Annotated[
        Path | None, typer.Option(help="Folder for the result (default: reports/baselines)")
    ] = None,
    images_dir: Annotated[
        Path, typer.Option(help="Folder with one sub-folder per area")
    ] = IMAGES_DIR,
    changes_dir: Annotated[
        Path, typer.Option(help="Folder with the saved change masks")
    ] = CHANGES_DIR,
    expected_masks: Annotated[
        int, typer.Option(help="Number of cloud-mask files that must exist in images_dir")
    ] = EXPECTED_MASK_FILES,
):
    """Score baseline B1 on the test areas, once, at the thresholds frozen on val."""
    out_dir = BASELINES_DIR if out_dir is None else out_dir
    frozen_file = out_dir / "b1_threshold.json" if frozen_file is None else frozen_file
    if not frozen_file.is_file():
        typer.echo(
            f"No {frozen_file.name} in {frozen_file.parent}: freeze B1's thresholds on val "
            "first, with python -m geochange.baselines"
        )
        raise typer.Exit(1)
    confirm_once("B1")
    dataset = PatchDataset(
        SPLIT, images_dir=images_dir, changes_dir=changes_dir, expected_masks=expected_masks
    )
    try:
        result = score_b1(frozen_file, dataset, out_dir, progress=progress_bar())
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        show_refusal_and_exit(error)
    typer.echo(json.dumps(result, indent=2))
    typer.echo(f"Wrote {out_dir}")


if __name__ == "__main__":
    app()
