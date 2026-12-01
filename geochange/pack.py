"""Pack the images and change masks of the train and val areas into one zip for Kaggle.

Training runs on a GPU service, so the data has to travel there. Only what training needs goes
into the zip:

    images/<area>/images/*.tif       the monthly images
    images/<area>/UDM_masks/*.tif    the cloud masks (only some months have one)
    changes/<area>/*.npz             the saved change masks, one per pair of months

The test areas are never packed: they are scored once, at the very end, and nothing about
them has any reason to sit in the training environment. The zip is written without
compression (`ZIP_STORED`): satellite images hardly shrink, and storing is much faster.

On Kaggle the cloud-mask files of the packed areas are fewer than the 152 the loader expects
for all areas, so training needs `--expected-masks N` with the number printed here.

Run it from the project root with the conda environment active:

    python -m geochange.pack
"""

import os
from pathlib import Path
from typing import Annotated
import zipfile

import typer

from geochange.loader import CHANGES_DIR, IMAGES_DIR, SPLIT
from geochange.pairs import read_split

PACKED_SPLITS = ("train", "val")
MASKS_FOLDER = "UDM_masks"
DEFAULT_ZIP = Path.home() / "geochange-data.zip"  # outside the repository, which stays small


def files_to_pack(split_path, images_dir, changes_dir, splits=PACKED_SPLITS):
    """List (source path, name inside the zip) for every file of the areas in `splits`.

    Raises ValueError if the test split is asked for, and FileNotFoundError, naming the area,
    if an area has no images or no change masks.
    """
    if "test" in splits:
        raise ValueError("the test areas are never packed for training")
    areas = sorted(area for area, split in read_split(split_path).items() if split in splits)
    files = []
    for area in areas:
        images = sorted(Path(images_dir, area, "images").glob("*.tif"))
        masks = sorted(Path(images_dir, area, MASKS_FOLDER).glob("*.tif"))
        changes = sorted(Path(changes_dir, area).glob("*.npz"))
        if not images:
            raise FileNotFoundError(f"area {area} has no images under {images_dir}")
        if not changes:
            raise FileNotFoundError(f"area {area} has no change masks under {changes_dir}")
        files += [
            (path, f"images/{area}/{path.parent.name}/{path.name}") for path in images + masks
        ]
        files += [(path, f"changes/{area}/{path.name}") for path in changes]
    return files


def count_masks(files):
    """Count the cloud-mask files in a list made by `files_to_pack`."""
    return sum(1 for _, name in files if f"/{MASKS_FOLDER}/" in name)


def write_zip(files, path, progress=iter):
    """Write the files into a zip without compression, all at once or not at all."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
            for source, name in progress(files):
                archive.write(source, name)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(
    out: Annotated[Path, typer.Option(help="The zip to write")] = DEFAULT_ZIP,
    images_dir: Annotated[
        Path, typer.Option(help="Folder with one sub-folder per area")
    ] = IMAGES_DIR,
    changes_dir: Annotated[
        Path, typer.Option(help="Folder with the saved change masks")
    ] = CHANGES_DIR,
    split_path: Annotated[
        Path, typer.Option(help="Table that gives the split of each area")
    ] = SPLIT,
):
    """Zip the train and val areas for an upload to Kaggle."""
    files = files_to_pack(split_path, images_dir, changes_dir)
    size = sum(source.stat().st_size for source, _ in files)
    typer.echo(f"{len(files)} files, {size / 1e9:.2f} GB, {count_masks(files)} cloud masks")
    try:
        from tqdm import tqdm

        def progress(items):
            return tqdm(items, mininterval=5)

    except ModuleNotFoundError:
        progress = iter
    write_zip(files, out, progress)
    typer.echo(f"Wrote {out}")
    typer.echo(f"On Kaggle train with: --expected-masks {count_masks(files)}")


if __name__ == "__main__":
    typer.run(main)
