"""Serve training examples: one patch of a pair of dates, with its answer key.

Every example comes from one pair of valid months of one area. A tile is cut into non-
overlapping patches (16 of 256 x 256 pixels for a full 1,024 x 1,024 tile), and each patch is one
example. An example is a dictionary of NumPy arrays and plain values:

    image_a, image_b   float32 (3, S, S)   the two dates, scaled to 0-1
    change             uint8   (S, S)      1 where a building is new between the dates
    ignore             bool    (S, S)      True where the pixel must not count
    area, earlier, later                   which pair it came from, months as "2018_06"
    row, column                            the patch corner on the original tile

S is the patch side times the enlargement factor. `row` and `column` always refer to the
original, not enlarged, tile.

The padding strip added to a short image counts as ignored, and so does any pixel a cloud mask
flags on either date. The class follows the PyTorch map-style protocol (`__len__` and
`__getitem__`), so `torch.utils.data.DataLoader` can wrap it without any change here.

Change masks are drawn once by `build_change_masks` and saved, one small file per pair. Reading
the label files is too slow and too big for training: one area takes 1 to 3 seconds to parse
and about 200 MB of memory, and the 38 training areas would need roughly 8 GB. The loader keeps
only the last few pairs in memory, as 8-bit arrays, and scales to 0-1 after cutting.
"""

from collections import OrderedDict
from pathlib import Path

import numpy as np
import rasterio

from geochange.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from geochange.enlarge import enlarge_image, enlarge_mask
from geochange.images import normalise, read_rgb
from geochange.masks import change_mask, combine_pair_masks, load_polygons, read_ignore_mask
from geochange.pairs import GAPS, pairs_for_split
from geochange.patches import PATCH, TILE, cut_patch, pad_to_tile, patch_corners
from geochange.sampling import positive_flags

IMAGES_DIR = INTERIM_DATA_DIR / "images"
LABELS_DIR = INTERIM_DATA_DIR / "labels" / "train"  # all 60 areas are stored under "train"
CHANGES_DIR = PROCESSED_DATA_DIR / "changes"  # ignored by git: everything but the CSVs is
VALID_MONTHS = PROCESSED_DATA_DIR / "sn7_valid_months.csv"
SPLIT = PROCESSED_DATA_DIR / "sn7_split.csv"

EXPECTED_MASK_FILES = 152  # cloud-mask files that came out of the archive (counted on Nov 3)


def month_name(month):
    """Write a (year, month) pair the way the file names do: (2018, 6) -> "2018_06"."""
    return f"{month[0]}_{month[1]:02d}"


def image_path(images_dir, area, month):
    """Path of the image of one area in one (year, month)."""
    name = f"global_monthly_{month_name(month)}_mosaic_{area}.tif"
    return Path(images_dir) / area / "images" / name


def udm_path(images_dir, area, month):
    """Path of the cloud mask of one area in one (year, month). The file may not exist."""
    name = f"global_monthly_{month_name(month)}_mosaic_{area}_UDM.tif"
    return Path(images_dir) / area / "UDM_masks" / name


def change_path(changes_dir, area, earlier, later):
    """Path of the saved change mask of one pair of months."""
    name = f"{month_name(earlier)}_to_{month_name(later)}.npz"
    return Path(changes_dir) / area / name


def count_mask_files(images_dir):
    """Count the cloud-mask files of every area under `images_dir`."""
    return sum(1 for _ in Path(images_dir).glob("*/UDM_masks/*.tif"))


def check_mask_files(images_dir, expected=EXPECTED_MASK_FILES):
    """Raise ValueError unless exactly `expected` cloud-mask files are on disk.

    A month with no mask file counts as "nothing to ignore", so a mask file that failed to
    unpack would turn clouds into valid pixels without any error.
    """
    found = count_mask_files(images_dir)
    if found != expected:
        raise ValueError(
            f"Found {found} cloud-mask files under {images_dir}, expected {expected}. A missing "
            "mask file means 'nothing is ignored', so clouds would be used as valid pixels."
        )


def build_change_masks(
    pairs,
    images_dir=IMAGES_DIR,
    labels_dir=LABELS_DIR,
    changes_dir=CHANGES_DIR,
    skip_existing=True,
):
    """Draw the change mask of every (area, earlier, later) pair and save it. Return the count.

    Each mask has the size of its image (the padding comes later, in the loader) and is stored
    compressed. One area's outlines are in memory at a time. A mask that already exists is
    skipped unless `skip_existing` is False, so an interrupted run can simply be started again.
    Delete the folder to start from nothing.
    """
    by_area = {}
    for area, earlier, later in pairs:
        by_area.setdefault(area, []).append((earlier, later))
    written = 0
    for area, months in by_area.items():
        todo = [
            (earlier, later)
            for earlier, later in months
            if not (skip_existing and change_path(changes_dir, area, earlier, later).exists())
        ]
        if not todo:
            continue
        frames = load_polygons(Path(labels_dir) / area)
        for earlier, later in todo:
            with rasterio.open(image_path(images_dir, area, earlier)) as src:
                shape = (src.height, src.width)
            path = change_path(changes_dir, area, earlier, later)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.stem + "_part.npz")
            np.savez_compressed(temporary, change=change_mask(frames, earlier, later, shape))
            temporary.replace(path)  # a file that exists is a complete file
            written += 1
    return written


class PatchDataset:
    """The patches of every pair of one split, as a list you can index.

    `split` is "train", "val" or "test". `gaps` are the calendar gaps in months that make a
    pair. `factor` enlarges images and masks (1 means no enlargement). `cache_size` is how many
    pairs stay in memory. `expected_masks` is the number of cloud-mask files that must exist.
    Examples are ordered by area, then by later month, then by earlier month, then by patch.
    Consecutive examples share a pair, so reading in order is much faster than reading at
    random: a pair that is not in memory costs about 0.2 seconds.
    """

    def __init__(
        self,
        split,
        *,
        images_dir=IMAGES_DIR,
        changes_dir=CHANGES_DIR,
        valid_months_path=VALID_MONTHS,
        split_path=SPLIT,
        gaps=GAPS,
        tile=TILE,
        patch=PATCH,
        factor=1,
        expected_masks=EXPECTED_MASK_FILES,
        cache_size=8,
    ):
        if cache_size < 1:
            raise ValueError(f"cache_size must be at least 1, got {cache_size}")
        check_mask_files(images_dir, expected_masks)
        self.images_dir = Path(images_dir)
        self.changes_dir = Path(changes_dir)
        self.split = split
        self.tile = tile
        self.patch = patch
        self.factor = factor
        self.cache_size = cache_size
        self.pairs = pairs_for_split(split, valid_months_path, split_path, gaps)
        self._corners = patch_corners(tile, patch)
        self._check_files()
        self._cache = OrderedDict()  # pair number -> padded arrays, least recently used first

    def _check_files(self):
        needed = {(area, month) for area, *months in self.pairs for month in months}
        images = (image_path(self.images_dir, area, month) for area, month in needed)
        missing = sorted(path for path in images if not path.exists())
        if missing:
            raise FileNotFoundError(f"{len(missing)} image files are missing, first: {missing[0]}")
        changes = (change_path(self.changes_dir, *pair) for pair in self.pairs)
        missing = sorted(path for path in changes if not path.exists())
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} change mask files are missing, first: {missing[0]}. "
                "Draw them with build_change_masks."
            )

    def __len__(self):
        return len(self.pairs) * len(self._corners)

    def _load_masks(self, pair, shape_a=None, shape_b=None):
        """Return the padded change and ignore masks of a pair.

        `shape_a` and `shape_b` are the (rows, columns) of the two images. Without them the
        size of the saved change mask is used, so no image has to be opened.
        """
        area, earlier, later = self.pairs[pair]
        with np.load(change_path(self.changes_dir, area, earlier, later)) as stored:
            change = stored["change"]
        shape_a = change.shape if shape_a is None else tuple(shape_a)
        shape_b = shape_a if shape_b is None else tuple(shape_b)
        if change.shape != shape_a:
            raise ValueError(
                f"change mask {change.shape} does not fit its image {shape_a} "
                f"for {area} {month_name(earlier)} to {month_name(later)}"
            )
        ignore = combine_pair_masks(
            read_ignore_mask(udm_path(self.images_dir, area, earlier), shape_a),
            read_ignore_mask(udm_path(self.images_dir, area, later), shape_b),
        )
        return (
            pad_to_tile(change, self.tile),
            pad_to_tile(ignore, self.tile, value=True),  # the padding strip is ignored
        )

    def masks(self, pair):
        """Return (change, ignore) of pair number `pair` as tile-sized arrays, without images."""
        return self._load_masks(pair)

    def flags(self, min_pixels=1):
        """Say for every example whether its patch holds a new building: a list of bools.

        A new-building pixel counts only if it is not ignored, and a patch needs at least
        `min_pixels` of them. The list follows the order of the examples, so it can go
        straight into `sampling.draw_patches`.
        """
        flags = []
        for pair in range(len(self.pairs)):
            change, ignore = self.masks(pair)
            flags.extend(positive_flags(change, ignore, self.tile, self.patch, min_pixels))
        return flags

    def _load_pair(self, pair):
        area, earlier, later = self.pairs[pair]
        raw_a = read_rgb(image_path(self.images_dir, area, earlier))
        raw_b = read_rgb(image_path(self.images_dir, area, later))
        change, ignore = self._load_masks(pair, raw_a.shape[-2:], raw_b.shape[-2:])
        return pad_to_tile(raw_a, self.tile), pad_to_tile(raw_b, self.tile), change, ignore

    def _pair_arrays(self, pair):
        if pair in self._cache:
            self._cache.move_to_end(pair)
        else:
            self._cache[pair] = self._load_pair(pair)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return self._cache[pair]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(f"index {index} is outside 0 to {len(self) - 1}")
        pair, which = divmod(index, len(self._corners))
        area, earlier, later = self.pairs[pair]
        row, column = self._corners[which]
        raw_a, raw_b, change, ignore = self._pair_arrays(pair)
        image_a = normalise(cut_patch(raw_a, row, column, self.patch))
        image_b = normalise(cut_patch(raw_b, row, column, self.patch))
        change = cut_patch(change, row, column, self.patch)
        ignore = cut_patch(ignore, row, column, self.patch)
        if self.factor != 1:
            image_a = enlarge_image(image_a, self.factor)
            image_b = enlarge_image(image_b, self.factor)
            change = enlarge_mask(change, self.factor)
            ignore = enlarge_mask(ignore, self.factor)
        return {
            "image_a": image_a,
            "image_b": image_b,
            "change": change,
            "ignore": ignore,
            "area": area,
            "earlier": month_name(earlier),
            "later": month_name(later),
            "row": row,
            "column": column,
        }
