"""Predict the new buildings between two images, exactly as the networks were scored.

The scoring (`train.score_model`, `final_test`) cuts a tile into non-overlapping 256 x 256
patches, gives each patch to the network on its own, and flags a pixel when its score falls in
the frozen bin or above. This module does the same for one pair of images, so a map drawn here
holds the very pixels that the reported scores counted:

- the images are padded to the full tile, cut into the same patches and divided by 255 like in
  `loader.PatchDataset`, then every patch goes through the network alone. The Transformer of
  the hybrid reads one patch at a time, so a patch must never be larger or smaller than in
  training; a whole tile at once would give other scores;
- the cut-off is read from `reports/<name>/<name>_threshold.json`, the file frozen on the val
  areas. It is never searched for here;
- the checkpoint must be the one the cut-off was frozen for (same file name, same epoch).

    from geochange.modeling.predict import load_predictor

    predictor = load_predictor("b3_e60")
    flagged, ignore = predictor.predict_pair(images_dir, area, earlier, later)
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from geochange.baselines import BINS, score_bins
from geochange.config import MODELS_DIR, REPORTS_DIR
from geochange.final_test import bin_of
from geochange.images import normalise, read_rgb
from geochange.loader import image_path, udm_path
from geochange.masks import combine_pair_masks, read_ignore_mask
from geochange.modeling.train import load_checkpoint
from geochange.patches import PATCH, TILE, cut_patch, pad_to_tile, patch_corners


def read_pair(images_dir, area, earlier, later):
    """Read the two images of a pair and the pixels to ignore, as the loader does.

    Returns (raw_a, raw_b, ignore): two 8-bit arrays (3, rows, columns) and one Boolean array
    (rows, columns) that is True where either date has a cloud or another unusable pixel.
    """
    raw_a = read_rgb(image_path(images_dir, area, earlier))
    raw_b = read_rgb(image_path(images_dir, area, later))
    ignore = combine_pair_masks(
        read_ignore_mask(udm_path(images_dir, area, earlier), raw_a.shape[-2:]),
        read_ignore_mask(udm_path(images_dir, area, later), raw_b.shape[-2:]),
    )
    return raw_a, raw_b, ignore


@torch.no_grad()
def probability_map(model, raw_a, raw_b, *, tile=TILE, patch=PATCH, batch_size=16, device="cpu"):
    """Return the score of every pixel, a float32 array (rows, columns) of the image's size.

    `raw_a` and `raw_b` are the earlier and later image, 8-bit, shape (3, rows, columns). A
    short image is padded at the bottom and right up to `tile` and cropped back afterwards.
    The model is put in evaluation mode for the pass and back in its earlier mode after.
    """
    raw_a, raw_b = np.asarray(raw_a), np.asarray(raw_b)
    if raw_a.shape != raw_b.shape:
        raise ValueError(
            f"the two images must have the same size, got {raw_a.shape} and {raw_b.shape}"
        )
    rows, columns = raw_a.shape[-2:]
    padded_a, padded_b = pad_to_tile(raw_a, tile), pad_to_tile(raw_b, tile)
    corners = patch_corners(tile, patch)
    device = torch.device(device)
    was_training = model.training
    model.to(device).eval()
    probability = np.zeros((tile, tile), dtype=np.float32)
    try:
        for start in range(0, len(corners), batch_size):
            batch = corners[start : start + batch_size]
            cut = [
                torch.from_numpy(
                    np.stack(
                        [normalise(cut_patch(padded, row, column, patch)) for row, column in batch]
                    )
                )
                for padded in (padded_a, padded_b)
            ]
            logits = model(cut[0].to(device), cut[1].to(device))
            scores = torch.sigmoid(logits[:, 0].float()).cpu().numpy()
            for (row, column), piece in zip(batch, scores):
                probability[row : row + patch, column : column + patch] = piece
    finally:
        model.train(was_training)
    return probability[:rows, :columns].copy()


def flag_pixels(probability, k, bins=BINS):
    """Say which pixels are new buildings: those whose score is in bin `k` or above.

    This is the rule of `baselines.sweep`: a cut-off k / bins flags every pixel in bin k or
    above, and a score of exactly 1.0 sits in the last bin.
    """
    return score_bins(probability, bins) >= k


@dataclass
class Predictor:
    """A trained network together with the cut-off frozen for it on the val areas."""

    model: torch.nn.Module
    name: str
    epoch: int
    threshold: float
    k: int
    bins: int
    device: str = "cpu"

    def predict(self, raw_a, raw_b, *, tile=TILE, patch=PATCH, batch_size=16):
        """Return the Boolean map (rows, columns) of the pixels flagged as new buildings."""
        probability = probability_map(
            self.model,
            raw_a,
            raw_b,
            tile=tile,
            patch=patch,
            batch_size=batch_size,
            device=self.device,
        )
        return flag_pixels(probability, self.k, self.bins)

    def predict_pair(
        self, images_dir, area, earlier, later, *, tile=TILE, patch=PATCH, batch_size=16
    ):
        """Read a pair from disk; return (flagged, ignore), two Boolean maps (rows, columns)."""
        raw_a, raw_b, ignore = read_pair(images_dir, area, earlier, later)
        flagged = self.predict(raw_a, raw_b, tile=tile, patch=patch, batch_size=batch_size)
        return flagged, ignore


def load_predictor(
    name, *, models_dir=MODELS_DIR, reports_dir=REPORTS_DIR, checkpoint="best.pt", device="cpu"
):
    """Load the run `name` with the cut-off frozen for it.

    Reads `<models_dir>/<name>/<checkpoint>` and `<reports_dir>/<name>/<name>_threshold.json`.
    Raises FileNotFoundError when either is missing, and ValueError when the cut-off was frozen
    for another checkpoint or epoch, was not a step of one bin, or when the network was trained
    on enlarged images (which this module does not enlarge).
    """
    weights = Path(models_dir) / name / checkpoint
    frozen_file = Path(reports_dir) / name / f"{name}_threshold.json"
    if not weights.is_file():
        raise FileNotFoundError(
            f"No checkpoint {checkpoint} in {weights.parent}: download the models/{name} folder."
        )
    if not frozen_file.is_file():
        raise FileNotFoundError(
            f"No {frozen_file.name} in {frozen_file.parent}: freeze the threshold on val first, "
            f"with python -m geochange.modeling.report --name {name}"
        )
    frozen = json.loads(frozen_file.read_text())["model"]
    model, info = load_checkpoint(weights, device)
    if frozen["checkpoint"] != weights.name:
        raise ValueError(
            f"the threshold was frozen for the checkpoint {frozen['checkpoint']}, "
            f"not {weights.name}"
        )
    if frozen["epoch"] != info["epoch"]:
        raise ValueError(
            f"the threshold was frozen for epoch {frozen['epoch']}, "
            f"but this checkpoint is from epoch {info['epoch']}"
        )
    factor = info["settings"].get("factor", 1)
    if factor != 1:
        raise ValueError(
            f"{name} was trained on images enlarged {factor} times; predictions here "
            "are made on the original images only"
        )
    bins = info["settings"]["bins"]
    k = bin_of(frozen["threshold"], bins)
    return Predictor(model, name, info["epoch"], float(frozen["threshold"]), k, bins, device)
