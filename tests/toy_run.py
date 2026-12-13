"""A tiny trained-looking run on disk (weights and frozen threshold), for predict and demo tests.

`save_run` writes what a real run leaves behind: `models/<name>/best.pt` and
`reports/<name>/<name>_threshold.json`. The weights are random (a seed picks them), so the
tests never train anything; they only need a network that gives every pixel *some* score.
"""

import json

import torch

from geochange.baselines import BINS
from geochange.modeling.siamese_unet import SiameseUNet

MODEL = {"base": 4, "blocks": 1, "fusion": "both", "prior": 0.01}


class Difference(torch.nn.Module):
    """Not a real model: the score of a pixel is 20 x (green of image b - green of image a)."""

    def forward(self, image_a, image_b):
        return (image_b[:, 1:2] - image_a[:, 1:2]) * 20


class Spread(torch.nn.Module):
    """The tiny network with its scores pulled apart, so that many cut-offs flag other pixels.

    A network that has not been trained scores nearly every pixel alike. Each patch gets its
    mean score taken away and the rest multiplied, which keeps the real network in the loop
    and does not depend on which other patches share the batch.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image_a, image_b):
        logits = self.model(image_a, image_b)
        return (logits - logits.mean(dim=(1, 2, 3), keepdim=True)) * 200


def save_run(
    root,
    name="run",
    *,
    epoch=3,
    threshold=0.4,
    checkpoint="best.pt",
    frozen_epoch=None,
    frozen_checkpoint=None,
    bins=BINS,
    factor=1,
    seed=0,
):
    """Write a checkpoint and its frozen-threshold file under `root`; return both folders.

    `frozen_epoch` and `frozen_checkpoint` default to the real ones; pass others to write a
    threshold file that was frozen for a different checkpoint.
    """
    torch.manual_seed(seed)
    model = SiameseUNet(**MODEL)
    models_dir, reports_dir = root / "models", root / "reports"
    (models_dir / name).mkdir(parents=True, exist_ok=True)
    (reports_dir / name).mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": model.config,
            "epoch": epoch,
            "seed": seed,
            "settings": {"bins": bins, "factor": factor},
            "val_f1": 0.3,
            "val_threshold": threshold,
        },
        models_dir / name / checkpoint,
    )
    frozen = {
        "model": {
            "threshold": threshold,
            "chosen_on": "val",
            "epoch": epoch if frozen_epoch is None else frozen_epoch,
            "checkpoint": checkpoint if frozen_checkpoint is None else frozen_checkpoint,
        }
    }
    (reports_dir / name / f"{name}_threshold.json").write_text(json.dumps(frozen))
    return models_dir, reports_dir
