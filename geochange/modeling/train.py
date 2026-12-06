"""Train the Siamese U-Net of baseline B3, and score it the way baseline B1 was scored.

What one run does, epoch after epoch:

1. Draw `patches_per_epoch` training patches at random, with replacement (an "epoch" here is a
   fixed number of draws, not a full pass over the 20,816 training patches, so that a run has a
   known length). The draw uses the seed plus the epoch number, so a run can be repeated and
   every epoch sees different patches. `positive_share` can raise the share of patches that
   hold a new building; it is off by default, because 63% of the training patches already do
   (see `geochange.sampling`).
2. Train on them in batches: AdamW (Loshchilov and Hutter, 2019) with a cosine decay of the
   learning rate down to zero over the whole run (Loshchilov and Hutter, 2017), the focal plus
   Dice loss of `geochange.modeling.losses`, optionally in mixed precision on a GPU.
3. Score every validation patch once, with the same pixel tally and the same F1 curve as B1
   (`geochange.baselines`), and keep the best threshold of that epoch. Scores and threshold
   come from the validation areas only; the test areas are refused here.
4. Save a checkpoint. `epoch_NNN.pt` holds the weights of that epoch, `best.pt` those of the
   epoch with the best validation F1 (the first one if two tie), and `last.pt` everything needed
   to carry on after an interruption: weights, optimiser, schedule, history. Files are written
   whole or not at all, so a session that dies in the middle of a save does not corrupt them.

Choices of ours, not tested yet: the learning rate (1e-3), the weight decay (0.01, the AdamW
default), the batch size, the number of draws per epoch, and picking the epoch by validation F1.

Run it from the project root with the conda environment active, for example:

    python -m geochange.modeling.train --epochs 20 --out-dir models/b3
"""

import json
import math
import os
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from torch.utils.data import DataLoader
import typer

from geochange.baselines import (
    BINS,
    best_threshold,
    curve_rows,
    pool,
    tally,
    write_table,
)
from geochange.config import MODELS_DIR
from geochange.loader import CHANGES_DIR, EXPECTED_MASK_FILES, IMAGES_DIR, PatchDataset
from geochange.modeling.augment import augment_batch
from geochange.modeling.losses import ChangeLoss
from geochange.modeling.siamese_unet import SiameseUNet
from geochange.sampling import POSITIVE_SHARE, draw_patches

FORBIDDEN_SPLIT = "test"


def make_optimizer(model, lr, weight_decay):
    """AdamW: Adam with the weight decay applied to the weights directly."""
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def make_scheduler(optimizer, total_steps):
    """Cosine decay of the learning rate from its starting value to 0 over `total_steps`."""
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=0.0)


@torch.no_grad()
def score_model(
    model,
    dataset,
    *,
    batch_size=8,
    workers=0,
    device="cpu",
    bins=BINS,
    split=None,
    progress=iter,
):
    """Run the model on every patch of `dataset` once and score it like baseline B1.

    The probability of a new building is the score, binned and tallied by `baselines.tally`, so
    the F1 curve is directly comparable with B1's. Returns {"by_area": {area: (2, bins) tally},
    "curve": one row per threshold, "best": the row with the best F1}. The model is put in
    evaluation mode for the pass and back in its earlier mode afterwards.
    """
    if len(dataset) == 0:
        raise ValueError("there are no patches to score")
    device = torch.device(device)
    split = getattr(dataset, "split", "") if split is None else split
    was_training = model.training
    model.to(device).eval()
    by_area = {}
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    try:
        for batch in progress(loader):
            logits = model(batch["image_a"].to(device), batch["image_b"].to(device))
            probability = torch.sigmoid(logits[:, 0].float()).cpu().numpy()
            change, ignore = batch["change"].numpy(), batch["ignore"].numpy()
            for i, area in enumerate(batch["area"]):
                counts = tally(probability[i], change[i], ignore[i], bins)
                by_area[area] = by_area.get(area, 0) + counts
    finally:
        model.train(was_training)
    curve = curve_rows(pool(by_area), split, "model")
    return {"by_area": by_area, "curve": curve, "best": best_threshold(curve)}


def _train_epoch(
    model, loader, loss_fn, optimizer, scheduler, scaler, device, amp, progress, generator=None
):
    """One pass over `loader`; returns the mean loss per patch.

    With a `generator`, every training patch is first moved by a random flip or quarter turn
    (see `augment_batch`); without one the patches go in as they are.
    """
    model.train()
    total, count = 0.0, 0
    for batch in progress(loader):
        image_a, image_b = batch["image_a"].to(device), batch["image_b"].to(device)
        change, ignore = batch["change"].to(device), batch["ignore"].to(device)
        if generator is not None:
            image_a, image_b, change, ignore = augment_batch(
                (image_a, image_b, change, ignore), generator
            )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(image_a, image_b)
        loss = loss_fn(logits.float(), change, ignore)  # the loss itself stays in full precision
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item() * image_a.shape[0]
        count += image_a.shape[0]
    return total / count


def _save(path, payload):
    """Write the file whole or not at all: to a temporary name first, then rename."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, device="cpu"):
    """Rebuild a model from a checkpoint. Returns (model in evaluation mode, info dictionary)."""
    state = torch.load(path, map_location=device, weights_only=True)
    model = SiameseUNet(**state["config"])
    model.load_state_dict(state["model"])
    heavy = ("model", "optimizer", "scheduler", "scaler")
    return model.to(device).eval(), {k: v for k, v in state.items() if k not in heavy}


def _differences(saved, current):
    """Names of the settings that differ between two settings dictionaries."""
    return sorted(k for k in saved.keys() | current.keys() if saved.get(k) != current.get(k))


def fit(
    train_set,
    val_set,
    out_dir,
    *,
    model_config=None,
    loss_config=None,
    epochs=10,
    batch_size=8,
    patches_per_epoch=2000,
    lr=1e-3,
    weight_decay=1e-2,
    positive_share=POSITIVE_SHARE,
    positive_flags=None,
    seed=495,
    workers=0,
    device="cpu",
    amp=False,
    resume=False,
    epochs_this_run=None,
    progress=iter,
    bins=BINS,
    augment=False,
):
    """Train a `SiameseUNet`, validate after every epoch, and save checkpoints in `out_dir`.

    `train_set` and `val_set` are `PatchDataset`s (or anything with the same protocol).
    `positive_flags` says for every training patch whether it holds a new building (see
    `PatchDataset.flags`) and is only needed with a `positive_share`. With `resume=True` a run
    carries on from `out_dir/last.pt` if it exists; its settings must be the ones it started
    with. `epochs_this_run` stops after that many epochs, for sessions with a time limit, and a
    later resumed call carries on towards `epochs`. Returns the history: one dictionary per
    epoch with the training loss, the validation scores at the best threshold, and the learning
    rate at the end of the epoch. With `augment=True` every training patch is moved by a random
    flip or quarter turn (never the validation patches); the choices depend only on the seed and
    the epoch, so a run can still be repeated or resumed exactly.
    """
    for name, value in (
        ("epochs", epochs),
        ("batch_size", batch_size),
        ("patches_per_epoch", patches_per_epoch),
    ):
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
    if lr <= 0:
        raise ValueError(f"lr must be above 0, got {lr}")
    for dataset in (train_set, val_set):
        if getattr(dataset, "split", None) == FORBIDDEN_SPLIT:
            raise ValueError("the test areas must not be used to train or to validate")
    factor = getattr(train_set, "factor", 1)  # how much the images were enlarged
    if getattr(val_set, "factor", 1) != factor:
        raise ValueError(
            f"train and val must be enlarged the same way, got factor {factor} "
            f"and {getattr(val_set, 'factor', 1)}"
        )
    if positive_share is not None and positive_flags is None:
        raise ValueError("a positive_share needs positive_flags, one per training patch")
    flags = (
        np.asarray(positive_flags, dtype=bool)
        if positive_share is not None
        else np.zeros(len(train_set), dtype=bool)
    )
    device = torch.device(device)
    use_amp = bool(amp) and device.type == "cuda"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    model = SiameseUNet(**(model_config or {})).to(device)
    loss_fn = ChangeLoss(**(loss_config or {}))
    settings = {
        "model_config": model.config,
        "loss_config": {
            "focal_weight": loss_fn.focal_weight,
            "dice_weight": loss_fn.dice_weight,
            "gamma": loss_fn.gamma,
            "alpha": loss_fn.alpha,
            "smooth": loss_fn.smooth,
        },
        "epochs": epochs,
        "batch_size": batch_size,
        "patches_per_epoch": patches_per_epoch,
        "lr": lr,
        "weight_decay": weight_decay,
        "positive_share": positive_share,
        "seed": seed,
        "bins": bins,
        "factor": factor,
    }
    if augment:  # left out when off, so a run saved before augmentation existed can resume
        settings["augment"] = True
    steps_per_epoch = math.ceil(patches_per_epoch / batch_size)
    optimizer = make_optimizer(model, lr, weight_decay)
    scheduler = make_scheduler(optimizer, epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best, done = [], None, 0
    last = out_dir / "last.pt"
    if resume and last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        different = _differences(state["settings"], settings)
        if different:
            raise ValueError(
                f"cannot resume, these settings differ from the saved run: {different}"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best, done = state["history"], state["best"], state["epoch"]

    stop = epochs if epochs_this_run is None else min(epochs, done + epochs_this_run)
    for epoch in range(done + 1, stop + 1):
        indices = draw_patches(flags, patches_per_epoch, positive_share, seed=seed + epoch)
        loader = DataLoader(
            train_set,
            batch_size=batch_size,
            sampler=indices.tolist(),
            num_workers=workers,
        )
        # The moves of this epoch depend on the seed and the epoch only (our choice of formula).
        generator = torch.Generator().manual_seed(seed * 1000 + epoch) if augment else None
        train_loss = _train_epoch(
            model,
            loader,
            loss_fn,
            optimizer,
            scheduler,
            scaler,
            device,
            use_amp,
            progress,
            generator,
        )
        result = score_model(
            model,
            val_set,
            batch_size=batch_size,
            workers=workers,
            device=device,
            bins=bins,
        )
        top = result["best"]
        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_f1": float(top["f1"]),
            "val_precision": float(top["precision"]),
            "val_recall": float(top["recall"]),
            "val_iou": float(top["iou"]),
            "val_threshold": float(top["threshold"]),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        light = {
            "model": model.state_dict(),
            "config": model.config,
            "epoch": epoch,
            "seed": seed,
            "settings": settings,
            "val_f1": row["val_f1"],
            "val_threshold": row["val_threshold"],
        }
        _save(out_dir / f"epoch_{epoch:03d}.pt", light)
        if best is None or row["val_f1"] > best["val_f1"]:  # a tie keeps the earlier epoch
            best = {
                "epoch": epoch,
                "val_f1": row["val_f1"],
                "val_threshold": row["val_threshold"],
            }
            _save(out_dir / "best.pt", light)
        _save(
            last,
            {
                **light,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "best": best,
            },
        )
        write_table(history, out_dir / "history.csv")
    return history


def main(
    out_dir: Annotated[Path, typer.Option(help="Folder for checkpoints and history")] = MODELS_DIR
    / "b3",
    fusion: Annotated[str, typer.Option(help="concat, diff or both")] = "both",
    base: Annotated[int, typer.Option(help="Channels of the first encoder stage")] = 16,
    blocks: Annotated[int, typer.Option(help="Residual blocks per encoder stage")] = 1,
    transformer_layers: Annotated[
        int, typer.Option(help="Transformer layers at the deepest stage; 0 is baseline B3")
    ] = 0,
    transformer_heads: Annotated[
        int, typer.Option(help="Attention heads per Transformer layer (must divide 8 x base)")
    ] = 4,
    epochs: Annotated[int, typer.Option(help="Number of epochs")] = 20,
    patches_per_epoch: Annotated[int, typer.Option(help="Random patches drawn per epoch")] = 2000,
    batch_size: Annotated[int, typer.Option(help="Patches per batch")] = 8,
    lr: Annotated[float, typer.Option(help="Starting learning rate")] = 1e-3,
    weight_decay: Annotated[float, typer.Option(help="AdamW weight decay")] = 1e-2,
    positive_share: Annotated[
        float,
        typer.Option(help="Share of drawn patches with a new building; -1 to leave it off"),
    ] = -1.0,
    factor: Annotated[int, typer.Option(help="Enlargement factor of the images")] = 1,
    augment: Annotated[
        bool, typer.Option(help="Random flips and quarter turns of the training patches")
    ] = False,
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
    seed: Annotated[int, typer.Option(help="Seed of the run")] = 495,
    workers: Annotated[int, typer.Option(help="Data loading processes")] = 2,
    amp: Annotated[bool, typer.Option(help="Mixed precision (GPU only)")] = True,
    resume: Annotated[bool, typer.Option(help="Carry on from out_dir/last.pt")] = False,
    epochs_this_run: Annotated[
        int, typer.Option(help="Stop after this many epochs (0 = run to the end)")
    ] = 0,
):
    """Train baseline B3 (or the hybrid, with --transformer-layers) on the train areas, validate
    on the val areas, save checkpoints."""
    try:
        from tqdm import tqdm

        def progress(items):
            return tqdm(items, mininterval=10)

    except ModuleNotFoundError:
        progress = iter
    share = None if positive_share < 0 else positive_share
    data = {
        "images_dir": images_dir,
        "changes_dir": changes_dir,
        "expected_masks": expected_masks,
        "factor": factor,
    }
    train_set = PatchDataset("train", **data)
    val_set = PatchDataset("val", **data)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    typer.echo(f"device: {device}; {len(train_set)} train patches, {len(val_set)} val patches")
    history = fit(
        train_set,
        val_set,
        out_dir,
        model_config={
            "base": base,
            "blocks": blocks,
            "fusion": fusion,
            "transformer_layers": transformer_layers,
            "transformer_heads": transformer_heads,
        },
        epochs=epochs,
        batch_size=batch_size,
        patches_per_epoch=patches_per_epoch,
        lr=lr,
        weight_decay=weight_decay,
        positive_share=share,
        positive_flags=train_set.flags() if share is not None else None,
        seed=seed,
        workers=workers,
        device=device,
        amp=amp,
        resume=resume,
        epochs_this_run=epochs_this_run or None,
        progress=progress,
        augment=augment,
    )
    typer.echo(json.dumps(history[-1], indent=2))


if __name__ == "__main__":
    typer.run(main)
