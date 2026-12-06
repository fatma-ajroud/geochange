"""Training the Siamese U-Net and scoring it with the same yardstick as baseline B1."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import typer
from typer.testing import CliRunner

from geochange.baselines import BINS, tally
from geochange.loader import CHANGES_DIR, EXPECTED_MASK_FILES, IMAGES_DIR
from geochange.modeling import train as train_module
from geochange.modeling.siamese_unet import SiameseUNet
from geochange.modeling.train import (
    fit,
    load_checkpoint,
    main,
    make_optimizer,
    make_scheduler,
    score_model,
)

SIDE = 16
MODEL = {"base": 4, "blocks": 1, "fusion": "both"}


class ToySet:
    """Pairs of 16 x 16 images where a new bright square, when there is one, is the change.

    It follows the loader's protocol: float32 images in 0-1, uint8 change, bool ignore, an area
    name, and a `split`. Every item is recorded in `seen` so tests can see what was read.
    """

    def __init__(self, n=24, split="train", seed=0, areas=("A", "B"), square_share=0.5):
        rng = np.random.default_rng(seed)
        self.split = split
        self.items = []
        for i in range(n):
            image_a = (0.4 + 0.05 * rng.standard_normal((3, SIDE, SIDE))).astype(np.float32)
            change = np.zeros((SIDE, SIDE), dtype=np.uint8)
            if rng.random() < square_share:
                row, column = rng.integers(0, SIDE - 4, size=2)
                change[row : row + 4, column : column + 4] = 1
            image_b = image_a + 0.02 * rng.standard_normal(image_a.shape).astype(np.float32)
            image_b = image_b + 0.4 * change
            ignore = np.zeros((SIDE, SIDE), dtype=bool)
            ignore[-2:] = True  # a strip that must not count
            self.items.append(
                {
                    "image_a": image_a,
                    "image_b": image_b.astype(np.float32),
                    "change": change,
                    "ignore": ignore,
                    "area": areas[i % len(areas)],
                }
            )
        self.seen = []

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        self.seen.append(int(index))
        return self.items[index]

    def flags(self):
        return [bool((item["change"] & ~item["ignore"]).any()) for item in self.items]


class Oracle(torch.nn.Module):
    """Not a real model: reads the answer off the second image of a ToySet-like pair.

    Wherever image b is 0.1 brighter than image a it says "new building" (score +5), elsewhere
    "nothing" (score -5), so the right scores are known without any training.
    """

    def __init__(self):
        super().__init__()
        self.bn = torch.nn.BatchNorm2d(1)  # only here to show whether the mode was changed
        self.grad_modes = []

    def forward(self, image_a, image_b):
        self.grad_modes.append(torch.is_grad_enabled())
        self.bn(image_a[:, :1])
        return (image_b[:, :1] - image_a[:, :1]) * 100 - 5


def oracle_set(n=5, split="val", ignored_rows=2):
    """Pairs where image b = image a + 0.1 where there is a new building: the Oracle is right."""
    data = ToySet(n=n, split=split, square_share=1.0)
    for item in data.items:
        item["image_b"] = (item["image_a"] + 0.1 * item["change"]).astype(np.float32)
        item["ignore"][:] = False
        item["ignore"][:ignored_rows] = True  # rows that count for nothing, new building or not
    return data


def run(out_dir, train=None, val=None, **options):
    train = ToySet(24, "train", seed=1) if train is None else train
    val = ToySet(12, "val", seed=2) if val is None else val
    settings = {
        "model_config": MODEL,
        "epochs": 3,
        "batch_size": 8,
        "patches_per_epoch": 16,
        "lr": 3e-3,
        "seed": 7,
    }
    settings.update(options)
    return fit(train, val, out_dir, **settings)


# ---- scoring a model --------------------------------------------------------------------


def test_scoring_an_oracle_finds_every_new_pixel_and_no_false_alarm():
    data = oracle_set(5)
    result = score_model(Oracle(), data, batch_size=2)
    best = result["best"]
    assert best["f1"] == pytest.approx(1.0)
    assert best["fp"] == 0 and best["fn"] == 0
    expected = sum(int((item["change"] & ~item["ignore"]).sum()) for item in data.items)
    assert best["tp"] == expected > 0


def test_scoring_counts_the_pixels_of_every_patch_including_the_last_short_batch():
    data = oracle_set(5)
    result = score_model(Oracle(), data, batch_size=2)  # batches of 2, 2 and 1
    counted = sum(int(counts.sum()) for counts in result["by_area"].values())
    valid = sum(int((~item["ignore"]).sum()) for item in data.items)
    assert counted == valid


def test_scoring_nothing_is_an_error_not_a_zero():
    with pytest.raises(ValueError, match="no patches"):
        score_model(Oracle(), ToySet(0))


def test_scoring_keeps_the_areas_apart_and_leaves_out_ignored_pixels():
    data = oracle_set(4)
    result = score_model(Oracle(), data, batch_size=3)
    assert set(result["by_area"]) == {"A", "B"}
    for area in ("A", "B"):
        items = [item for item in data.items if item["area"] == area]
        valid = sum(int((~item["ignore"]).sum()) for item in items)
        assert int(result["by_area"][area].sum()) == valid


def test_scoring_uses_the_same_tally_as_baseline_b1():
    data = oracle_set(3)
    result = score_model(Oracle(), data, batch_size=3)
    by_hand = 0
    for item in data.items:
        probability = 1 / (1 + np.exp(-(10 * item["change"].astype(np.float64) - 5)))
        by_hand = by_hand + tally(probability, item["change"], item["ignore"], BINS)
    pooled = sum(result["by_area"].values())
    np.testing.assert_array_equal(pooled, by_hand)


def test_ignored_pixels_cannot_change_the_score():
    clean = oracle_set(4)
    spoiled = oracle_set(4)
    for item in spoiled.items:  # make the model wrong exactly on the ignored rows
        item["image_b"][:, :2] = item["image_a"][:, :2] + 0.1 * (1 - item["change"][:2])
    assert score_model(Oracle(), spoiled)["best"]["f1"] == pytest.approx(
        score_model(Oracle(), clean)["best"]["f1"]
    )


def test_scoring_does_not_leave_the_model_in_evaluation_mode_or_touch_its_statistics():
    model = Oracle().train()
    before = model.bn.num_batches_tracked.item()
    score_model(model, oracle_set(3))
    assert model.training
    assert model.bn.num_batches_tracked.item() == before  # evaluation mode: nothing updated


def test_scoring_a_model_that_was_in_evaluation_mode_leaves_it_there():
    model = Oracle().eval()
    score_model(model, oracle_set(3))
    assert not model.training


def test_scoring_builds_no_gradients():
    model = Oracle()
    with torch.enable_grad():
        score_model(model, oracle_set(4), batch_size=2)
    assert model.grad_modes == [False, False]


def test_scoring_reads_every_patch_once_in_order():
    data = oracle_set(5)
    score_model(Oracle(), data, batch_size=2)
    assert data.seen == [0, 1, 2, 3, 4]


def test_the_threshold_is_picked_on_the_set_that_is_scored():
    result = score_model(Oracle(), oracle_set(3))
    best = result["best"]
    assert best["f1"] == max(row["f1"] for row in result["curve"])
    # all the thresholds that flag exactly the new pixels tie at F1 = 1: the strictest one wins
    assert best["threshold"] == max(
        r["threshold"] for r in result["curve"] if r["f1"] == best["f1"]
    )


# ---- optimiser and schedule -------------------------------------------------------------


def test_the_optimiser_is_adamw_with_the_given_settings():
    model = SiameseUNet(**MODEL)
    optimizer = make_optimizer(model, lr=0.002, weight_decay=0.05)
    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.param_groups[0]["lr"] == 0.002
    assert optimizer.param_groups[0]["weight_decay"] == 0.05


def test_the_learning_rate_follows_a_cosine_down_to_zero_over_all_the_steps():
    model = SiameseUNet(**MODEL)
    optimizer = make_optimizer(model, lr=1.0, weight_decay=0.0)
    scheduler = make_scheduler(optimizer, total_steps=10)
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(10):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    expected = [0.5 * (1 + np.cos(np.pi * k / 10)) for k in range(11)]
    assert rates == pytest.approx(expected, abs=1e-9)


# ---- fitting ----------------------------------------------------------------------------


def test_a_model_learns_to_find_new_squares_on_a_toy_task(tmp_path):
    history = run(tmp_path, epochs=30, patches_per_epoch=24, lr=1e-2)
    assert history[-1]["train_loss"] < 0.5 * history[0]["train_loss"]
    assert history[-1]["val_f1"] > 0.7


@pytest.mark.parametrize("fusion", ["concat", "diff"])
def test_the_other_fusions_learn_the_toy_task_too(tmp_path, fusion):
    history = run(
        tmp_path,
        model_config={**MODEL, "fusion": fusion},
        epochs=30,
        patches_per_epoch=24,
        lr=1e-2,
    )
    assert history[-1]["val_f1"] > 0.6


def test_every_epoch_leaves_a_checkpoint_and_a_row_of_history(tmp_path):
    history = run(tmp_path, epochs=3)
    assert [row["epoch"] for row in history] == [1, 2, 3]
    for epoch in (1, 2, 3):
        assert (tmp_path / f"epoch_{epoch:03d}.pt").exists()
    assert (tmp_path / "last.pt").exists()
    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "history.csv").exists()
    assert not list(tmp_path.glob("*.tmp"))  # files are written whole or not at all


def test_history_rows_hold_the_loss_the_scores_the_threshold_and_the_learning_rate(
    tmp_path,
):
    row = run(tmp_path, epochs=2)[0]
    for key in (
        "epoch",
        "train_loss",
        "val_f1",
        "val_precision",
        "val_recall",
        "val_iou",
    ):
        assert key in row
    assert 0 <= row["val_threshold"] <= 1
    assert row["train_loss"] > 0
    assert row["lr"] > 0
    assert (tmp_path / "history.csv").read_text().splitlines()[0].startswith("epoch")


def test_the_learning_rate_ends_each_epoch_lower_and_the_last_one_reaches_zero(
    tmp_path,
):
    history = run(tmp_path, epochs=4, patches_per_epoch=10)  # batches of 8 and 2
    rates = [row["lr"] for row in history]
    assert rates == sorted(rates, reverse=True)
    assert len(set(rates)) == 4
    assert rates[-1] == pytest.approx(0.0, abs=1e-12)


def test_the_best_checkpoint_is_the_epoch_with_the_best_validation_f1(tmp_path):
    history = run(tmp_path, epochs=6, patches_per_epoch=24, lr=1e-2)
    top = max(row["val_f1"] for row in history)
    assert top > min(row["val_f1"] for row in history)  # the epochs really differ
    first_best = next(row for row in history if row["val_f1"] == top)
    _, info = load_checkpoint(tmp_path / "best.pt")
    assert info["epoch"] == first_best["epoch"]
    assert info["val_f1"] == pytest.approx(top)
    assert info["val_threshold"] == pytest.approx(first_best["val_threshold"])


def test_a_checkpoint_rebuilds_the_model_it_came_from(tmp_path):
    run(tmp_path, epochs=2, model_config={"base": 4, "blocks": 2, "fusion": "concat"})
    model, info = load_checkpoint(tmp_path / "epoch_002.pt")
    assert model.config == {"base": 4, "blocks": 2, "fusion": "concat", "prior": 0.01}
    assert info["epoch"] == 2
    assert info["seed"] == 7
    again, _ = load_checkpoint(tmp_path / "epoch_002.pt")
    a, b = torch.rand(2, 2, 3, SIDE, SIDE, generator=torch.Generator().manual_seed(0)).unbind(0)
    model.eval(), again.eval()
    torch.testing.assert_close(model(a, b), again(a, b))


def test_each_epoch_checkpoint_holds_the_weights_of_its_own_epoch(tmp_path):
    run(tmp_path, epochs=3)
    first, _ = load_checkpoint(tmp_path / "epoch_001.pt")
    last, _ = load_checkpoint(tmp_path / "epoch_003.pt")
    final, _ = load_checkpoint(tmp_path / "last.pt")
    differs = any(
        not torch.equal(p, q)
        for p, q in zip(first.state_dict().values(), last.state_dict().values())
    )
    assert differs
    for p, q in zip(last.state_dict().values(), final.state_dict().values()):
        torch.testing.assert_close(p, q)


def test_two_runs_with_the_same_seed_are_identical_and_a_new_seed_is_not(tmp_path):
    first = run(tmp_path / "a", epochs=2)
    second = run(tmp_path / "b", epochs=2)
    other = run(tmp_path / "c", epochs=2, seed=8)
    assert [r["train_loss"] for r in first] == pytest.approx([r["train_loss"] for r in second])
    assert [r["train_loss"] for r in first] != pytest.approx([r["train_loss"] for r in other])


def test_an_interrupted_run_that_is_resumed_ends_exactly_where_a_straight_run_ends(
    tmp_path,
):
    straight = run(tmp_path / "straight", epochs=4)
    run(tmp_path / "split", epochs=4, epochs_this_run=2)  # the session ends after 2 epochs
    resumed = run(tmp_path / "split", epochs=4, resume=True)
    assert len(resumed) == 4
    for a, b in zip(straight, resumed):
        assert a["train_loss"] == pytest.approx(b["train_loss"], rel=1e-5)
        assert a["val_f1"] == pytest.approx(b["val_f1"], abs=1e-9)
        assert a["lr"] == pytest.approx(b["lr"], abs=1e-12)
    end_a, _ = load_checkpoint(tmp_path / "straight" / "last.pt")
    end_b, _ = load_checkpoint(tmp_path / "split" / "last.pt")
    for p, q in zip(end_a.state_dict().values(), end_b.state_dict().values()):
        torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)


def test_resuming_a_finished_run_changes_nothing(tmp_path):
    first = run(tmp_path, epochs=2)
    again = run(tmp_path, epochs=2, resume=True)
    assert again == first


def test_resuming_with_nothing_saved_starts_from_scratch(tmp_path):
    history = run(tmp_path, epochs=2, resume=True)
    assert [row["epoch"] for row in history] == [1, 2]


def test_a_run_started_without_resume_does_not_pick_up_an_old_one(tmp_path):
    run(tmp_path, epochs=2)
    again = run(tmp_path, epochs=2)  # resume is off: a fresh run, the old files are replaced
    assert [row["epoch"] for row in again] == [1, 2]


@pytest.mark.parametrize(
    ("change", "name"),
    [
        ({"lr": 1e-3}, "lr"),
        ({"model_config": {**MODEL, "fusion": "diff"}}, "model_config"),
        ({"batch_size": 4}, "batch_size"),
        ({"epochs": 5}, "epochs"),
        ({"seed": 1}, "seed"),
        ({"weight_decay": 0.5}, "weight_decay"),
        ({"patches_per_epoch": 8}, "patches_per_epoch"),
        ({"loss_config": {"gamma": 1.0}}, "loss_config"),
        ({"bins": 100}, "bins"),
    ],
)
def test_resuming_with_other_settings_is_refused_and_the_message_names_them(
    tmp_path, change, name
):
    run(tmp_path, epochs=4, epochs_this_run=1)
    with pytest.raises(ValueError, match=name):
        run(tmp_path, **{"epochs": 4, **change, "resume": True})


def test_every_draw_comes_from_the_patches_asked_for_and_the_epoch_has_the_size_asked_for(
    tmp_path,
):
    train = ToySet(24, "train", seed=1)
    run(tmp_path, train=train, epochs=2, patches_per_epoch=10)
    assert len(train.seen) == 20


def test_each_epoch_draws_different_patches_but_a_repeated_run_draws_the_same(tmp_path):
    first, second = ToySet(24, "train", seed=1), ToySet(24, "train", seed=1)
    run(tmp_path / "a", train=first, epochs=2, patches_per_epoch=12)
    run(tmp_path / "b", train=second, epochs=2, patches_per_epoch=12)
    assert first.seen == second.seen
    assert first.seen[:12] != first.seen[12:]


def test_a_positive_share_of_one_draws_only_patches_with_a_new_building(tmp_path):
    train = ToySet(24, "train", seed=1)
    positives = {i for i, flag in enumerate(train.flags()) if flag}
    assert 0 < len(positives) < len(train)
    run(
        tmp_path,
        train=train,
        epochs=2,
        positive_share=1.0,
        positive_flags=train.flags(),
    )
    assert set(train.seen) <= positives


def test_a_positive_share_needs_the_flags(tmp_path):
    with pytest.raises(ValueError, match="positive_flags"):
        run(tmp_path, positive_share=0.5)


def test_validation_reads_every_patch_once_per_epoch(tmp_path):
    val = ToySet(12, "val", seed=2)
    run(tmp_path, val=val, epochs=3)
    assert val.seen == list(range(12)) * 3


def test_the_test_areas_are_refused_for_training_and_for_validation(tmp_path):
    with pytest.raises(ValueError, match="test"):
        run(tmp_path / "a", train=ToySet(8, "test"))
    with pytest.raises(ValueError, match="test"):
        run(tmp_path / "b", val=ToySet(8, "test"))


def test_mixed_precision_is_harmless_where_there_is_no_gpu(tmp_path):
    plain = run(tmp_path / "a", epochs=2)
    mixed = run(tmp_path / "b", epochs=2, amp=True)
    assert [r["train_loss"] for r in mixed] == pytest.approx([r["train_loss"] for r in plain])


@pytest.mark.parametrize(
    "bad", [{"epochs": 0}, {"batch_size": 0}, {"patches_per_epoch": 0}, {"lr": 0.0}]
)
def test_nonsense_settings_are_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        run(tmp_path, **bad)


def test_a_tie_on_validation_keeps_the_earlier_epoch(tmp_path, monkeypatch):
    def flat(model, dataset, **options):
        row = {"f1": 0.5, "precision": 0.5, "recall": 0.5, "iou": 0.3, "threshold": 0.4}
        return {"by_area": {}, "curve": [row], "best": row}

    monkeypatch.setattr(train_module, "score_model", flat)
    run(tmp_path, epochs=3)
    _, info = load_checkpoint(tmp_path / "best.pt")
    assert info["epoch"] == 1


def test_the_training_loss_of_an_epoch_is_the_mean_per_patch_not_per_batch(tmp_path, monkeypatch):
    calls = []

    class Stub:
        def __init__(self, **options):
            pass

        focal_weight = dice_weight = gamma = alpha = smooth = 1.0

        def __call__(self, logits, target, ignore):
            calls.append(1)
            return logits.mean() * 0 + float(len(calls) * 2 - 1)  # 1.0 then 3.0

    monkeypatch.setattr(train_module, "ChangeLoss", Stub)
    history = run(tmp_path, epochs=1, patches_per_epoch=10, batch_size=8)  # batches of 8 and 2
    assert history[0]["train_loss"] == pytest.approx((1.0 * 8 + 3.0 * 2) / 10)


def test_the_gradients_of_one_batch_do_not_leak_into_the_next(tmp_path, monkeypatch):
    seen = []

    class Mean:
        def __init__(self, **options):
            pass

        focal_weight = dice_weight = gamma = alpha = smooth = 1.0

        def __call__(self, logits, target, ignore):
            return logits.mean()  # its gradient on the final bias is exactly 1, every batch

    class Spy(torch.optim.AdamW):
        def step(self, *args, **kwargs):
            seen.append(self.param_groups[0]["params"][-1].grad.clone())
            return super().step(*args, **kwargs)

    monkeypatch.setattr(train_module, "ChangeLoss", Mean)
    monkeypatch.setattr(
        train_module,
        "make_optimizer",
        lambda model, lr, weight_decay: Spy(model.parameters(), lr=lr),
    )
    run(tmp_path, epochs=1, patches_per_epoch=24, batch_size=8)
    assert len(seen) == 3
    for gradient in seen:
        torch.testing.assert_close(gradient, torch.ones_like(gradient))


def test_a_save_that_dies_half_way_leaves_the_old_file_untouched(tmp_path, monkeypatch):
    run(tmp_path, epochs=1)
    target = tmp_path / "last.pt"
    before = target.read_bytes()
    real_save = torch.save

    def dying_save(payload, path):
        real_save({"half": True}, path)
        raise OSError("the session was killed")

    monkeypatch.setattr(train_module.torch, "save", dying_save)
    with pytest.raises(OSError):
        train_module._save(target, {"anything": 1})
    assert target.read_bytes() == before


def test_epochs_this_run_never_goes_past_the_planned_number_of_epochs(tmp_path):
    history = run(tmp_path, epochs=3, epochs_this_run=10)
    assert [row["epoch"] for row in history] == [1, 2, 3]


def test_the_command_line_describes_its_options():
    app = typer.Typer()
    app.command()(main)
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for option in ("--epochs", "--fusion", "--out-dir", "--resume", "--positive-share"):
        assert option in result.output


def test_the_history_row_copies_each_score_of_the_best_threshold_into_its_own_column(
    tmp_path, monkeypatch
):
    row = {"f1": 0.5, "precision": 0.6, "recall": 0.7, "iou": 0.3, "threshold": 0.4}
    monkeypatch.setattr(
        train_module,
        "score_model",
        lambda model, dataset, **options: {"by_area": {}, "curve": [row], "best": row},
    )
    history = run(tmp_path, epochs=1)
    assert {key: history[0][key] for key in history[0] if key.startswith("val_")} == {
        "val_f1": 0.5,
        "val_precision": 0.6,
        "val_recall": 0.7,
        "val_iou": 0.3,
        "val_threshold": 0.4,
    }


class RecordedDataset:
    """Stands in for `PatchDataset` and remembers how it was built."""

    made = []

    def __init__(self, split, **options):
        self.split = split
        RecordedDataset.made.append((split, options))

    def __len__(self):
        return 3

    def flags(self):
        return [True, False, True]


def invoke(monkeypatch, tmp_path, *arguments):
    RecordedDataset.made = []
    monkeypatch.setattr(train_module, "PatchDataset", RecordedDataset)
    monkeypatch.setattr(train_module, "fit", lambda *a, **k: [{"epoch": 1}])
    app = typer.Typer()
    app.command()(main)
    return CliRunner().invoke(app, ["--out-dir", str(tmp_path), *arguments])


def test_the_command_line_hands_the_data_locations_to_both_datasets(monkeypatch, tmp_path):
    result = invoke(
        monkeypatch,
        tmp_path,
        "--images-dir",
        "/data/images",
        "--changes-dir",
        "/data/changes",
        "--expected-masks",
        "132",
        "--factor",
        "2",
    )
    assert result.exit_code == 0, result.output
    assert [split for split, _ in RecordedDataset.made] == ["train", "val"]
    for _, options in RecordedDataset.made:
        assert options == {
            "images_dir": Path("/data/images"),
            "changes_dir": Path("/data/changes"),
            "expected_masks": 132,
            "factor": 2,
        }


def test_without_options_the_command_line_uses_the_loaders_own_locations(monkeypatch, tmp_path):
    result = invoke(monkeypatch, tmp_path)
    assert result.exit_code == 0, result.output
    for _, options in RecordedDataset.made:
        assert options == {
            "images_dir": IMAGES_DIR,
            "changes_dir": CHANGES_DIR,
            "expected_masks": EXPECTED_MASK_FILES,
            "factor": 1,
        }


class EnlargedSet(ToySet):
    """A toy set that says it was enlarged, as a `PatchDataset` made with `factor=2` does."""

    factor = 2


def test_the_checkpoint_remembers_how_much_the_images_were_enlarged(tmp_path):
    run(
        tmp_path,
        train=EnlargedSet(8, "train", seed=1),
        val=EnlargedSet(8, "val", seed=2),
        epochs=1,
    )
    assert load_checkpoint(tmp_path / "last.pt")[1]["settings"]["factor"] == 2
    run(tmp_path / "plain", epochs=1)
    assert load_checkpoint(tmp_path / "plain" / "last.pt")[1]["settings"]["factor"] == 1


def test_resuming_with_images_enlarged_differently_is_refused(tmp_path):
    run(
        tmp_path,
        train=EnlargedSet(24, "train", seed=1),
        val=EnlargedSet(12, "val", seed=2),
        epochs=4,
        epochs_this_run=1,
    )
    with pytest.raises(ValueError, match="factor"):
        run(tmp_path, epochs=4, resume=True)


def test_training_and_validation_images_must_be_enlarged_the_same_way(tmp_path):
    with pytest.raises(ValueError, match="factor"):
        run(tmp_path, val=EnlargedSet(8, "val", seed=2), epochs=1)


# ---- the hybrid: the same network with a Transformer at the deepest stage ----------------

HYBRID = {**MODEL, "transformer_layers": 1, "transformer_heads": 2}


def test_a_hybrid_learns_to_find_new_squares_on_the_toy_task_too(tmp_path):
    history = run(tmp_path, model_config=HYBRID, epochs=30, patches_per_epoch=24, lr=1e-2)
    assert history[-1]["train_loss"] < 0.5 * history[0]["train_loss"]
    assert history[-1]["val_f1"] > 0.6


def test_a_checkpoint_rebuilds_the_hybrid_it_came_from(tmp_path):
    run(tmp_path, epochs=2, model_config=HYBRID)
    model, info = load_checkpoint(tmp_path / "epoch_002.pt")
    assert model.config == {
        "base": 4,
        "blocks": 1,
        "fusion": "both",
        "prior": 0.01,
        "transformer_layers": 1,
        "transformer_heads": 2,
    }
    assert info["settings"]["model_config"] == model.config
    again, _ = load_checkpoint(tmp_path / "epoch_002.pt")
    a, b = torch.rand(2, 2, 3, SIDE, SIDE, generator=torch.Generator().manual_seed(0)).unbind(0)
    torch.testing.assert_close(model(a, b), again(a, b))


def test_an_interrupted_hybrid_run_that_is_resumed_ends_where_a_straight_run_ends(tmp_path):
    straight = run(tmp_path / "straight", epochs=4, model_config=HYBRID)
    run(tmp_path / "split", epochs=4, epochs_this_run=2, model_config=HYBRID)
    resumed = run(tmp_path / "split", epochs=4, resume=True, model_config=HYBRID)
    for a, b in zip(straight, resumed):
        assert a["train_loss"] == pytest.approx(b["train_loss"], rel=1e-5)
    end_a, _ = load_checkpoint(tmp_path / "straight" / "last.pt")
    end_b, _ = load_checkpoint(tmp_path / "split" / "last.pt")
    for p, q in zip(end_a.state_dict().values(), end_b.state_dict().values()):
        torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)


def test_resuming_a_run_with_the_transformer_switched_on_or_off_is_refused(tmp_path):
    run(tmp_path, epochs=4, epochs_this_run=1)  # started without the Transformer
    with pytest.raises(ValueError, match="model_config"):
        run(tmp_path, epochs=4, resume=True, model_config=HYBRID)


def invoke_and_record_the_model(monkeypatch, tmp_path, *arguments):
    """Run the command line with a fake `fit` and return (result, the model settings it got)."""
    calls = []
    monkeypatch.setattr(train_module, "PatchDataset", RecordedDataset)
    monkeypatch.setattr(train_module, "fit", lambda *a, **k: calls.append(k) or [{"epoch": 1}])
    app = typer.Typer()
    app.command()(main)
    result = CliRunner().invoke(app, ["--out-dir", str(tmp_path), *arguments])
    return result, [call["model_config"] for call in calls]


def test_the_command_line_hands_the_transformer_settings_to_the_model(monkeypatch, tmp_path):
    result, configs = invoke_and_record_the_model(
        monkeypatch, tmp_path, "--transformer-layers", "2", "--transformer-heads", "8"
    )
    assert result.exit_code == 0, result.output
    assert configs == [
        {
            "base": 16,
            "blocks": 1,
            "fusion": "both",
            "transformer_layers": 2,
            "transformer_heads": 8,
        }
    ]


def test_the_command_line_leaves_the_transformer_off_unless_asked(monkeypatch, tmp_path):
    result, configs = invoke_and_record_the_model(monkeypatch, tmp_path)
    assert result.exit_code == 0, result.output
    assert configs[0]["transformer_layers"] == 0  # no option: baseline B3, as before


# ---- augmentation: random flips and quarter turns of the training patches ----------------

REAL_CHANGE_LOSS = train_module.ChangeLoss  # taken before any test swaps it for a recording one
REAL_AUGMENT_BATCH = train_module.augment_batch  # the same, for the augmentation


class MarkedSet(ToySet):
    """A toy set whose ignore mask is read off image a (band 0 above 0.45).

    Together with the change mask, which is read off the brightening from image a to image b,
    it lets a test check that every mask still sits on the pixels it belongs to after the
    patches were moved.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for item in self.items:
            item["ignore"] = item["image_a"][0] > 0.45


def record_training_batches(monkeypatch):
    """Record every training batch as the model and the loss get it. Returns (batches, handle)."""
    inputs, batches = [], []

    def remember(module, args):
        if isinstance(module, SiameseUNet) and module.training:
            inputs.append(args)

    handle = torch.nn.modules.module.register_module_forward_pre_hook(remember)

    class RecordingLoss(REAL_CHANGE_LOSS):
        def forward(self, *args):
            image_a, image_b = inputs[-1]
            change, ignore = args[1], args[2]
            batches.append((image_a.clone(), image_b.clone(), change.clone(), ignore.clone()))
            return super().forward(*args)

    monkeypatch.setattr(train_module, "ChangeLoss", RecordingLoss)
    return batches, handle


def mask_key(mask):
    return tuple(int(value) for value in mask.flatten().tolist())


@pytest.mark.parametrize("augment", [False, True])
def test_the_masks_of_a_training_batch_still_sit_on_the_pixels_they_belong_to(
    tmp_path, monkeypatch, augment
):
    batches, handle = record_training_batches(monkeypatch)
    try:
        run(tmp_path, train=MarkedSet(24, "train", seed=1), augment=augment, epochs=3)
    finally:
        handle.remove()
    assert len(batches) == 3 * 2  # 3 epochs of 2 batches
    for image_a, image_b, change, ignore in batches:
        assert torch.equal(change.bool(), (image_b - image_a)[:, 0] > 0.2)  # dates moved together
        assert torch.equal(ignore, image_a[:, 0] > 0.45)


def test_without_augmentation_the_model_sees_the_patches_as_they_are_and_with_it_moved_ones(
    tmp_path, monkeypatch
):
    train = MarkedSet(24, "train", seed=1)
    originals = {mask_key(item["change"]) for item in train.items}
    seen = {}
    for augment in (False, True):
        batches, handle = record_training_batches(monkeypatch)
        try:
            run(tmp_path / str(augment), train=train, augment=augment, epochs=3)
        finally:
            handle.remove()
        seen[augment] = {mask_key(mask) for _, _, change, _ in batches for mask in change}
    assert seen[False] <= originals
    assert not seen[True] <= originals


def test_augmentation_is_applied_to_every_training_batch_and_never_to_validation(
    tmp_path, monkeypatch
):
    calls = []
    real = train_module.augment_batch
    monkeypatch.setattr(
        train_module, "augment_batch", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    run(tmp_path / "on", augment=True, epochs=3)  # 16 patches per epoch in batches of 8
    assert len(calls) == 3 * 2
    calls.clear()
    run(tmp_path / "off", epochs=3)
    assert calls == []


def test_the_moves_of_an_epoch_depend_on_the_seed_and_the_epoch_only(tmp_path, monkeypatch):
    def seeds_of(seed, name):
        seeds = []
        monkeypatch.setattr(
            train_module,
            "augment_batch",
            lambda tensors, generator: (
                seeds.append(generator.initial_seed()) or REAL_AUGMENT_BATCH(tensors, generator)
            ),
        )
        run(tmp_path / name, augment=True, epochs=3, seed=seed)
        return seeds

    first, again, other = seeds_of(7, "a"), seeds_of(7, "b"), seeds_of(8, "c")
    assert first == again  # a repeated run makes the same moves
    assert len(set(first)) == 3  # a new set of moves every epoch
    assert first[0] == first[1]  # the 2 batches of an epoch share one generator, which moves on
    assert set(first).isdisjoint(other)  # another seed, other moves


def test_a_model_still_learns_the_toy_task_with_augmentation(tmp_path):
    history = run(tmp_path, epochs=30, patches_per_epoch=24, lr=1e-2, augment=True)
    assert history[-1]["train_loss"] < 0.5 * history[0]["train_loss"]
    assert history[-1]["val_f1"] > 0.6


def test_two_augmented_runs_with_the_same_seed_are_identical_and_a_new_seed_is_not(tmp_path):
    first = run(tmp_path / "a", epochs=2, augment=True)
    second = run(tmp_path / "b", epochs=2, augment=True)
    other = run(tmp_path / "c", epochs=2, augment=True, seed=8)
    assert [r["train_loss"] for r in first] == pytest.approx([r["train_loss"] for r in second])
    assert [r["train_loss"] for r in first] != pytest.approx([r["train_loss"] for r in other])


def test_augmenting_changes_what_is_learned_compared_with_not_augmenting(tmp_path):
    plain = run(tmp_path / "plain", epochs=2)
    moved = run(tmp_path / "moved", epochs=2, augment=True)
    assert [r["train_loss"] for r in plain] != pytest.approx([r["train_loss"] for r in moved])


def test_an_interrupted_augmented_run_that_is_resumed_ends_where_a_straight_run_ends(tmp_path):
    straight = run(tmp_path / "straight", epochs=4, augment=True)
    run(tmp_path / "split", epochs=4, epochs_this_run=2, augment=True)
    resumed = run(tmp_path / "split", epochs=4, resume=True, augment=True)
    assert len(resumed) == 4
    for a, b in zip(straight, resumed):
        assert a["train_loss"] == pytest.approx(b["train_loss"], rel=1e-5)
        assert a["val_f1"] == pytest.approx(b["val_f1"], abs=1e-9)


def test_resuming_with_augmentation_switched_on_or_off_is_refused(tmp_path):
    run(tmp_path / "plain", epochs=4, epochs_this_run=1)
    with pytest.raises(ValueError, match="augment"):
        run(tmp_path / "plain", epochs=4, resume=True, augment=True)
    run(tmp_path / "moved", epochs=4, epochs_this_run=1, augment=True)
    with pytest.raises(ValueError, match="augment"):
        run(tmp_path / "moved", epochs=4, resume=True)


def test_the_checkpoint_says_augmentation_was_on_only_when_it_was(tmp_path):
    run(tmp_path / "on", epochs=1, augment=True)
    run(tmp_path / "off", epochs=1)
    assert load_checkpoint(tmp_path / "on" / "last.pt")[1]["settings"]["augment"] is True
    # no entry when off, so a run saved before augmentation existed can still be resumed
    assert "augment" not in load_checkpoint(tmp_path / "off" / "last.pt")[1]["settings"]


def invoke_and_record_the_training_options(monkeypatch, tmp_path, *arguments):
    """Run the command line with a fake `fit` and return (result, the options it was given)."""
    calls = []
    monkeypatch.setattr(train_module, "PatchDataset", RecordedDataset)
    monkeypatch.setattr(train_module, "fit", lambda *a, **k: calls.append(k) or [{"epoch": 1}])
    app = typer.Typer()
    app.command()(main)
    result = CliRunner().invoke(app, ["--out-dir", str(tmp_path), *arguments])
    return result, calls


def test_the_command_line_switches_augmentation_on_when_asked_and_leaves_it_off_otherwise(
    monkeypatch, tmp_path
):
    result, calls = invoke_and_record_the_training_options(monkeypatch, tmp_path, "--augment")
    assert result.exit_code == 0, result.output
    assert calls[0]["augment"] is True
    result, calls = invoke_and_record_the_training_options(monkeypatch, tmp_path)
    assert result.exit_code == 0, result.output
    assert calls[0]["augment"] is False
