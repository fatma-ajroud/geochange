"""Tests of predict.py: from two images to the map of new buildings, as it was scored."""

import numpy as np
import pytest
import torch
from toy import build_data, open_dataset
from toy_run import MODEL, Difference, Spread, save_run

from geochange.baselines import BINS, pool, score_bins, sweep
from geochange.modeling.predict import (
    flag_pixels,
    load_predictor,
    probability_map,
    read_pair,
)
from geochange.modeling.siamese_unet import SiameseUNet
from geochange.modeling.train import score_model

TILE = 32
PATCH = 16


def random_pair(shape, seed=0):
    rng = np.random.default_rng(seed)
    return tuple(rng.integers(0, 256, size=(3, *shape), dtype=np.uint8) for _ in range(2))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# --- probability_map: every pixel gets the score of its own place ---------------------------


@pytest.mark.parametrize("shape", [(32, 32), (32, 29), (30, 32), (17, 20)])
def test_every_pixel_gets_the_score_of_its_own_place(shape):
    raw_a, raw_b = random_pair(shape)
    got = probability_map(Difference(), raw_a, raw_b, tile=TILE, patch=PATCH)
    want = sigmoid(20 * (raw_b[1] / 255.0 - raw_a[1] / 255.0))
    assert got.shape == shape
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, want, atol=1e-5)


def test_the_two_dates_are_given_to_the_model_in_order():
    raw_a, raw_b = random_pair((32, 32))
    forward = probability_map(Difference(), raw_a, raw_b, tile=TILE, patch=PATCH)
    backward = probability_map(Difference(), raw_b, raw_a, tile=TILE, patch=PATCH)
    np.testing.assert_allclose(forward + backward, 1.0, atol=1e-5)  # sigmoid(x) + sigmoid(-x)
    assert not np.allclose(forward, backward)


def test_the_batch_size_does_not_change_the_scores():
    torch.manual_seed(1)
    model = SiameseUNet(**MODEL).eval()
    raw_a, raw_b = random_pair((32, 32), seed=3)
    one = probability_map(model, raw_a, raw_b, tile=TILE, patch=PATCH, batch_size=1)
    three = probability_map(model, raw_a, raw_b, tile=TILE, patch=PATCH, batch_size=3)
    np.testing.assert_allclose(one, three, atol=1e-5)


def test_the_patches_are_sent_to_the_network_in_batches_of_the_size_asked_for():
    sizes = []

    class Spy(Difference):
        def forward(self, image_a, image_b):
            sizes.append(len(image_a))
            return super().forward(image_a, image_b)

    raw_a, raw_b = random_pair((32, 32))  # 4 patches of 16 x 16
    for batch_size, want in ((1, [1, 1, 1, 1]), (3, [3, 1]), (16, [4])):
        sizes.clear()
        probability_map(Spy(), raw_a, raw_b, tile=TILE, patch=PATCH, batch_size=batch_size)
        assert sizes == want


def test_an_image_that_is_not_8_bit_is_refused_so_it_is_never_scaled_twice():
    raw_a, raw_b = random_pair((32, 32))
    with pytest.raises(TypeError):
        probability_map(Difference(), raw_a / 255.0, raw_b / 255.0, tile=TILE, patch=PATCH)


def test_two_images_of_different_sizes_are_refused():
    raw_a, _ = random_pair((32, 32))
    _, raw_b = random_pair((32, 30))
    with pytest.raises(ValueError, match="same size"):
        probability_map(Difference(), raw_a, raw_b, tile=TILE, patch=PATCH)


def test_an_image_bigger_than_the_tile_is_refused():
    raw_a, raw_b = random_pair((40, 32))
    with pytest.raises(ValueError):
        probability_map(Difference(), raw_a, raw_b, tile=TILE, patch=PATCH)


def test_scoring_leaves_the_model_in_the_mode_it_was_in_and_builds_no_gradients():
    seen = []

    class Spy(Difference):
        def forward(self, image_a, image_b):
            seen.append(torch.is_grad_enabled())
            return super().forward(image_a, image_b)

    raw_a, raw_b = random_pair((32, 32))
    for mode in (True, False):
        model = Spy().train(mode)
        probability_map(model, raw_a, raw_b, tile=TILE, patch=PATCH)
        assert model.training is mode
    assert seen and not any(seen)


# --- flag_pixels: the frozen bin, and everything above it ------------------------------------


def test_a_pixel_is_flagged_from_the_frozen_bin_upwards():
    k = 868
    score = np.array([(k - 0.5) / BINS, (k + 0.5) / BINS, 0.999, 1.0, 0.0])
    assert flag_pixels(score, k).tolist() == [False, True, True, True, False]


def test_a_score_of_exactly_one_is_flagged_even_for_the_last_bin():
    assert flag_pixels(np.array([1.0, 0.9985]), BINS - 1).tolist() == [True, False]


def test_flagging_uses_the_number_of_bins_it_is_given():
    score = np.array([0.04, 0.05, 0.06])
    assert flag_pixels(score, 1, bins=20).tolist() == [False, True, True]


# --- load_predictor: the weights and the threshold frozen for exactly them -------------------


def test_a_predictor_holds_the_network_and_the_bin_frozen_for_it(tmp_path):
    models, reports = save_run(tmp_path, "run", epoch=3, threshold=0.4)
    predictor = load_predictor("run", models_dir=models, reports_dir=reports)
    assert (predictor.name, predictor.epoch, predictor.threshold) == ("run", 3, 0.4)
    assert (predictor.k, predictor.bins) == (400, BINS)
    assert predictor.model.training is False


def test_a_threshold_frozen_for_another_epoch_is_refused(tmp_path):
    models, reports = save_run(tmp_path, "run", epoch=3, frozen_epoch=4)
    with pytest.raises(ValueError, match="epoch"):
        load_predictor("run", models_dir=models, reports_dir=reports)


def test_a_threshold_frozen_for_another_checkpoint_is_refused(tmp_path):
    models, reports = save_run(tmp_path, "run", frozen_checkpoint="last.pt")
    with pytest.raises(ValueError, match="last.pt"):
        load_predictor("run", models_dir=models, reports_dir=reports)


def test_a_threshold_that_is_not_a_step_of_one_bin_is_refused(tmp_path):
    models, reports = save_run(tmp_path, "run", threshold=0.4005)
    with pytest.raises(ValueError, match="bins"):
        load_predictor("run", models_dir=models, reports_dir=reports)


def test_a_missing_threshold_file_says_how_to_make_it(tmp_path):
    models, reports = save_run(tmp_path, "run")
    (reports / "run" / "run_threshold.json").unlink()
    with pytest.raises(FileNotFoundError, match="geochange.modeling.report"):
        load_predictor("run", models_dir=models, reports_dir=reports)


def test_a_missing_checkpoint_names_the_folder_to_download(tmp_path):
    models, reports = save_run(tmp_path, "run")
    (models / "run" / "best.pt").unlink()
    with pytest.raises(FileNotFoundError, match="models"):
        load_predictor("run", models_dir=models, reports_dir=reports)


def test_a_network_trained_on_enlarged_images_is_refused(tmp_path):
    models, reports = save_run(tmp_path, "run", factor=2)
    with pytest.raises(ValueError, match="enlarged"):
        load_predictor("run", models_dir=models, reports_dir=reports)


# --- predict_pair: the same pixels that the scoring counted ----------------------------------


def test_a_pair_is_read_like_the_loader_reads_it(tmp_path):
    paths = build_data(tmp_path, shape=(TILE, TILE - 1))
    dataset = open_dataset(paths, tile=TILE, patch=PATCH)
    for number, (area, earlier, later) in enumerate(dataset.pairs):
        raw_a, raw_b, ignore = read_pair(paths["images_dir"], area, earlier, later)
        assert raw_a.shape == raw_b.shape == (3, TILE, TILE - 1)
        assert raw_a.dtype == np.uint8
        _, want = dataset.masks(number)
        np.testing.assert_array_equal(ignore, want[:, : TILE - 1])
        item = dataset[number * 4]  # first patch of this pair
        np.testing.assert_allclose(item["image_a"], raw_a[:, :PATCH, :PATCH] / 255.0)
        np.testing.assert_allclose(item["image_b"], raw_b[:, :PATCH, :PATCH] / 255.0)


def test_the_flagged_pixels_are_the_ones_the_scoring_counted(tmp_path):
    torch.manual_seed(0)
    model = Spread(SiameseUNet(**MODEL)).eval()
    shape = (TILE, TILE - 1)
    paths = build_data(tmp_path, shape=shape)
    dataset = open_dataset(paths, tile=TILE, patch=PATCH)
    scored = score_model(model, dataset, batch_size=4)
    scored_tp, scored_fp, scored_fn = sweep(pool(scored["by_area"]))

    maps = []
    for number, (area, earlier, later) in enumerate(dataset.pairs):
        raw_a, raw_b, _ = read_pair(paths["images_dir"], area, earlier, later)
        change, ignore = (mask[:, : shape[1]] for mask in dataset.masks(number))
        probability = probability_map(model, raw_a, raw_b, tile=TILE, patch=PATCH, batch_size=4)
        maps.append((probability, change.astype(bool), ignore))

    every_bin = np.concatenate([score_bins(p[~i]) for p, _, i in maps])
    cuts = sorted({int(k) for k in np.percentile(every_bin, [5, 25, 50, 75, 95])})
    assert len(cuts) >= 3, "the toy scores are too alike to tell two cut-offs apart"
    for k in cuts:
        tp = fp = fn = 0
        for probability, change, ignore in maps:
            flagged = flag_pixels(probability, k) & ~ignore
            tp += int((flagged & change).sum())
            fp += int((flagged & ~change).sum())
            fn += int((~flagged & change & ~ignore).sum())
        assert (tp, fp, fn) == (scored_tp[k], scored_fp[k], scored_fn[k]), k
    assert len({int(scored_fp[k]) for k in cuts}) > 1  # the cut-off really changes the count


def test_a_predictor_flags_a_pair_from_the_files(tmp_path):
    models, reports = save_run(tmp_path, "run", threshold=0.01)
    predictor = load_predictor("run", models_dir=models, reports_dir=reports)
    paths = build_data(tmp_path / "data", shape=(TILE, TILE - 1))
    dataset = open_dataset(paths, tile=TILE, patch=PATCH)
    area, earlier, later = dataset.pairs[0]
    predicted, ignore = predictor.predict_pair(
        paths["images_dir"], area, earlier, later, tile=TILE, patch=PATCH
    )
    raw_a, raw_b, want_ignore = read_pair(paths["images_dir"], area, earlier, later)
    probability = probability_map(predictor.model, raw_a, raw_b, tile=TILE, patch=PATCH)
    assert predicted.dtype == bool and predicted.shape == (TILE, TILE - 1)
    np.testing.assert_array_equal(predicted, score_bins(probability) >= predictor.k)
    np.testing.assert_array_equal(ignore, want_ignore)
