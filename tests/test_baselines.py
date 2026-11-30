import numpy as np
import pytest
from toy import build_data, open_dataset, pixels, write_tif

from geochange.baselines import (
    BINS,
    MODES,
    TUNING_SPLITS,
    area_rows,
    baseline,
    best_threshold,
    curve_rows,
    difference_map,
    evaluate,
    pool,
    score_bins,
    scores,
    tally,
    write_table,
)


@pytest.fixture
def paths(tmp_path):
    return build_data(tmp_path)


def flat(value, shape=(3, 16, 16)):
    return np.full(shape, value, dtype=np.float32)


NONE_IGNORED = np.zeros((16, 16), dtype=bool)


# --- difference_map: how different are two dates at each pixel ---------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_two_identical_images_have_no_difference(mode):
    image = np.random.default_rng(0).random((3, 16, 16)).astype(np.float32)
    assert not difference_map(image, image, NONE_IGNORED, mode).any()


def test_the_plain_difference_is_the_mean_over_the_bands_of_the_absolute_change():
    a, b = flat(0.2), flat(0.2)
    b[0] = 0.5  # only the first band changes, by 0.3
    expected = np.full((16, 16), 0.1, dtype=np.float32)  # 0.3 / 3 bands
    got = difference_map(a, b, NONE_IGNORED, "abs")
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, expected, atol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_swapping_the_two_dates_gives_the_same_map(mode):
    rng = np.random.default_rng(1)
    a, b = rng.random((2, 3, 16, 16)).astype(np.float32)
    np.testing.assert_allclose(
        difference_map(a, b, NONE_IGNORED, mode),
        difference_map(b, a, NONE_IGNORED, mode),
        atol=1e-6,
    )


def test_a_brightness_change_of_the_whole_image_stays_in_the_plain_map():
    got = difference_map(flat(0.3), flat(0.4), NONE_IGNORED, "abs")
    np.testing.assert_allclose(got, 0.1, atol=1e-6)


def test_the_matched_map_removes_a_brightness_change_of_the_whole_image():
    got = difference_map(flat(0.3), flat(0.4), NONE_IGNORED, "matched")
    np.testing.assert_allclose(got, 0.0, atol=1e-6)


def test_each_band_is_matched_with_its_own_brightness_change():
    a, b = flat(0.3), flat(0.3)
    for band, shift in enumerate((0.1, 0.2, 0.3)):  # a different shift in every band
        b[band] += shift
    np.testing.assert_allclose(difference_map(a, b, NONE_IGNORED, "matched"), 0.0, atol=1e-6)


def test_a_local_change_survives_the_matching():
    a, b = flat(0.3), flat(0.4)  # the whole image is a little brighter
    b[:, 2:4, 2:4] += 0.4  # and a small block changes a lot
    got = difference_map(a, b, NONE_IGNORED, "matched")
    np.testing.assert_allclose(got[2:4, 2:4], 0.4, atol=1e-6)
    got[2:4, 2:4] = 0
    np.testing.assert_allclose(got, 0.0, atol=1e-6)


def test_ignored_pixels_do_not_take_part_in_the_brightness_matching():
    a, b = flat(0.3), flat(0.4)  # valid pixels: brighter by 0.1
    ignore = np.zeros((16, 16), dtype=bool)
    ignore[:10] = True  # 62% of the pixels are ignored (say, clouds) ...
    b[:, :10] += 0.5  # ... and look completely different
    got = difference_map(a, b, ignore, "matched")
    np.testing.assert_allclose(got[~ignore], 0.0, atol=1e-6)


def test_a_patch_that_is_entirely_ignored_gives_a_finite_map():
    ignore = np.ones((16, 16), dtype=bool)
    got = difference_map(flat(0.3), flat(0.4), ignore, "matched")
    assert np.isfinite(got).all()


def test_the_matched_map_stays_between_0_and_1():
    a = flat(0.0)
    a[:, :, :10] = 1.0  # the first 10 columns go from white to black ...
    b = 1.0 - a  # ... the other 6 from black to white, so the median change is -1
    got = difference_map(a, b, NONE_IGNORED, "matched")
    assert got.min() >= 0.0 and got.max() <= 1.0
    assert got[:, 10:].min() == 1.0  # |+1 - (-1)| = 2 is cut back to 1


def test_an_unknown_mode_is_refused_by_name():
    with pytest.raises(ValueError, match="sharp"):
        difference_map(flat(0.1), flat(0.2), NONE_IGNORED, "sharp")


# --- tally: sort the pixels of a patch into score bins -----------------------------------------


def test_score_bins_put_an_edge_in_the_upper_bin_and_a_score_of_1_in_the_last_bin():
    got = score_bins(np.array([0.0, 0.2, 0.25, 0.49, 0.5, 0.99, 1.0], dtype=np.float32), bins=4)
    assert got.tolist() == [0, 0, 1, 1, 2, 3, 3]


def test_tally_counts_new_building_pixels_and_other_pixels_apart():
    score = np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32)
    change = np.array([[1, 0], [1, 1]], dtype=np.uint8)
    got = tally(score, change, np.zeros((2, 2), dtype=bool), bins=4)
    assert got.tolist() == [[1, 0, 0, 2], [1, 0, 0, 0]]  # row 0: new buildings, row 1: others


def test_tally_leaves_out_ignored_pixels():
    score = np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32)
    change = np.array([[1, 0], [1, 1]], dtype=np.uint8)
    ignore = np.array([[True, False], [False, True]])
    got = tally(score, change, ignore, bins=4)
    assert got.tolist() == [[0, 0, 0, 1], [1, 0, 0, 0]]
    assert got.sum() == (~ignore).sum()


# --- curve_rows: one row per threshold ---------------------------------------------------------


def make_patch(seed=0, bins=20):
    rng = np.random.default_rng(seed)
    score = rng.random((40, 40)).astype(np.float32)
    change = (rng.random((40, 40)) < 0.2).astype(np.uint8)
    ignore = rng.random((40, 40)) < 0.3
    return score, change, ignore, bins


def test_the_curve_matches_a_brute_force_count_at_every_threshold():
    score, change, ignore, bins = make_patch()
    rows = curve_rows(tally(score, change, ignore, bins), "train", "abs")
    assert len(rows) == bins
    truth = (change == 1) & ~ignore
    for k, row in enumerate(rows):
        predicted = (score.astype(np.float64) >= k / bins) & ~ignore
        assert row["threshold"] == pytest.approx(k / bins)
        assert row["tp"] == (predicted & truth).sum()
        assert row["fp"] == (predicted & ~truth).sum()
        assert row["fn"] == (~predicted & truth & ~ignore).sum()


def test_every_threshold_accounts_for_every_new_building_pixel():
    score, change, ignore, bins = make_patch(seed=2)
    rows = curve_rows(tally(score, change, ignore, bins), "train", "abs")
    total = ((change == 1) & ~ignore).sum()
    assert all(row["tp"] + row["fn"] == total for row in rows)


def test_a_higher_threshold_never_flags_more_pixels():
    score, change, ignore, bins = make_patch(seed=3)
    rows = curve_rows(tally(score, change, ignore, bins), "train", "abs")
    flagged = [row["tp"] + row["fp"] for row in rows]
    assert flagged == sorted(flagged, reverse=True)


def test_threshold_zero_flags_everything_and_scores_what_a_do_nothing_guess_scores():
    score, change, ignore, bins = make_patch(seed=4)
    first = curve_rows(tally(score, change, ignore, bins), "val", "matched")[0]
    valid = (~ignore).sum()
    positives = ((change == 1) & ~ignore).sum()
    assert (first["threshold"], first["fn"], first["tp"] + first["fp"]) == (0.0, 0, valid)
    share = positives / valid
    assert first["f1"] == pytest.approx(2 * share / (1 + share))  # F1 of "everything is new"


def test_rows_say_which_split_and_which_mode_they_belong_to():
    row = curve_rows(tally(*make_patch()), "val", "matched")[0]
    assert (row["split"], row["mode"]) == ("val", "matched")
    assert list(row) == [
        "split",
        "mode",
        "threshold",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "iou",
    ]


# --- scores: precision, recall, F1 and IoU from three counts -----------------------------------


def test_scores_from_known_counts():
    got = scores(tp=2, fp=1, fn=3)
    assert got["precision"] == pytest.approx(2 / 3)
    assert got["recall"] == pytest.approx(2 / 5)
    assert got["f1"] == pytest.approx(4 / 8)  # 2 tp / (2 tp + fp + fn)
    assert got["iou"] == pytest.approx(2 / 6)  # tp / (tp + fp + fn)


def test_scores_are_zero_not_nan_when_nothing_is_flagged_or_nothing_is_there():
    for counts in (
        {"tp": 0, "fp": 0, "fn": 0},
        {"tp": 0, "fp": 5, "fn": 0},
        {"tp": 0, "fp": 0, "fn": 4},
    ):
        got = scores(**counts)
        assert all(value == 0 and np.isfinite(value) for value in got.values())


def test_scores_work_on_whole_arrays_at_once():
    got = scores(tp=np.array([2, 0]), fp=np.array([1, 0]), fn=np.array([3, 0]))
    np.testing.assert_allclose(got["f1"], [0.5, 0.0])


# --- best_threshold: the choice made on the validation areas -----------------------------------


def test_best_threshold_is_the_one_with_the_highest_f1():
    rows = [
        {"threshold": 0.1, "f1": 0.2},
        {"threshold": 0.2, "f1": 0.5},
        {"threshold": 0.3, "f1": 0.4},
    ]
    assert best_threshold(rows)["threshold"] == 0.2


def test_best_threshold_takes_the_stricter_one_when_two_tie():
    rows = [
        {"threshold": 0.1, "f1": 0.5},
        {"threshold": 0.2, "f1": 0.5},
        {"threshold": 0.3, "f1": 0.1},
    ]
    assert best_threshold(rows)["threshold"] == 0.2


# --- evaluate: the whole pipeline on the toy area ----------------------------------------------
#
# In the toy area every pixel of month m is 10*m + 3*row + column (+ the band number), so two
# dates 3 months apart differ by 30/255 = 0.1176 at every pixel and in every band: a pure
# brightness change. Pair 0 has 4 new-building pixels and 62 valid pixels, pair 1 has 8 and 64.


def test_the_plain_map_sees_the_brightness_change_everywhere(paths):
    by_area = evaluate(open_dataset(paths), modes=("abs",))["abs"]
    positives, others = pool(by_area)
    bin_ = int(30 / 255 * BINS)  # 117
    assert positives[bin_] == 12 and positives.sum() == 12
    assert others[bin_] == 114 and others.sum() == 114  # 126 valid pixels in all, 12 new


def test_the_matched_map_sees_no_change_at_all_in_the_toy_area(paths):
    by_area = evaluate(open_dataset(paths), modes=("matched",))["matched"]
    positives, others = pool(by_area)
    assert positives[0] == 12 and positives.sum() == 12
    assert others[0] == 114 and others.sum() == 114


def test_evaluate_keeps_one_tally_per_area_and_they_add_up(paths):
    by_area = evaluate(open_dataset(paths), modes=("abs",))["abs"]
    assert list(by_area) == ["A"]
    assert by_area["A"].shape == (2, BINS)
    np.testing.assert_array_equal(pool(by_area), by_area["A"])


def test_pool_adds_the_areas_up():
    one, two = np.ones((2, 5), dtype=np.int64), 2 * np.ones((2, 5), dtype=np.int64)
    np.testing.assert_array_equal(pool({"x": one, "y": two}), 3 * np.ones((2, 5)))


def test_area_rows_score_every_area_at_the_chosen_bin(paths):
    by_area = evaluate(open_dataset(paths), modes=("abs",))["abs"]
    (row,) = area_rows(by_area, k=100)  # a threshold below 0.1176 flags every valid pixel
    assert (row["area"], row["tp"], row["fp"], row["fn"]) == ("A", 12, 114, 0)
    assert row["positive_px"] == 12
    (row,) = area_rows(by_area, k=118)  # a threshold above it flags none
    assert (row["tp"], row["fp"], row["fn"], row["f1"]) == (0, 0, 12, 0.0)


def test_the_tuning_splits_do_not_include_the_test_split():
    assert TUNING_SPLITS == ("train", "val")


# --- baseline: tune on the tuning splits, never on test ----------------------------------------


def test_the_threshold_is_chosen_on_val_and_the_stricter_of_two_equal_ones_wins(paths):
    result = baseline({"train": open_dataset(paths), "val": open_dataset(paths)})
    # plain map: every pixel scores 0.1176, so any threshold up to 0.117 flags every pixel
    assert result["chosen"]["abs"]["threshold"] == pytest.approx(0.117)
    assert result["chosen"]["matched"]["threshold"] == 0.0  # matched: every pixel scores 0


def test_the_threshold_comes_from_val_and_is_then_applied_to_train_too(tmp_path):
    train_paths, val_paths = build_data(tmp_path / "train"), build_data(tmp_path / "val")
    for month in (4, 5):  # in val the later date is 20 levels brighter than in train
        base = pixels(month, (8, 8)) + 20
        bands = [base, base + 1, base + 2, np.full((8, 8), 255)]
        name = f"global_monthly_2018_{month:02d}_mosaic_A.tif"
        write_tif(val_paths["images_dir"] / "A" / "images" / name, bands)
    result = baseline(
        {"train": open_dataset(train_paths), "val": open_dataset(val_paths)}, modes=("abs",)
    )
    # val pairs differ by 50/255 = 0.196 everywhere, train pairs by 30/255 = 0.118
    assert result["chosen"]["abs"]["threshold"] == pytest.approx(0.196)
    train_row = next(row for row in result["areas"] if row["split"] == "train")
    assert (train_row["tp"], train_row["fn"]) == (0, 12)  # 0.196 is above every train score


def test_the_curves_hold_one_row_per_split_mode_and_threshold(paths):
    result = baseline({"train": open_dataset(paths), "val": open_dataset(paths)}, bins=10)
    assert len(result["curves"]) == 2 * len(MODES) * 10
    assert {row["split"] for row in result["curves"]} == {"train", "val"}


def test_every_area_of_every_split_is_scored_at_the_chosen_threshold(paths):
    result = baseline({"train": open_dataset(paths), "val": open_dataset(paths)})
    rows = {(row["split"], row["mode"]): row for row in result["areas"]}
    assert set(rows) == {(s, m) for s in ("train", "val") for m in MODES}
    abs_row = rows[("val", "abs")]
    assert (abs_row["area"], abs_row["tp"], abs_row["fp"], abs_row["fn"]) == ("A", 12, 114, 0)
    assert abs_row["threshold"] == pytest.approx(0.117)


def test_the_test_split_is_refused(paths):
    with pytest.raises(ValueError, match="test"):
        baseline({"val": open_dataset(paths), "test": open_dataset(paths)})


def test_the_validation_split_is_required_because_it_decides_the_threshold(paths):
    with pytest.raises(ValueError, match="val"):
        baseline({"train": open_dataset(paths)})


def test_write_table_saves_the_rows_with_a_header(tmp_path):
    out = tmp_path / "deeper" / "table.csv"
    write_table([{"a": 1, "b": 0.5}, {"a": 2, "b": 0.25}], out)
    assert out.read_text().splitlines() == ["a,b", "1,0.5", "2,0.25"]
