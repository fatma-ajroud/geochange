import numpy as np
import pytest

from geochange.enlarge import enlarge_image, enlarge_mask
from geochange.loader import (
    build_change_masks,
    change_path,
    check_mask_files,
    count_mask_files,
)
from toy import (
    PATCH,
    PER_TILE,
    TILE,
    build_data,
    expected_change,
    expected_ignore,
    expected_image,
    open_dataset,
    stitch,
    toy_pairs,
    write_tif,
    write_toy_area,
)


@pytest.fixture
def paths(tmp_path):
    return build_data(tmp_path)


# --- what the dataset serves ----------------------------------------------------------------


def test_there_is_one_example_per_patch_of_every_pair(paths):
    assert len(open_dataset(paths)) == 2 * PER_TILE


def test_an_example_holds_two_images_two_masks_and_where_it_came_from(paths):
    item = open_dataset(paths)[0]
    assert item["image_a"].shape == item["image_b"].shape == (3, PATCH, PATCH)
    assert item["image_a"].dtype == item["image_b"].dtype == np.float32
    assert item["change"].shape == (PATCH, PATCH) and item["change"].dtype == np.uint8
    assert item["ignore"].shape == (PATCH, PATCH) and item["ignore"].dtype == bool
    assert (item["area"], item["earlier"], item["later"]) == ("A", "2018_01", "2018_04")
    assert (item["row"], item["column"]) == (0, 0)


def test_the_second_pair_follows_the_first(paths):
    item = open_dataset(paths)[PER_TILE]
    assert (item["earlier"], item["later"]) == ("2018_02", "2018_05")


@pytest.mark.parametrize("pair, earlier, later", [(0, 1, 4), (1, 2, 5)])
def test_the_patches_of_a_pair_put_back_together_are_the_two_scaled_images(
    paths, pair, earlier, later
):
    dataset = open_dataset(paths)
    shape = (TILE, TILE)
    assert np.allclose(stitch(dataset, pair, "image_a"), expected_image(earlier, shape))
    assert np.allclose(stitch(dataset, pair, "image_b"), expected_image(later, shape))


@pytest.mark.parametrize("pair", [0, 1])
def test_the_change_mask_marks_the_buildings_new_in_that_pair(paths, pair):
    assert np.array_equal(stitch(open_dataset(paths), pair, "change"), expected_change(pair))


@pytest.mark.parametrize("pair", [0, 1])
def test_a_pixel_flagged_on_either_date_is_ignored(paths, pair):
    ignore = stitch(open_dataset(paths), pair, "ignore")
    assert np.array_equal(ignore, expected_ignore(pair, (TILE, TILE)))


def test_the_strip_added_to_a_short_image_is_ignored_and_empty(tmp_path):
    shape = (TILE, TILE - 1)  # one column short, like 371 real images
    dataset = open_dataset(build_data(tmp_path, shape))
    ignore = stitch(dataset, 0, "ignore")
    assert np.array_equal(ignore, expected_ignore(0, shape))
    assert ignore[:, -1].all()
    image = stitch(dataset, 0, "image_a")
    assert np.allclose(image, expected_image(1, shape))
    assert (image[:, :, -1] == 0).all()
    assert (stitch(dataset, 0, "change")[:, -1] == 0).all()


def test_enlarging_enlarges_the_images_with_blending_and_the_masks_by_copying(paths):
    plain, big = open_dataset(paths), open_dataset(paths, factor=2)
    for index in (0, PER_TILE + 3):
        a, b = plain[index], big[index]
        assert b["image_a"].shape == (3, 2 * PATCH, 2 * PATCH)
        assert np.allclose(b["image_a"], enlarge_image(a["image_a"], 2))
        assert np.allclose(b["image_b"], enlarge_image(a["image_b"], 2))
        assert np.array_equal(b["change"], enlarge_mask(a["change"], 2))
        assert np.array_equal(b["ignore"], enlarge_mask(a["ignore"], 2))
        assert (b["row"], b["column"]) == (a["row"], a["column"])


# --- safety checks ---------------------------------------------------------------------------


def test_a_wrong_number_of_cloud_mask_files_is_refused(paths):
    # A missing mask file means "nothing ignored", so clouds would silently count as valid.
    with pytest.raises(ValueError, match="mask files"):
        open_dataset(paths, expected_masks=3)


def test_count_mask_files_counts_the_tif_files_of_every_area(tmp_path):
    for area, names in {"A": ["1.tif", "2.tif"], "B": ["3.tif", "notes.txt"], "C": []}.items():
        folder = tmp_path / area / "UDM_masks"
        folder.mkdir(parents=True)
        for name in names:
            (folder / name).write_bytes(b"")
    assert count_mask_files(tmp_path) == 3
    check_mask_files(tmp_path, expected=3)
    with pytest.raises(ValueError, match="mask files"):
        check_mask_files(tmp_path, expected=4)


def test_a_missing_image_is_refused_when_the_dataset_is_built(paths):
    (paths["images_dir"] / "A" / "images" / "global_monthly_2018_04_mosaic_A.tif").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        open_dataset(paths)


@pytest.mark.parametrize("which", ["past the end", "negative"])
def test_an_index_outside_the_dataset_is_refused(paths, which):
    dataset = open_dataset(paths)
    index = len(dataset) if which == "past the end" else -1
    with pytest.raises(IndexError):
        dataset[index]


def test_changing_an_example_does_not_change_the_next_one(paths):
    dataset = open_dataset(paths)
    first = {key: np.copy(value) for key, value in dataset[0].items() if hasattr(value, "shape")}
    spoilt = dataset[0]
    for key in first:
        spoilt[key][...] = 1
    again = dataset[0]
    for key, value in first.items():
        assert np.array_equal(again[key], value)


@pytest.mark.parametrize("cache_size", [1, 8])
def test_each_pair_keeps_its_own_arrays_when_pairs_are_read_in_turn(paths, cache_size):
    dataset = open_dataset(paths, cache_size=cache_size)
    for pair in (0, 1, 0):
        later = (4, 5)[pair]
        assert np.array_equal(stitch(dataset, pair, "change"), expected_change(pair))
        assert np.allclose(stitch(dataset, pair, "image_b"), expected_image(later, (TILE, TILE)))
        assert len(dataset._cache) <= cache_size  # the cache never grows past its limit


def test_the_size_of_the_cache_does_not_change_the_results(paths):
    big, small = open_dataset(paths, cache_size=8), open_dataset(paths, cache_size=1)
    for index in [0, PER_TILE, 1, PER_TILE + 1, 2, 0]:  # jumping between pairs
        a, b = big[index], small[index]
        for key in a:
            assert np.array_equal(a[key], b[key])


def test_a_cache_of_less_than_one_pair_is_refused(paths):
    with pytest.raises(ValueError, match="cache_size"):
        open_dataset(paths, cache_size=0)


# --- change masks drawn once and saved --------------------------------------------------------


def test_build_change_masks_saves_one_image_sized_mask_per_pair(tmp_path):
    shape = (TILE, TILE - 1)  # saved masks are as big as the image, the padding comes later
    toy = write_toy_area(tmp_path, shape)
    pairs = toy_pairs(toy)
    changes = tmp_path / "changes"
    assert build_change_masks(pairs, toy["images_dir"], toy["labels_dir"], changes) == 2
    names = sorted(path.name for path in (changes / "A").iterdir())
    assert names == ["2018_01_to_2018_04.npz", "2018_02_to_2018_05.npz"]  # no temporary files
    for number, (area, earlier, later) in enumerate(pairs):
        with np.load(change_path(changes, area, earlier, later)) as stored:
            assert np.array_equal(
                stored["change"], expected_change(number)[: shape[0], : shape[1]]
            )
            assert stored["change"].dtype == np.uint8


def test_build_change_masks_does_not_redo_masks_that_already_exist(tmp_path):
    toy = write_toy_area(tmp_path)
    args = (toy_pairs(toy), toy["images_dir"], toy["labels_dir"], tmp_path / "changes")
    assert build_change_masks(*args) == 2
    assert build_change_masks(*args) == 0
    assert build_change_masks(*args, skip_existing=False) == 2


def test_build_change_masks_draws_only_the_masks_that_are_missing(tmp_path):
    # An interrupted build is resumed by running it again: finished masks stay as they are.
    toy = write_toy_area(tmp_path)
    pairs = toy_pairs(toy)
    args = (toy["images_dir"], toy["labels_dir"], tmp_path / "changes")
    assert build_change_masks(pairs[:1], *args) == 1
    assert build_change_masks(pairs, *args) == 1


def test_build_change_masks_builds_only_the_pairs_it_is_given(tmp_path):
    toy = write_toy_area(tmp_path)
    pairs = toy_pairs(toy)
    changes = tmp_path / "changes"
    assert build_change_masks(pairs[:1], toy["images_dir"], toy["labels_dir"], changes) == 1
    assert change_path(changes, *pairs[0]).exists()
    assert not change_path(changes, *pairs[1]).exists()


def test_a_missing_change_mask_is_refused_when_the_dataset_is_built(paths):
    change_path(paths["changes_dir"], "A", (2018, 2), (2018, 5)).unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        open_dataset(paths)


def test_a_change_mask_that_does_not_fit_its_image_is_refused(paths):
    stale = change_path(paths["changes_dir"], "A", (2018, 1), (2018, 4))
    np.savez_compressed(stale, change=np.zeros((3, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="change mask"):
        open_dataset(paths)[0]


# --- masks and patch flags, without reading any image -------------------------------------------


@pytest.mark.parametrize("pair", [0, 1])
def test_masks_of_a_pair_are_its_padded_change_and_ignore_masks(paths, pair):
    change, ignore = open_dataset(paths).masks(pair)
    assert np.array_equal(change, expected_change(pair))
    assert np.array_equal(ignore, expected_ignore(pair, (TILE, TILE)))


def test_masks_of_a_short_image_keep_the_padding_strip_ignored(tmp_path):
    shape = (TILE, TILE - 1)
    change, ignore = open_dataset(build_data(tmp_path, shape)).masks(0)
    assert change.shape == ignore.shape == (TILE, TILE)
    assert np.array_equal(ignore, expected_ignore(0, shape))


def test_masks_do_not_need_the_image_files(paths):
    dataset = open_dataset(paths)
    for image in (paths["images_dir"] / "A" / "images").glob("*.tif"):
        image.unlink()
    change, _ = dataset.masks(1)
    assert np.array_equal(change, expected_change(1))


def test_flags_mark_the_patches_that_hold_a_new_building(paths):
    # Patch order is (0,0), (0,4), (4,0), (4,4). Pair 0 has building 2 in the last patch.
    # Pair 1 has building 3 in the third patch as well.
    flags = open_dataset(paths).flags()
    assert flags == [False, False, False, True, False, False, True, True]


def test_flags_need_at_least_min_pixels_new_building_pixels(paths):
    dataset = open_dataset(paths)
    assert dataset.flags(min_pixels=4) == dataset.flags()  # every toy building has 4 pixels
    assert not any(dataset.flags(min_pixels=5))


def test_flags_do_not_count_new_building_pixels_that_are_ignored(paths):
    udm = np.zeros((TILE, TILE), dtype=np.uint8)
    udm[4:6, 4:6] = 255  # a cloud over the whole of building 2 on month 4
    name = "global_monthly_2018_04_mosaic_A_UDM.tif"
    write_tif(paths["images_dir"] / "A" / "UDM_masks" / name, [udm])
    flags = open_dataset(paths).flags()
    assert flags == [False, False, False, False, False, False, True, True]


def test_flags_agree_with_the_examples_the_dataset_serves(paths):
    dataset = open_dataset(paths)
    served = [
        bool(((item["change"] == 1) & ~item["ignore"]).any())
        for item in (dataset[i] for i in range(len(dataset)))
    ]
    assert dataset.flags() == served
