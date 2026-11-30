import numpy as np
import pytest
from toy import build_data, open_dataset

from geochange.enlarge import enlarge_mask
from geochange.figures import (
    crop_corner,
    curve_figure,
    enlargement_figure,
    example_figure,
    overlay,
    pick_examples,
    survey_figure,
    zoom,
)
from geochange.baselines import baseline
from geochange.survey import pair_statistics

PNG = b"\x89PNG"


@pytest.fixture
def paths(tmp_path):
    return build_data(tmp_path)


# --- overlay: new buildings red, ignored pixels washed blue -----------------------------------


def test_overlay_paints_new_buildings_red_and_leaves_the_rest_alone():
    image = np.full((3, 2, 2), 0.4, dtype=np.float32)
    change = np.array([[1, 0], [0, 0]], dtype=np.uint8)
    out = overlay(image, change, np.zeros((2, 2), dtype=bool))
    assert out.shape == (2, 2, 3)  # a picture: rows, columns, colours
    assert np.allclose(out[0, 0], [1, 0, 0])
    assert np.allclose(out[0, 1], [0.4, 0.4, 0.4])


def test_overlay_washes_ignored_pixels_blue_even_where_a_new_building_stands():
    image = np.full((3, 2, 2), 0.4, dtype=np.float32)
    change = np.array([[0, 0], [0, 1]], dtype=np.uint8)
    ignore = np.array([[False, False], [True, True]])
    out = overlay(image, change, ignore)
    assert np.allclose(out[1, 0], [0.2, 0.2, 0.7])
    assert np.allclose(out[1, 1], [0.2, 0.2, 0.7])  # not counted, so not painted as new


def test_overlay_does_not_change_the_image_it_is_given():
    image = np.full((3, 2, 2), 0.4, dtype=np.float32)
    overlay(image, np.ones((2, 2), dtype=np.uint8), np.zeros((2, 2), dtype=bool))
    assert np.allclose(image, 0.4)


# --- crop_corner: where to zoom in --------------------------------------------------------------


def test_crop_corner_centres_the_crop_on_the_new_buildings_and_keeps_it_inside():
    change = np.zeros((20, 20), dtype=np.uint8)
    change[16:19, 2:5] = 1  # centre (17, 3): a crop of 8 would start at (13, -1)
    assert crop_corner(change, 8) == (12, 0)


def test_crop_corner_takes_the_middle_when_there_is_no_new_building():
    assert crop_corner(np.zeros((20, 20), dtype=np.uint8), 8) == (6, 6)


def test_crop_corner_refuses_a_crop_bigger_than_the_patch():
    with pytest.raises(ValueError, match="size"):
        crop_corner(np.zeros((4, 4), dtype=np.uint8), 5)


# --- the figures are written as PNG files ---------------------------------------------------------


def test_example_figure_writes_a_png(paths, tmp_path):
    out = tmp_path / "pictures" / "example.png"
    example_figure(open_dataset(paths)[3], out)
    assert out.read_bytes().startswith(PNG)


def test_enlargement_figure_writes_a_png(paths, tmp_path):
    out = tmp_path / "enlargement.png"
    plain, big = open_dataset(paths)[3], open_dataset(paths, factor=2)[3]
    enlargement_figure(plain, big, out, size=2)
    assert out.read_bytes().startswith(PNG)


def test_survey_figure_writes_a_png(paths, tmp_path):
    out = tmp_path / "survey.png"
    survey_figure(pair_statistics(open_dataset(paths), thresholds=(1, 10, 50)), out)
    assert out.read_bytes().startswith(PNG)


def test_curve_figure_writes_a_png(paths, tmp_path):
    out = tmp_path / "curves.png"
    result = baseline({"train": open_dataset(paths), "val": open_dataset(paths)}, bins=20)
    chosen = {mode: row["threshold"] for mode, row in result["chosen"].items()}
    curve_figure(result["curves"], chosen, out)
    assert out.read_bytes().startswith(PNG)


# --- pick_examples: which patches to look at ---------------------------------------------------


def test_pick_examples_takes_one_clear_one_small_and_one_empty_patch():
    some = [True, True, False, False, True]  # at least one new pixel
    many = [True, False, False, False, False]  # at least the "clear" number of new pixels
    picked = pick_examples(some, many, seed=1)
    assert picked["clear"] == 0
    assert picked["small"] in (1, 4)
    assert picked["empty"] in (2, 3)


def test_pick_examples_gives_the_same_patches_for_the_same_seed():
    some = [True] * 50 + [False] * 50
    many = [True] * 20 + [False] * 80
    assert pick_examples(some, many, seed=7) == pick_examples(some, many, seed=7)
    assert pick_examples(some, many, seed=7) != pick_examples(some, many, seed=8)


def test_pick_examples_says_which_kind_of_patch_is_missing():
    with pytest.raises(ValueError, match="small"):
        pick_examples([True, False], [True, False], seed=1)  # no patch with only a few pixels


def test_crop_corner_centres_on_the_middle_of_the_new_buildings_when_nothing_pushes_it_back():
    change = np.zeros((30, 30), dtype=np.uint8)
    change[8:11, 10:13] = 1  # middle (9, 11), well inside: no clamping happens
    assert crop_corner(change, 8) == (5, 7)


# --- zoom: the same spot, in original or in enlarged pixels --------------------------------------


def test_zoom_in_the_enlarged_example_covers_the_same_spot_as_in_the_plain_one(paths):
    plain, big = open_dataset(paths)[3], open_dataset(paths, factor=2)[3]
    expected = enlarge_mask(plain["change"][1:3, 1:3], 2)
    assert expected.any() and not expected.all()  # a window with something to tell apart
    image, change, ignore = zoom(big, top=1, left=1, size=2, scale=2)
    assert np.array_equal(change, expected)
    assert image.shape == (3, 4, 4) and ignore.shape == (4, 4)
