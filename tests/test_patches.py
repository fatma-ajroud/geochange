import numpy as np
import pytest

from geochange.patches import cut_patch, pad_to_tile, patch_corners


def test_padding_adds_zeros_at_the_bottom_and_right():
    image = np.ones((2, 3), dtype=np.uint8)
    expected = np.array([[1, 1, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
    padded = pad_to_tile(image, tile=4)
    assert np.array_equal(padded, expected)
    assert padded.dtype == np.uint8


def test_padding_works_on_an_image_with_bands():
    image = np.ones((3, 2, 3), dtype=np.uint8)
    padded = pad_to_tile(image, tile=4)
    assert padded.shape == (3, 4, 4)
    assert padded[:, :2, :3].all()
    assert padded.sum() == 3 * 2 * 3


def test_padding_an_ignore_mask_with_true_marks_the_new_strip_as_ignored():
    ignore = np.zeros((2, 3), dtype=bool)
    expected = np.array(
        [
            [False, False, False, True],
            [False, False, False, True],
            [True, True, True, True],
            [True, True, True, True],
        ]
    )
    padded = pad_to_tile(ignore, tile=4, value=True)
    assert np.array_equal(padded, expected)
    assert padded.dtype == bool


def test_padding_refuses_an_array_bigger_than_the_tile():
    with pytest.raises(ValueError):
        pad_to_tile(np.zeros((5, 4)), tile=4)


@pytest.mark.parametrize("shape", [(1023, 1024), (1024, 1023), (1023, 1023)])
def test_a_one_pixel_short_spacenet_image_becomes_1024_by_1024(shape):
    image = np.zeros((3, *shape), dtype=np.uint8)
    assert pad_to_tile(image).shape == (3, 1024, 1024)


def test_a_full_tile_gives_sixteen_patches_of_256():
    corners = patch_corners()
    assert len(corners) == 16
    assert corners[0] == (0, 0)
    assert corners[1] == (0, 256)
    assert corners[-1] == (768, 768)


def test_patch_corners_go_row_by_row():
    assert patch_corners(tile=8, patch=4) == [(0, 0), (0, 4), (4, 0), (4, 4)]


def test_a_tile_must_be_a_whole_number_of_patches():
    with pytest.raises(ValueError):
        patch_corners(tile=10, patch=4)


def test_a_patch_is_the_matching_slice_of_the_tile():
    tile = np.arange(64).reshape(8, 8)
    assert np.array_equal(cut_patch(tile, 4, 0, patch=4), tile[4:8, 0:4])


def test_cutting_keeps_the_bands():
    image = np.zeros((3, 8, 8), dtype=np.uint8)
    assert cut_patch(image, 0, 4, patch=4).shape == (3, 4, 4)


def test_a_patch_that_sticks_out_of_the_tile_is_refused():
    # NumPy alone would silently return only 2 rows here.
    with pytest.raises(ValueError):
        cut_patch(np.zeros((8, 8)), 6, 0, patch=4)


def test_changing_a_patch_does_not_change_the_tile():
    tile = np.zeros((8, 8), dtype=np.uint8)
    patch = cut_patch(tile, 0, 0, patch=4)
    patch[:] = 1
    assert tile.sum() == 0


def test_all_patches_together_rebuild_the_tile_exactly_once():
    tile = np.arange(64).reshape(8, 8)
    rebuilt = np.zeros_like(tile)
    for row, column in patch_corners(tile=8, patch=4):
        rebuilt[row : row + 4, column : column + 4] = cut_patch(tile, row, column, patch=4)
    assert np.array_equal(rebuilt, tile)
