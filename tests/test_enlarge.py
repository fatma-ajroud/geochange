import numpy as np
import pytest

from geochange.enlarge import enlarge_image, enlarge_mask, shrink_scores

BAD_FACTORS = [0, -1, 1.5, "2"]


def centre_of_mass(array):
    """Return the (row, column) average position of the non-zero pixels of a 2-D array."""
    return np.argwhere(array > 0).mean(axis=0)


# --- enlarge_image: blends neighbours, so it works on float data ---------------------------


def test_enlarge_image_multiplies_rows_and_columns_by_the_factor():
    # 4 rows by 5 columns: a mix-up of width and height would show here.
    image = np.zeros((3, 4, 5), dtype=np.float32)
    big = enlarge_image(image, 2)
    assert big.shape == (3, 8, 10)
    assert big.dtype == np.float32


def test_enlarge_image_keeps_rows_and_columns_in_their_place():
    # Values grow along the columns only. A row/column mix-up would turn the picture sideways.
    image = np.tile(np.arange(5, dtype=np.float32) / 10, (1, 4, 1))
    big = enlarge_image(image, 2)
    assert np.allclose(big, big[:, :1, :])
    assert big[0, 0, 0] < big[0, 0, -1]


def test_enlarge_image_keeps_a_flat_image_flat():
    image = np.full((3, 6, 6), 0.3, dtype=np.float32)
    assert np.allclose(enlarge_image(image, 2), 0.3)


def test_enlarge_image_does_not_mix_the_bands():
    image = np.stack([np.full((6, 6), value) for value in (0.2, 0.5, 0.8)]).astype(np.float32)
    big = enlarge_image(image, 2)
    for band, value in zip(big, (0.2, 0.5, 0.8)):
        assert np.allclose(band, value)


def test_enlarge_image_stays_inside_the_range_of_the_input_at_a_sharp_edge():
    # Bicubic blending overshoots at a sharp edge: it would give values below 0 and above 1.
    image = np.zeros((1, 8, 8), dtype=np.float32)
    image[:, :, 4:] = 1.0
    big = enlarge_image(image, 2)
    assert big.min() >= 0.0
    assert big.max() <= 1.0


def test_enlarge_image_lines_up_with_enlarge_mask():
    # One bright pixel and the mask of the same pixel must land on the same spot.
    image = np.zeros((1, 9, 9), dtype=np.float32)
    image[0, 4, 4] = 1.0
    mask = image[0] > 0
    assert np.allclose(
        centre_of_mass(enlarge_image(image, 2)[0]), centre_of_mass(enlarge_mask(mask, 2))
    )
    assert np.allclose(centre_of_mass(enlarge_mask(mask, 2)), (8.5, 8.5))


def test_enlarge_image_with_factor_1_changes_nothing():
    image = np.random.default_rng(0).random((3, 4, 5)).astype(np.float32)
    assert np.allclose(enlarge_image(image, 1), image)


@pytest.mark.parametrize("dtype", [np.uint8, np.float64, np.int64])
def test_enlarge_image_refuses_anything_but_float32(dtype):
    # An 8-bit image would be rounded after blending: normalise it first.
    with pytest.raises(TypeError):
        enlarge_image(np.ones((3, 4, 4), dtype=dtype), 2)


@pytest.mark.parametrize("factor", BAD_FACTORS)
def test_enlarge_image_refuses_a_bad_factor(factor):
    with pytest.raises(ValueError, match="factor"):
        enlarge_image(np.zeros((3, 4, 4), dtype=np.float32), factor)


# --- enlarge_mask: copies pixels, so a mask keeps exactly the values it had -----------------


def test_enlarge_mask_turns_each_pixel_into_a_block():
    mask = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.uint8)
    expected = np.array(
        [
            [1, 1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, 1],
        ],
        dtype=np.uint8,
    )
    assert np.array_equal(enlarge_mask(mask, 2), expected)


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8])
def test_enlarge_mask_keeps_the_type_and_invents_no_new_values(dtype):
    mask = np.array([[1, 0], [0, 1]], dtype=dtype)
    big = enlarge_mask(mask, 3)
    assert big.dtype == dtype
    assert set(np.unique(big).tolist()) == set(np.unique(mask).tolist())
    assert big.sum() == 9 * mask.sum()


def test_enlarge_mask_does_not_change_the_mask_it_is_given():
    mask = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    big = enlarge_mask(mask, 2)
    big[:] = 7
    assert np.array_equal(mask, [[1, 0], [0, 1]])


@pytest.mark.parametrize("factor", BAD_FACTORS)
def test_enlarge_mask_refuses_a_bad_factor(factor):
    with pytest.raises(ValueError, match="factor"):
        enlarge_mask(np.zeros((4, 4), dtype=bool), factor)


# --- shrink_scores: brings model scores back to the original grid ---------------------------


def test_shrink_scores_averages_each_block():
    scores = np.zeros((4, 4), dtype=np.float32)
    scores[:2, :2] = [[1.0, 0.0], [1.0, 1.0]]
    small = shrink_scores(scores, 2)
    assert small.shape == (2, 2)
    assert np.allclose(small, [[0.75, 0.0], [0.0, 0.0]])


@pytest.mark.parametrize("factor", [2, 3])
def test_shrink_scores_undoes_enlarge_mask(factor):
    scores = np.random.default_rng(1).random((2, 5, 7)).astype(np.float32)
    assert np.allclose(shrink_scores(enlarge_mask(scores, factor), factor), scores)


def test_shrink_scores_refuses_a_size_the_factor_does_not_divide():
    with pytest.raises(ValueError, match="divisible"):
        shrink_scores(np.zeros((5, 4), dtype=np.float32), 2)


@pytest.mark.parametrize("factor", BAD_FACTORS)
def test_shrink_scores_refuses_a_bad_factor(factor):
    with pytest.raises(ValueError, match="factor"):
        shrink_scores(np.zeros((4, 4), dtype=np.float32), factor)
