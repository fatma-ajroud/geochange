import numpy as np
import pytest

from geochange.sampling import (
    contains_new_building,
    draw_patches,
    positive_flags,
    sampling_weights,
)


def test_a_patch_with_a_new_building_pixel_is_positive():
    change = np.zeros((4, 4), dtype=np.uint8)
    change[1, 2] = 1
    ignore = np.zeros((4, 4), dtype=bool)
    assert contains_new_building(change, ignore)


def test_a_patch_without_new_building_pixels_is_not_positive():
    change = np.zeros((4, 4), dtype=np.uint8)
    assert not contains_new_building(change, np.zeros((4, 4), dtype=bool))


def test_new_building_pixels_that_are_ignored_do_not_count():
    change = np.zeros((4, 4), dtype=np.uint8)
    change[1, 2] = 1
    ignore = np.zeros((4, 4), dtype=bool)
    ignore[1, 2] = True
    assert not contains_new_building(change, ignore)


def test_min_pixels_sets_how_many_new_building_pixels_a_positive_patch_needs():
    change = np.zeros((4, 4), dtype=np.uint8)
    change[0, 0] = change[0, 1] = 1
    ignore = np.zeros((4, 4), dtype=bool)
    assert contains_new_building(change, ignore, min_pixels=2)
    assert not contains_new_building(change, ignore, min_pixels=3)


def test_positive_flags_follow_the_order_of_the_patch_corners():
    # Corners of an 8 x 8 tile cut in 4 x 4 patches: (0, 0), (0, 4), (4, 0), (4, 4).
    change = np.zeros((8, 8), dtype=np.uint8)
    change[1, 6] = 1  # top-right patch
    change[5, 1] = 1  # bottom-left patch
    ignore = np.zeros((8, 8), dtype=bool)
    assert positive_flags(change, ignore, tile=8, patch=4) == [False, True, True, False]


def test_positive_flags_leave_out_patches_whose_new_pixels_are_all_ignored():
    change = np.zeros((8, 8), dtype=np.uint8)
    change[1, 6] = 1
    change[5, 1] = 1
    ignore = np.zeros((8, 8), dtype=bool)
    ignore[1, 6] = True
    assert positive_flags(change, ignore, tile=8, patch=4) == [False, False, True, False]


def test_weights_give_the_wanted_share_to_the_positive_patches():
    weights = sampling_weights([True, False, False, False], positive_share=0.5)
    assert np.allclose(weights, [0.5, 1 / 6, 1 / 6, 1 / 6])
    assert weights.sum() == pytest.approx(1.0)


def test_weights_follow_a_share_other_than_one_half():
    # At exactly one half the two groups are symmetric, so only another share tells them apart.
    weights = sampling_weights([True, False, False, False], positive_share=0.8)
    assert np.allclose(weights, [0.8, 0.2 / 3, 0.2 / 3, 0.2 / 3])


def test_weights_within_each_group_are_equal():
    weights = sampling_weights([True, True, False, False, False, False], positive_share=0.5)
    assert np.allclose(weights[:2], 0.25)
    assert np.allclose(weights[2:], 0.125)


def test_a_share_of_zero_never_draws_positives_and_a_share_of_one_only_positives():
    flags = [True, False, False]
    assert np.allclose(sampling_weights(flags, positive_share=0.0), [0, 0.5, 0.5])
    assert np.allclose(sampling_weights(flags, positive_share=1.0), [1, 0, 0])


@pytest.mark.parametrize("share", [-0.1, 1.5])
def test_the_share_must_lie_between_0_and_1(share):
    with pytest.raises(ValueError):
        sampling_weights([True, False], positive_share=share)


def test_a_wanted_share_of_positives_needs_at_least_one_positive_patch():
    with pytest.raises(ValueError, match="positive"):
        sampling_weights([False, False], positive_share=0.5)


def test_a_share_below_one_needs_at_least_one_negative_patch():
    with pytest.raises(ValueError, match="negative"):
        sampling_weights([True, True], positive_share=0.5)


def test_the_same_seed_gives_the_same_draws_and_another_seed_gives_other_draws():
    flags = [True] + [False] * 99
    first = draw_patches(flags, 200, positive_share=0.5, seed=495)
    again = draw_patches(flags, 200, positive_share=0.5, seed=495)
    other = draw_patches(flags, 200, positive_share=0.5, seed=496)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_draws_are_valid_indices_and_their_number_is_the_one_asked_for():
    draws = draw_patches([True, False, False], 50, positive_share=0.5, seed=1)
    assert draws.shape == (50,)
    assert draws.min() >= 0 and draws.max() <= 2


def test_about_the_wanted_share_of_the_draws_are_positive():
    # One positive patch among 100: drawn with replacement, it must come up in about half
    # of the 10,000 draws. With a fixed seed this result never changes.
    flags = [True] + [False] * 99
    draws = draw_patches(flags, 10_000, positive_share=0.5, seed=495)
    assert (draws == 0).mean() == pytest.approx(0.5, abs=0.02)


def test_a_patch_with_zero_weight_is_never_drawn():
    draws = draw_patches([True, False, False], 1_000, positive_share=0.0, seed=7)
    assert 0 not in draws


def test_the_ignore_mask_must_be_boolean():
    # A 0 / 255 cloud mask turned into ~ would flip its bits instead of its meaning.
    change = np.ones((4, 4), dtype=np.uint8)
    with pytest.raises(TypeError):
        contains_new_building(change, np.zeros((4, 4), dtype=np.uint8))


def test_change_and_ignore_masks_must_have_the_same_shape():
    with pytest.raises(ValueError):
        contains_new_building(np.ones((4, 4), dtype=np.uint8), np.zeros((4, 5), dtype=bool))


def test_positive_flags_need_a_tile_of_the_expected_size():
    # numpy would silently cut only the top-left 8 x 8 corner of a bigger array.
    change = np.zeros((16, 16), dtype=np.uint8)
    ignore = np.zeros((16, 16), dtype=bool)
    with pytest.raises(ValueError):
        positive_flags(change, ignore, tile=8, patch=4)


def test_without_a_share_every_patch_has_the_same_weight():
    assert np.allclose(sampling_weights([True, False, False, False]), 0.25)
    assert np.allclose(sampling_weights([False, False]), 0.5)


def test_without_a_share_the_draws_keep_the_natural_proportion():
    flags = [True] * 30 + [False] * 70
    draws = draw_patches(flags, 10_000, seed=495)
    assert (draws < 30).mean() == pytest.approx(0.3, abs=0.02)


def test_there_must_be_patches_to_draw_from():
    with pytest.raises(ValueError):
        sampling_weights([])


def test_the_draws_come_in_random_order_not_sorted():
    # an epoch of sorted draws would hand the model batches made of one and the same patch
    draws = draw_patches([True, False] * 10, 100, positive_share=0.5, seed=495)
    assert not np.array_equal(draws, np.sort(draws))
