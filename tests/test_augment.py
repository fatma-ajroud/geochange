"""Random flips and quarter turns of the training patches (the 8 symmetries of a square)."""

import pytest

torch = pytest.importorskip("torch")

from geochange.modeling.augment import SYMMETRIES, augment_batch, dihedral

SIDE = 4


def grid(side=SIDE):
    """A square whose 16 values are all different, so no symmetry can leave it unchanged."""
    return torch.arange(side * side, dtype=torch.float32).reshape(side, side)


def as_key(tensor):
    return tuple(tensor.flatten().tolist())


# ---- one transform -----------------------------------------------------------------------


def test_there_are_eight_symmetries():
    assert SYMMETRIES == 8


def test_index_zero_leaves_the_patch_as_it_is():
    assert torch.equal(dihedral(grid(), 0), grid())


def test_the_eight_transforms_are_eight_different_arrangements_of_the_same_pixels():
    outputs = [dihedral(grid(), index) for index in range(SYMMETRIES)]
    assert len({as_key(out) for out in outputs}) == SYMMETRIES
    for out in outputs:
        assert torch.equal(
            out.flatten().sort().values, grid().flatten()
        )  # only moved, never changed


def test_every_transform_acts_on_the_last_two_dimensions_only():
    stack = torch.stack([grid(), grid() + 100, grid() + 200])  # three channels
    batch = torch.stack([stack, stack + 1000])  # two samples
    for index in range(SYMMETRIES):
        out = dihedral(batch, index)
        assert out.shape == batch.shape
        for sample in range(2):
            for channel in range(3):
                assert torch.equal(out[sample, channel], dihedral(batch[sample, channel], index))


def test_an_index_outside_zero_to_seven_is_refused():
    for bad in (-1, 8):
        with pytest.raises(ValueError, match="index"):
            dihedral(grid(), bad)


def test_a_patch_that_is_not_square_is_refused():
    with pytest.raises(ValueError, match="square"):
        dihedral(torch.zeros(4, 6), 1)


def test_the_kind_of_number_is_kept_for_images_and_for_both_kinds_of_mask():
    for dtype in (torch.float32, torch.uint8, torch.bool):
        patch = (grid() % 2).to(dtype)
        assert dihedral(patch, 5).dtype == dtype


# ---- a whole batch ------------------------------------------------------------------------


def labelled_batch(size=6):
    """Images, a change mask and an ignore mask that are all read off the same pixel numbers.

    Image a holds the numbers 0..15 of every pixel; image b is image a plus 100; the change mask
    is 1 where the number is a multiple of 3; the ignore mask is True where it is above 11. So
    wherever a transform moves a pixel, the masks can be checked against the images again.
    """
    number = grid()
    image_a = number.expand(size, 1, SIDE, SIDE).clone()
    image_b = image_a + 100
    change = (number % 3 == 0).to(torch.uint8).expand(size, SIDE, SIDE).clone()
    ignore = (number > 11).expand(size, SIDE, SIDE).clone()
    return image_a, image_b, change, ignore


def test_the_masks_stay_on_the_pixels_they_belong_to_and_both_dates_move_together():
    generator = torch.Generator().manual_seed(0)
    image_a, image_b, change, ignore = augment_batch(labelled_batch(40), generator)
    assert torch.equal(image_b, image_a + 100)  # the two dates got the same transform
    assert torch.equal(change, (image_a[:, 0] % 3 == 0).to(torch.uint8))
    assert torch.equal(ignore, image_a[:, 0] > 11)


def test_the_batch_comes_back_with_the_same_shapes_and_kinds():
    batch = labelled_batch()
    out = augment_batch(batch, torch.Generator().manual_seed(0))
    for before, after in zip(batch, out):
        assert before.shape == after.shape and before.dtype == after.dtype


def test_every_sample_of_a_batch_draws_its_own_transform_and_all_eight_get_used():
    out = augment_batch(labelled_batch(200), torch.Generator().manual_seed(0))[0]
    arrangements = {as_key(sample[0]) for sample in out}
    assert len(arrangements) == SYMMETRIES


def test_the_same_seed_makes_the_same_choices_and_another_seed_makes_other_ones():
    first = augment_batch(labelled_batch(30), torch.Generator().manual_seed(1))[0]
    again = augment_batch(labelled_batch(30), torch.Generator().manual_seed(1))[0]
    other = augment_batch(labelled_batch(30), torch.Generator().manual_seed(2))[0]
    assert torch.equal(first, again)
    assert not torch.equal(first, other)


def test_the_generator_moves_on_so_the_next_batch_gets_new_choices():
    generator = torch.Generator().manual_seed(3)
    first = augment_batch(labelled_batch(30), generator)[0]
    second = augment_batch(labelled_batch(30), generator)[0]
    assert not torch.equal(first, second)


def test_tensors_that_do_not_belong_together_are_refused():
    image_a, image_b, change, ignore = labelled_batch(4)
    generator = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError, match="batch"):
        augment_batch((image_a, image_b[:3], change, ignore), generator)
    with pytest.raises(ValueError, match="square"):
        augment_batch((image_a, image_b, change[:, :, :3], ignore), generator)


def test_square_patches_of_different_sizes_are_refused():
    # both are square, so only the comparison between the tensors can notice the difference
    image_a, image_b, change, ignore = labelled_batch(4)
    generator = torch.Generator().manual_seed(0)
    smaller = image_b[:, :, : SIDE - 1, : SIDE - 1]
    with pytest.raises(ValueError, match="same size"):
        augment_batch((image_a, smaller, change, ignore), generator)
