"""The loss: focal loss plus Dice loss, both blind to the ignored pixels."""

import math

import pytest

torch = pytest.importorskip("torch")

from geochange.modeling.losses import (
    ChangeLoss,
    dice_loss,
    focal_loss,
)

LN2 = math.log(2)


def maps(logits, target, ignore=None):
    """Shape lists of numbers like the loader's batches: logits (B,1,H,W), target (B,H,W)."""
    logits = torch.tensor(logits, dtype=torch.float32)
    target = torch.tensor(target, dtype=torch.uint8)
    if ignore is None:
        ignore = torch.zeros_like(target, dtype=torch.bool)
    else:
        ignore = torch.tensor(ignore, dtype=torch.bool)
    return logits.unsqueeze(1), target, ignore


# ---- focal loss -------------------------------------------------------------------------


def test_focal_loss_of_one_undecided_new_pixel_matches_the_hand_value():
    # logit 0 is p = 0.5. Lin et al.: alpha * (1 - p)^gamma * -log(p) = 0.25 * 0.25 * ln 2
    logits, target, ignore = maps([[[0.0]]], [[[1]]])
    assert focal_loss(logits, target, ignore).item() == pytest.approx(0.25 * 0.25 * LN2)


def test_focal_loss_of_one_undecided_other_pixel_uses_the_other_weight():
    # a negative pixel is weighted by (1 - alpha) = 0.75
    logits, target, ignore = maps([[[0.0]]], [[[0]]])
    assert focal_loss(logits, target, ignore).item() == pytest.approx(0.75 * 0.25 * LN2)


def test_focal_loss_with_gamma_zero_and_alpha_half_is_half_the_cross_entropy():
    logits, target, ignore = maps([[[1.5, -2.0], [0.3, 0.8]]], [[[1, 0], [0, 1]]])
    plain = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], target.float())
    got = focal_loss(logits, target, ignore, gamma=0.0, alpha=0.5)
    assert got.item() == pytest.approx(0.5 * plain.item(), rel=1e-6)


def test_focal_loss_gives_little_weight_to_pixels_that_are_already_right():
    sure, target, ignore = maps([[[8.0]]], [[[1]]])
    unsure = torch.zeros_like(sure)
    easy = focal_loss(sure, target, ignore).item()
    hard = focal_loss(unsure, target, ignore).item()
    assert easy < hard * 1e-4


def test_focal_loss_is_larger_for_a_wrong_answer_than_a_right_one():
    right, target, ignore = maps([[[3.0, -3.0]]], [[[1, 0]]])
    wrong, _, _ = maps([[[-3.0, 3.0]]], [[[1, 0]]])
    assert focal_loss(wrong, target, ignore).item() > focal_loss(right, target, ignore).item()


def test_focal_loss_is_the_mean_over_pixels_that_count():
    logits, target, ignore = maps([[[0.0, 2.0, -1.0, 0.5]]], [[[1, 0, 1, 0]]])
    each = [
        focal_loss(logits[..., i : i + 1], target[..., i : i + 1], ignore[..., i : i + 1]).item()
        for i in range(4)
    ]
    assert focal_loss(logits, target, ignore).item() == pytest.approx(sum(each) / 4, rel=1e-5)


def test_ignored_pixels_do_not_enter_the_focal_loss_or_the_count():
    logits, target, ignore = maps(
        [[[0.0, 2.0, -1.0, 0.5]]], [[[1, 0, 1, 0]]], [[[False, False, True, True]]]
    )
    only_valid = focal_loss(logits[..., :2], target[..., :2], ignore[..., :2])
    assert focal_loss(logits, target, ignore).item() == pytest.approx(only_valid.item())


def test_changing_an_ignored_pixel_changes_neither_the_focal_loss_nor_its_gradient():
    logits, target, ignore = maps([[[0.0, 2.0, -1.0]]], [[[1, 0, 1]]], [[[False, False, True]]])
    logits.requires_grad_()
    focal_loss(logits, target, ignore).backward()
    first = logits.grad.clone()
    assert first[0, 0, 0, 2].item() == 0.0
    other = logits.detach().clone()
    other[..., 2] = 40.0
    assert focal_loss(other, target, ignore).item() == pytest.approx(
        focal_loss(logits.detach(), target, ignore).item()
    )


def test_focal_loss_when_every_pixel_is_ignored_is_zero_with_zero_gradient():
    logits, target, ignore = maps([[[0.3, -0.7]]], [[[1, 0]]], [[[True, True]]])
    logits.requires_grad_()
    loss = focal_loss(logits, target, ignore)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.count_nonzero(logits.grad) == 0


@pytest.mark.parametrize("gamma", [0.0, 0.5, 2.0])
def test_focal_loss_stays_finite_for_huge_scores(gamma):
    # a score of 120 makes 1 - p_t underflow to exactly 0, and 0 ** 0.5 has an infinite slope
    logits, target, ignore = maps([[[120.0, -120.0, 120.0, -120.0]]], [[[0, 1, 1, 0]]])
    logits.requires_grad_()
    loss = focal_loss(logits, target, ignore, gamma=gamma)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


def test_focal_loss_pushes_a_new_pixel_up_and_another_pixel_down():
    logits, target, ignore = maps([[[0.0, 0.0]]], [[[1, 0]]])
    logits.requires_grad_()
    focal_loss(logits, target, ignore).backward()
    assert logits.grad[0, 0, 0, 0].item() < 0  # raising the score lowers the loss
    assert logits.grad[0, 0, 0, 1].item() > 0  # lowering the score lowers the loss


# ---- Dice loss --------------------------------------------------------------------------


def test_dice_loss_of_a_perfect_answer_is_nearly_zero():
    logits, target, ignore = maps([[[30.0, -30.0], [-30.0, 30.0]]], [[[1, 0], [0, 1]]])
    assert dice_loss(logits, target, ignore).item() == pytest.approx(0.0, abs=1e-6)


def test_dice_loss_of_a_completely_wrong_answer_is_nearly_one():
    # 100 new pixels, all missed and 100 false alarms: the smoothing term barely matters
    logits = torch.full((1, 1, 20, 10), -30.0)
    logits[0, 0, 10:] = 30.0
    target = torch.zeros(1, 20, 10, dtype=torch.uint8)
    target[0, :10] = 1
    ignore = torch.zeros(1, 20, 10, dtype=torch.bool)
    assert dice_loss(logits, target, ignore).item() == pytest.approx(1.0, abs=0.01)


def test_dice_loss_matches_the_hand_value():
    # p = 0.5 twice; one new pixel. overlap = 0.5, total = 1 + 1 = 2, smoothing 1:
    # dice = (2 * 0.5 + 1) / (2 + 1) = 2/3, loss = 1/3
    logits, target, ignore = maps([[[0.0, 0.0]]], [[[1, 0]]])
    assert dice_loss(logits, target, ignore).item() == pytest.approx(1 / 3, rel=1e-5)


def test_dice_loss_pools_the_whole_batch_instead_of_averaging_the_images():
    # image 1: 10 new pixels, found. image 2: 10 new pixels, all missed.
    # pooled: dice = (2 * 10 + 1) / (10 + 20 + 1) = 21/31, loss = 10/31.
    # averaged per image it would be (0 + 10/11) / 2 = 0.4545 instead.
    logits = torch.full((2, 1, 1, 10), -30.0)
    logits[0] = 30.0
    target = torch.ones(2, 1, 10, dtype=torch.uint8)
    ignore = torch.zeros(2, 1, 10, dtype=torch.bool)
    assert dice_loss(logits, target, ignore).item() == pytest.approx(10 / 31, rel=1e-4)


def test_dice_loss_is_not_swamped_by_the_many_correct_empty_pixels():
    # 1 new pixel found in 10,000: the loss stays near 0 for the right answer and near 1 for a miss
    target = torch.zeros(1, 100, 100, dtype=torch.uint8)
    target[0, 50, 50] = 1
    ignore = torch.zeros(1, 100, 100, dtype=torch.bool)
    found = torch.full((1, 1, 100, 100), -30.0)
    found[0, 0, 50, 50] = 30.0
    missed = torch.full((1, 1, 100, 100), -30.0)
    assert dice_loss(found, target, ignore).item() < 0.01
    assert dice_loss(missed, target, ignore).item() > 0.4  # the smoothing term keeps it from 1


def test_ignored_pixels_do_not_enter_the_dice_loss():
    logits, target, ignore = maps(
        [[[0.0, 0.0, 9.0, 9.0]]], [[[1, 0, 0, 0]]], [[[False, False, True, True]]]
    )
    only_valid = dice_loss(logits[..., :2], target[..., :2], ignore[..., :2])
    assert dice_loss(logits, target, ignore).item() == pytest.approx(only_valid.item())


def test_dice_loss_when_every_pixel_is_ignored_is_zero_with_zero_gradient():
    logits, target, ignore = maps([[[0.3, -0.7]]], [[[1, 0]]], [[[True, True]]])
    logits.requires_grad_()
    loss = dice_loss(logits, target, ignore)
    loss.backward()
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    assert torch.count_nonzero(logits.grad) == 0


def test_dice_loss_pushes_a_new_pixel_up_and_another_pixel_down():
    logits, target, ignore = maps([[[0.0, 0.0]]], [[[1, 0]]])
    logits.requires_grad_()
    dice_loss(logits, target, ignore).backward()
    assert logits.grad[0, 0, 0, 0].item() < 0
    assert logits.grad[0, 0, 0, 1].item() > 0


def test_dice_loss_stays_finite_for_huge_scores():
    logits, target, ignore = maps([[[120.0, -120.0, 120.0, -120.0]]], [[[0, 1, 1, 0]]])
    logits.requires_grad_()
    loss = dice_loss(logits, target, ignore)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


# ---- both together ----------------------------------------------------------------------


def test_the_combined_loss_is_the_weighted_sum_of_its_two_parts():
    logits, target, ignore = maps([[[0.7, -1.2], [0.1, 2.0]]], [[[1, 0], [1, 0]]])
    loss = ChangeLoss(focal_weight=2.0, dice_weight=3.0)(logits, target, ignore)
    expected = 2.0 * focal_loss(logits, target, ignore) + 3.0 * dice_loss(logits, target, ignore)
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)


def test_the_combined_loss_passes_gamma_alpha_and_smoothing_on():
    logits, target, ignore = maps([[[0.7, -1.2], [0.1, 2.0]]], [[[1, 0], [1, 0]]])
    loss = ChangeLoss(gamma=1.0, alpha=0.6, smooth=5.0)(logits, target, ignore)
    expected = focal_loss(logits, target, ignore, gamma=1.0, alpha=0.6) + dice_loss(
        logits, target, ignore, smooth=5.0
    )
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)


def test_the_default_combined_loss_adds_the_two_parts_with_weight_one():
    logits, target, ignore = maps([[[0.7, -1.2]]], [[[1, 0]]])
    expected = focal_loss(logits, target, ignore) + dice_loss(logits, target, ignore)
    assert ChangeLoss()(logits, target, ignore).item() == pytest.approx(expected.item(), rel=1e-6)


def test_the_combined_loss_accepts_what_the_loader_hands_over():
    # float32 scores from the network, uint8 labels and bool ignore masks from the DataLoader
    logits = torch.zeros(3, 1, 8, 8, requires_grad=True)
    target = torch.zeros(3, 8, 8, dtype=torch.uint8)
    target[0, 2:4, 2:4] = 1
    ignore = torch.zeros(3, 8, 8, dtype=torch.bool)
    ignore[1] = True
    loss = ChangeLoss()(logits, target, ignore)
    loss.backward()
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert torch.count_nonzero(logits.grad[1]) == 0  # the fully ignored image learns nothing


def test_the_loss_refuses_scores_and_labels_of_different_sizes():
    logits = torch.zeros(2, 1, 8, 8)
    target = torch.zeros(2, 8, 4, dtype=torch.uint8)
    ignore = torch.zeros(2, 8, 4, dtype=torch.bool)
    for loss in (focal_loss, dice_loss, ChangeLoss()):
        with pytest.raises(ValueError, match="shape"):
            loss(logits, target, ignore)


def test_the_loss_refuses_an_ignore_mask_of_a_different_size():
    logits = torch.zeros(2, 1, 8, 8)
    target = torch.zeros(2, 8, 8, dtype=torch.uint8)
    ignore = torch.zeros(2, 8, 4, dtype=torch.bool)
    for loss in (focal_loss, dice_loss, ChangeLoss()):
        with pytest.raises(ValueError, match="shape"):
            loss(logits, target, ignore)


def test_the_loss_refuses_scores_with_more_than_one_channel():
    logits = torch.zeros(2, 2, 8, 8)
    target = torch.zeros(2, 8, 8, dtype=torch.uint8)
    ignore = torch.zeros(2, 8, 8, dtype=torch.bool)
    with pytest.raises(ValueError, match="channel"):
        ChangeLoss()(logits, target, ignore)


def test_the_loss_refuses_a_bad_setting():
    with pytest.raises(ValueError, match="alpha"):
        ChangeLoss(alpha=1.5)
    with pytest.raises(ValueError, match="gamma"):
        ChangeLoss(gamma=-1.0)
    with pytest.raises(ValueError, match="weight"):
        ChangeLoss(focal_weight=-0.5, dice_weight=1.0)
    with pytest.raises(ValueError, match="weight"):
        ChangeLoss(focal_weight=1.0, dice_weight=-0.5)
    with pytest.raises(ValueError, match="weight"):
        ChangeLoss(focal_weight=0.0, dice_weight=0.0)


def test_a_network_that_starts_at_one_percent_has_a_finite_loss_and_gradients_everywhere():
    from geochange.modeling.siamese_unet import SiameseUNet

    torch.manual_seed(0)
    model = SiameseUNet(base=4, fusion="both")
    a, b = torch.rand(2, 2, 3, 16, 16).unbind(0)
    target = torch.zeros(2, 16, 16, dtype=torch.uint8)
    target[:, 4:8, 4:8] = 1
    ignore = torch.zeros(2, 16, 16, dtype=torch.bool)
    loss = ChangeLoss()(model(a, b), target, ignore)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
