"""The loss of the change detector: focal loss plus Dice loss, both blind to ignored pixels.

New buildings are rare: in our patches only about 1 pixel in 1,000 is a new building. A plain
average of the per-pixel errors would be satisfied by answering "nothing changed" everywhere.
Two losses, used together, push against that:

* Focal loss (Lin et al., 2017) is the cross-entropy with each pixel multiplied by
  (1 - p_t)^gamma, where p_t is the probability the network gave to the right answer. A pixel
  that is already right with high confidence counts almost for nothing, so the huge number of
  easy "nothing here" pixels stops drowning the few new-building pixels. `alpha` is a second
  weight, alpha for new-building pixels and 1 - alpha for the others. gamma = 2 and alpha = 0.25
  are the values Lin et al. found best for their detector; we have not tuned them for ours.
* Dice loss (Milletari et al., 2016) is 1 minus the Dice score, 2 x overlap / (predicted + true),
  computed with soft probabilities so it can be differentiated. It measures the overlap of the
  predicted new buildings with the true ones, which is what we care about, and it does not
  change when the number of empty pixels changes. It is computed once over the whole batch, not
  image by image: an image with no new building would otherwise score a perfect 0 or a terrible
  1 depending only on whether the network predicts exactly nothing. The smoothing term (+1 on
  top and bottom) keeps the ratio defined when a batch has no new building at all.

Ignored pixels (cloud, outside the image, ...) are left out of both losses: they add nothing to
the sums and nothing to the count, and they get zero gradient.

Adding the two with weight 1 each is the simplest choice and is ours, not from the papers.
"""

import torch
from torch import nn
import torch.nn.functional as F

TINY = 1e-12  # keeps a power of a probability that underflowed to 0 differentiable


def _prepare(logits, target, ignore):
    """Check the shapes and return float scores (B, H, W), float labels and a float count mask."""
    if logits.dim() != 4 or logits.shape[1] != 1:
        raise ValueError(
            f"the scores must have one channel, shape (batch, 1, rows, columns), "
            f"got {tuple(logits.shape)}"
        )
    scores = logits[:, 0].float()
    if target.shape != scores.shape or ignore.shape != scores.shape:
        raise ValueError(
            f"scores, labels and ignore mask must have the same shape, got "
            f"{tuple(scores.shape)}, {tuple(target.shape)} and {tuple(ignore.shape)}"
        )
    counts = (~ignore.bool()).float()
    return scores, target.float(), counts


def focal_loss(logits, target, ignore, gamma=2.0, alpha=0.25):
    """Mean focal loss over the pixels that are not ignored (0 if there are none)."""
    scores, labels, counts = _prepare(logits, target, ignore)
    cross_entropy = F.binary_cross_entropy_with_logits(scores, labels, reduction="none")
    # 1 - p_t, written with a sigmoid of the signed score so that it does not lose precision
    miss = torch.sigmoid(-(2 * labels - 1) * scores).clamp_min(TINY)
    weight = alpha * labels + (1 - alpha) * (1 - labels)
    per_pixel = weight * miss**gamma * cross_entropy
    return (per_pixel * counts).sum() / counts.sum().clamp_min(1.0)


def dice_loss(logits, target, ignore, smooth=1.0):
    """1 - soft Dice over the whole batch, on the pixels that are not ignored."""
    scores, labels, counts = _prepare(logits, target, ignore)
    probability = torch.sigmoid(scores) * counts
    labels = labels * counts
    overlap = (probability * labels).sum()
    dice = (2 * overlap + smooth) / (probability.sum() + labels.sum() + smooth)
    return 1 - dice


class ChangeLoss(nn.Module):
    """focal_weight x focal loss + dice_weight x Dice loss."""

    def __init__(self, focal_weight=1.0, dice_weight=1.0, gamma=2.0, alpha=0.25, smooth=1.0):
        super().__init__()
        if gamma < 0:
            raise ValueError(f"gamma must be 0 or more, got {gamma}")
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
        if focal_weight < 0 or dice_weight < 0 or focal_weight + dice_weight == 0:
            raise ValueError(
                f"the weights must not be negative and not both zero, got "
                f"{focal_weight} and {dice_weight}"
            )
        self.focal_weight, self.dice_weight = focal_weight, dice_weight
        self.gamma, self.alpha, self.smooth = gamma, alpha, smooth

    def forward(self, logits, target, ignore):
        focal = focal_loss(logits, target, ignore, self.gamma, self.alpha)
        dice = dice_loss(logits, target, ignore, self.smooth)
        return self.focal_weight * focal + self.dice_weight * dice
