"""Draw training patches so that enough of them contain a new building.

New buildings cover only about 0.2% of the pixels of a tile, so a model can look good by
predicting "nothing new" everywhere. Oversampling shows it patches with new buildings more
often. A patch is POSITIVE when it holds at least one new-building pixel that is not ignored.

Use this for training only. Validation and test must use every patch once, so that their
scores reflect the real proportion of new buildings.
"""

import numpy as np

from geochange.patches import PATCH, TILE, cut_patch, patch_corners

# Share of the drawn training patches that are positive, or None for no oversampling (every
# patch has the same chance). Measured on the 1,301 train pairs (gaps 3 and 6): 63% of their
# 20,816 patches already hold a new-building pixel, so a share of 0.5 would REDUCE the
# positives. The imbalance is at pixel level (0.2% of the pixels), which the loss function
# handles. Oversampling is therefore off by default. To try it, give a share above the natural
# one and compare on the validation areas, never on the test areas.
POSITIVE_SHARE = None


def contains_new_building(change, ignore, min_pixels=1):
    """True when at least `min_pixels` pixels are new building and are not ignored.

    `change` is a change mask (1 = new building) and `ignore` a Boolean ignore mask (True =
    ignore) of the same shape. Raises TypeError if `ignore` is not Boolean, because `~` on a
    0 / 255 mask would flip its bits, and ValueError if the shapes differ.
    """
    change = np.asarray(change)
    ignore = np.asarray(ignore)
    if ignore.dtype != bool:
        raise TypeError(f"The ignore mask must be Boolean, got {ignore.dtype}.")
    if change.shape != ignore.shape:
        raise ValueError(f"Mask shapes {change.shape} and {ignore.shape} do not match.")
    return int(np.count_nonzero((change == 1) & ~ignore)) >= min_pixels


def positive_flags(change, ignore, tile=TILE, patch=PATCH, min_pixels=1):
    """Flag every patch of a tile: True when it is positive, in the order of `patch_corners`.

    Both masks must already be padded to `tile` x `tile`. Raises ValueError otherwise.
    """
    if np.shape(change) != (tile, tile):
        raise ValueError(f"The masks must be {tile} x {tile}, got {np.shape(change)}.")
    return [
        contains_new_building(
            cut_patch(change, row, column, patch),
            cut_patch(ignore, row, column, patch),
            min_pixels,
        )
        for row, column in patch_corners(tile, patch)
    ]


def sampling_weights(is_positive, positive_share=POSITIVE_SHARE):
    """Return one weight per candidate patch, adding up to 1.

    With `positive_share` None every patch has the same weight (no oversampling). Otherwise,
    drawn with these weights, the positive patches make up `positive_share` of the draws on
    average. The weight is shared equally inside each group, so no patch is favoured within
    its group. Raises ValueError if there are no patches, if the share is outside 0 to 1, or
    if a group that the share asks for is empty.
    """
    flags = np.asarray(is_positive, dtype=bool)
    if flags.size == 0:
        raise ValueError("There are no candidate patches to draw from.")
    if positive_share is None:
        return np.full(flags.size, 1 / flags.size)
    n_positive = int(flags.sum())
    n_negative = flags.size - n_positive
    if not 0 <= positive_share <= 1:
        raise ValueError(f"The positive share must lie between 0 and 1, got {positive_share}.")
    if positive_share > 0 and n_positive == 0:
        raise ValueError("A positive share was asked for, but no patch is positive.")
    if positive_share < 1 and n_negative == 0:
        raise ValueError("A share below 1 was asked for, but no patch is negative.")
    weights = np.zeros(flags.size)
    if n_positive:
        weights[flags] = positive_share / n_positive
    if n_negative:
        weights[~flags] = (1 - positive_share) / n_negative
    return weights


def draw_patches(is_positive, n_draws, positive_share=POSITIVE_SHARE, *, seed):
    """Return `n_draws` indices into the list of candidate patches, drawn with replacement.

    With replacement, because positive patches are fewer than the draws asked for and must be
    shown more than once. The seed is required, so a run can always be repeated. Use a new
    seed for each epoch (for example the base seed plus the epoch number), or every epoch
    would show the same patches.
    """
    weights = sampling_weights(is_positive, positive_share)
    rng = np.random.default_rng(seed)
    return rng.choice(weights.size, size=n_draws, replace=True, p=weights)
