"""Enlarge patches so tiny buildings get more pixels, and bring the scores back afterwards.

Enlarging by a factor makes every side `factor` times longer, so 2 gives 4 times the pixels.
It adds no real detail: new pixels are blends of their neighbours.

An image is blended (bicubic) and must be float32, so enlarge after `normalise`. A mask is
copied pixel by pixel, so it keeps exactly the values it had. Both line up: pixel (r, c) of
the original becomes the block of rows r*factor to r*factor+factor-1 and the same for columns.

The model then predicts on the enlarged grid. `shrink_scores` averages each block back to one
pixel, so scoring happens on the original grid and results stay comparable with no enlargement.

Functions work on the last two axes, like the rest of the package.
"""

import numpy as np
from PIL import Image

FACTOR = 2


def _check_factor(factor):
    if not isinstance(factor, int) or factor < 1:
        raise ValueError(f"factor must be a whole number of at least 1, got {factor!r}")


def enlarge_image(image, factor=FACTOR):
    """Enlarge a float32 image (..., rows, columns) by blending neighbours (bicubic).

    Bicubic blending overshoots at sharp edges, so the result is clipped back to the range of
    the input.
    """
    _check_factor(factor)
    image = np.asarray(image)
    if image.dtype != np.float32:
        raise TypeError(f"expected a float32 image (normalise it first), got {image.dtype}")
    *leading, rows, columns = image.shape
    planes = image.reshape(-1, rows, columns)
    size = (columns * factor, rows * factor)  # Pillow wants (width, height)
    big = np.stack(
        [
            np.asarray(Image.fromarray(plane).resize(size, Image.Resampling.BICUBIC))
            for plane in planes
        ]
    )
    big = np.clip(big, image.min(), image.max())
    return big.reshape(*leading, *big.shape[-2:])


def enlarge_mask(mask, factor=FACTOR):
    """Enlarge a mask (..., rows, columns) by copying each pixel into a factor x factor block."""
    _check_factor(factor)
    mask = np.asarray(mask)
    return np.repeat(np.repeat(mask, factor, axis=-2), factor, axis=-1)


def shrink_scores(scores, factor=FACTOR):
    """Average each factor x factor block of scores (..., rows, columns) into one pixel."""
    _check_factor(factor)
    scores = np.asarray(scores)
    *leading, rows, columns = scores.shape
    if rows % factor or columns % factor:
        raise ValueError(f"size {rows} x {columns} is not divisible by factor {factor}")
    blocks = scores.reshape(*leading, rows // factor, factor, columns // factor, factor)
    return blocks.mean(axis=(-3, -1))
