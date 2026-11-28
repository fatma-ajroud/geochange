"""Pad SpaceNet 7 tiles to a fixed size and cut them into square patches.

A tile is one image of an area: 1,024 x 1,024 pixels, except that 16 areas are one pixel short
on one or both sides. A patch is a small square cut from a tile, the size the model reads.
Every function works on the last two axes (rows, columns), so the same code serves a mask of
shape (rows, columns) and an image of shape (bands, rows, columns).
"""

import numpy as np

TILE = 1024  # side of a full SpaceNet 7 tile, in pixels (dataset paper)
PATCH = 256  # side of a patch, in pixels: our choice, limited by memory


def pad_to_tile(array, tile=TILE, value=0):
    """Pad `array` at the bottom and right up to `tile` x `tile`, on its last two axes.

    Padding at the bottom and right keeps the top-left corner where it is, so every pixel keeps
    its row and column. Use value=0 for images and change masks, and value=True for an ignore
    mask so that the new strip is never counted. Raises ValueError if the array is bigger than
    the tile.
    """
    array = np.asarray(array)
    rows, columns = array.shape[-2:]
    if rows > tile or columns > tile:
        raise ValueError(f"An array of {rows} x {columns} does not fit in a {tile} x {tile} tile.")
    extra_axes = [(0, 0)] * (array.ndim - 2)
    pad_width = extra_axes + [(0, tile - rows), (0, tile - columns)]
    return np.pad(array, pad_width, mode="constant", constant_values=value)


def patch_corners(tile=TILE, patch=PATCH):
    """Return the (row, column) of the top-left corner of every patch, row by row.

    The patches do not overlap and together cover the whole tile, so `tile` must be a whole
    number of patches. Raises ValueError otherwise.
    """
    if tile % patch != 0:
        raise ValueError(
            f"A tile of {tile} pixels is not a whole number of {patch}-pixel patches."
        )
    starts = range(0, tile, patch)
    return [(row, column) for row in starts for column in starts]


def cut_patch(array, row, column, patch=PATCH):
    """Return a copy of the `patch` x `patch` square whose top-left corner is (row, column).

    Cutting works on the last two axes. Use the same corner for both dates and for every mask
    so that they stay aligned. NumPy silently returns a smaller piece when the square sticks
    out of the array, so that case is refused with ValueError. The copy means that changing
    the patch later (for example flipping it) never changes the tile.
    """
    piece = np.asarray(array)[..., row : row + patch, column : column + patch]
    if piece.shape[-2:] != (patch, patch):
        raise ValueError(
            f"The {patch} x {patch} patch at ({row}, {column}) sticks out of the array."
        )
    return piece.copy()
