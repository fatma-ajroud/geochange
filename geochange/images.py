"""Read satellite images and scale them to numbers a network can learn from.

An image is an array of shape (bands, rows, columns). The SpaceNet 7 images
are 8-bit with four bands: red, green, blue and an alpha band. Only the three
colour bands are used. The alpha band is dropped.

The pixel values are divided by 255, so they run from 0 to 1. Divide after
cutting patches: the values are the same and far less memory is used. If the
images are enlarged later, enlarge the float data this module returns.
"""

import numpy as np
import rasterio

COLOUR_BANDS = 3
MAX_VALUE = 255


def read_rgb(path):
    """Read the red, green and blue bands of an image as a uint8 array (3, rows, columns)."""
    with rasterio.open(path) as src:
        if src.count < COLOUR_BANDS:
            raise ValueError(
                f"{path} has {src.count} bands, but {COLOUR_BANDS} colour bands are needed"
            )
        return src.read(list(range(1, COLOUR_BANDS + 1)))


def normalise(image):
    """Scale an 8-bit image to float32 values from 0 to 1 by dividing by 255."""
    image = np.asarray(image)
    if image.dtype != np.uint8:
        raise TypeError(f"expected an 8-bit (uint8) image, got {image.dtype}")
    return image.astype(np.float32) / MAX_VALUE
