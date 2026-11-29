import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from geochange.images import normalise, read_rgb


def write_image(path, bands):
    """Write a fake image: a GeoTIFF that holds `bands` (bands x rows x columns)."""
    bands = np.asarray(bands, dtype=np.uint8)
    count, rows, columns = bands.shape
    transform = from_origin(0, rows, 1, 1)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=rows,
        width=columns,
        count=count,
        dtype="uint8",
        transform=transform,
    ) as dst:
        dst.write(bands)
    return path


def test_read_rgb_keeps_the_three_colour_bands_and_drops_the_alpha_band(tmp_path):
    bands = np.stack([np.full((2, 3), value) for value in (10, 20, 30, 255)])
    image = read_rgb(write_image(tmp_path / "rgba.tif", bands))
    assert image.shape == (3, 2, 3)
    assert image.dtype == np.uint8
    assert np.array_equal(image, bands[:3])


def test_read_rgb_accepts_an_image_that_has_only_three_bands(tmp_path):
    bands = np.stack([np.full((2, 3), value) for value in (10, 20, 30)])
    assert np.array_equal(read_rgb(write_image(tmp_path / "rgb.tif", bands)), bands)


def test_read_rgb_refuses_an_image_with_fewer_than_three_bands(tmp_path):
    path = write_image(tmp_path / "grey.tif", np.zeros((1, 2, 3)))
    with pytest.raises(ValueError, match="bands"):
        read_rgb(path)


def test_normalise_divides_by_255():
    image = np.array([[[0, 255], [51, 255]]], dtype=np.uint8)
    expected = np.array([[[0.0, 1.0], [0.2, 1.0]]], dtype=np.float32)
    assert np.allclose(normalise(image), expected)


def test_normalise_gives_float32_values_from_0_to_1_in_the_same_shape():
    image = np.arange(256, dtype=np.uint8).reshape(1, 16, 16)
    scaled = normalise(image)
    assert scaled.shape == image.shape
    assert scaled.dtype == np.float32
    assert scaled.min() == 0.0
    assert scaled.max() == 1.0


def test_normalise_does_not_change_the_image_it_is_given():
    image = np.full((3, 2, 2), 255, dtype=np.uint8)
    normalise(image)
    assert image.dtype == np.uint8
    assert (image == 255).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint16, np.int64])
def test_normalise_refuses_anything_but_8_bit_images(dtype):
    # An image that is already scaled would be shrunk a second time, silently.
    with pytest.raises(TypeError):
        normalise(np.ones((3, 2, 2), dtype=dtype))
