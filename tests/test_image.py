import numpy as np
import pytest

from pixmint import Image, ImageMode
from pixmint.exceptions import InvalidImageError


def test_construct_from_2d():
    arr = np.zeros((10, 20), dtype=np.uint8)
    img = Image(arr)
    assert img.mode == ImageMode.L
    assert img.width == 20
    assert img.height == 10
    assert img.channels == 1


def test_construct_from_rgb():
    arr = np.zeros((10, 20, 3), dtype=np.uint8)
    img = Image(arr)
    assert img.mode == ImageMode.RGB
    assert img.channels == 3


def test_construct_rejects_invalid():
    with pytest.raises(InvalidImageError):
        Image(np.zeros((10, 20, 5), dtype=np.uint8))
    with pytest.raises(InvalidImageError):
        Image(np.zeros((10,), dtype=np.uint8))


def test_get_pixel_grayscale():
    arr = np.arange(25, dtype=np.uint8).reshape((5, 5))
    img = Image(arr)
    assert img.get_pixel(0, 0) == 0
    assert img.get_pixel(4, 4) == 24


def test_set_pixel_rgb():
    img = Image.new((4, 4), mode=ImageMode.RGB)
    img.set_pixel(1, 2, (10, 20, 30))
    assert tuple(img.array[2, 1]) == (10, 20, 30)


def test_crop_preserves_mode():
    arr = np.zeros((10, 20, 3), dtype=np.uint8)
    img = Image(arr)
    cropped = img.crop((2, 3, 8, 7))
    assert cropped.mode == ImageMode.RGB
    assert cropped.channels == 3


def test_pad_constant():
    arr = np.ones((4, 4), dtype=np.uint8)
    img = Image(arr)
    padded = img.pad(2, mode="constant", value=0)
    assert padded.shape == (8, 8)
    assert padded.array[0, 0] == 0
    assert padded.array[3, 3] == 1


def test_new_fill():
    img = Image.new((10, 5), mode=ImageMode.L, fill=7)
    assert img.array.shape == (5, 10)
    assert (img.array == 7).all()
