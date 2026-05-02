import numpy as np
import pytest

from pixmint import resize


def test_nearest_identity():
    src = np.arange(16, dtype=np.uint8).reshape((4, 4))
    out = resize.resample(src, (4, 4), method="nearest")
    assert (out == src).all()


def test_bilinear_identity():
    src = np.arange(16, dtype=np.uint8).reshape((4, 4))
    out = resize.resample(src, (4, 4), method="bilinear")
    assert (out == src).all()


def test_bicubic_identity():
    src = np.arange(64, dtype=np.uint8).reshape((8, 8))
    out = resize.resample(src, (8, 8), method="bicubic")
    assert np.abs(out.astype(int) - src.astype(int)).max() <= 1


def test_upsample_2x():
    src = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    out = resize.resample(src, (4, 4), method="bilinear")
    assert out.shape == (4, 4)


def test_downsample_2x():
    src = np.arange(16, dtype=np.uint8).reshape((4, 4))
    out = resize.resample(src, (2, 2), method="bilinear")
    assert out.shape == (2, 2)


def test_invalid_method():
    src = np.zeros((4, 4), dtype=np.uint8)
    with pytest.raises(ValueError):
        resize.resample(src, (8, 8), method="lanczos")


def test_color_resample():
    src = np.zeros((10, 10, 3), dtype=np.uint8)
    src[..., 0] = 255
    out = resize.resample(src, (20, 20), method="bilinear")
    assert out.shape == (20, 20, 3)
    assert (out[..., 0] == 255).all()
    assert (out[..., 1] == 0).all()
    assert (out[..., 2] == 0).all()
