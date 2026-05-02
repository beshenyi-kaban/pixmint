import numpy as np
import pytest

from pixmint import filter as flt


def test_gaussian_kernel_normalized():
    k = flt.gaussian_kernel_1d(1.5)
    assert pytest.approx(k.sum()) == 1.0


def test_gaussian_kernel_symmetric():
    k = flt.gaussian_kernel_1d(2.0)
    assert np.allclose(k, k[::-1])


def test_box_blur_constant():
    src = np.full((10, 10), 100, dtype=np.uint8)
    out = flt.box_blur(src, size=3)
    # Constant input -> approximately constant output.
    assert np.abs(out.astype(int) - 100).max() <= 1


def test_gaussian_blur_constant():
    src = np.full((10, 10), 50, dtype=np.uint8)
    out = flt.gaussian_blur(src, sigma=1.0)
    assert np.abs(out.astype(int) - 50).max() <= 1


def test_convolve2d_identity():
    src = np.arange(25, dtype=np.uint8).reshape((5, 5))
    k = np.zeros((3, 3))
    k[1, 1] = 1
    out = flt.convolve2d(src, k)
    assert (out == src).all()


def test_sobel_zero_on_flat():
    src = np.full((10, 10), 100, dtype=np.uint8)
    gx = flt.sobel_x(src)
    gy = flt.sobel_y(src)
    assert (gx == 0).all()
    assert (gy == 0).all()


def test_laplacian_zero_on_flat():
    src = np.full((10, 10), 100, dtype=np.uint8)
    out = flt.laplacian(src)
    assert (out == 0).all()
