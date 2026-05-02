import numpy as np
import pytest

from pixmint import color


def test_rgb_to_gray_uint8_constant():
    src = np.full((4, 4, 3), 128, dtype=np.uint8)
    out = color.rgb_to_gray(src)
    assert out.shape == (4, 4)
    assert out.dtype == np.uint8
    assert (out == 128).all()


def test_rgb_to_hsv_red():
    src = np.array([[[255, 0, 0]]], dtype=np.uint8)
    hsv = color.rgb_to_hsv(src)
    assert pytest.approx(hsv[0, 0, 0]) == 0.0
    assert pytest.approx(hsv[0, 0, 1]) == 1.0
    assert pytest.approx(hsv[0, 0, 2]) == 1.0


def test_rgb_to_hsv_green():
    src = np.array([[[0, 255, 0]]], dtype=np.uint8)
    hsv = color.rgb_to_hsv(src)
    assert pytest.approx(hsv[0, 0, 0]) == 120.0


def test_rgb_to_hsv_blue():
    src = np.array([[[0, 0, 255]]], dtype=np.uint8)
    hsv = color.rgb_to_hsv(src)
    assert pytest.approx(hsv[0, 0, 0]) == 240.0


def test_hsv_rgb_roundtrip():
    rng = np.random.RandomState(42)
    src = rng.randint(0, 256, size=(4, 4, 3)).astype(np.uint8)
    hsv = color.rgb_to_hsv(src)
    rgb = color.hsv_to_rgb(hsv)
    # Round-trip is lossy due to dtype changes, but should be close.
    assert np.allclose(rgb, src.astype(np.float32) / 255.0, atol=2e-2)


def test_ycbcr_roundtrip():
    rng = np.random.RandomState(0)
    src = rng.randint(0, 256, size=(8, 8, 3)).astype(np.uint8)
    ycc = color.rgb_to_ycbcr(src)
    rgb = color.ycbcr_to_rgb(ycc)
    # Allow a few LSBs of error from dtype quantization.
    assert np.abs(rgb.astype(int) - src.astype(int)).max() <= 4


def test_srgb_linear_roundtrip():
    src = np.linspace(0, 1, 256).reshape(16, 16)
    lin = color.srgb_to_linear(src)
    out = color.linear_to_srgb(lin)
    assert np.allclose(src, out, atol=1e-6)


def test_lab_roundtrip():
    rng = np.random.RandomState(0)
    src = rng.rand(4, 4, 3).astype(np.float64)
    lab = color.rgb_to_lab(src)
    rgb = color.lab_to_rgb(lab)
    assert np.allclose(src, rgb, atol=1e-6)
