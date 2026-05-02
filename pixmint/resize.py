"""Image resampling: nearest, bilinear, and bicubic.

All resamplers share a common signature:

.. code:: python

    resample(img, size, method="bilinear")

where ``img`` is a 2-D or 3-D NumPy array, ``size`` is ``(width, height)``,
and ``method`` selects the interpolation kernel.

Coordinate convention
---------------------
The mapping from output pixel ``(u, v)`` (column, row) back to a source
position uses *half-pixel centers*: the output pixel ``(u, v)`` samples the
source at::

    src_x = (u + 0.5) * (W_src / W_dst) - 0.5
    src_y = (v + 0.5) * (H_src / H_dst) - 0.5

This is the same convention used by Pillow, OpenCV and scikit-image. It avoids
a half-pixel shift that you get with the naive ``u * scale`` formulation, and
is symmetric under up/downsampling.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .exceptions import InvalidImageError


_VALID_METHODS = ("nearest", "bilinear", "bicubic")


def resample(img: np.ndarray, size: Tuple[int, int], method: str = "bilinear") -> np.ndarray:
    """Resample ``img`` to the given ``(width, height)``."""
    if img.ndim not in (2, 3):
        raise InvalidImageError("resample expects a 2-D or 3-D array")
    if method not in _VALID_METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {_VALID_METHODS}")
    w_dst, h_dst = size
    if w_dst <= 0 or h_dst <= 0:
        raise ValueError("output size must be positive")

    if method == "nearest":
        return _nearest(img, w_dst, h_dst)
    if method == "bilinear":
        return _bilinear(img, w_dst, h_dst)
    return _bicubic(img, w_dst, h_dst)


# ---------------------------------------------------------------------------
# Nearest neighbour
# ---------------------------------------------------------------------------


def _nearest(img: np.ndarray, w_dst: int, h_dst: int) -> np.ndarray:
    h_src, w_src = img.shape[:2]
    sx = w_src / w_dst
    sy = h_src / h_dst
    # Half-pixel centers mapped back to the source grid.
    xs = (np.arange(w_dst) + 0.5) * sx - 0.5
    ys = (np.arange(h_dst) + 0.5) * sy - 0.5
    xi = np.clip(np.floor(xs + 0.5).astype(np.int64), 0, w_src - 1)
    yi = np.clip(np.floor(ys + 0.5).astype(np.int64), 0, h_src - 1)
    return img[np.ix_(yi, xi)] if img.ndim == 2 else img[yi[:, None], xi[None, :]]


# ---------------------------------------------------------------------------
# Bilinear
# ---------------------------------------------------------------------------


def _bilinear(img: np.ndarray, w_dst: int, h_dst: int) -> np.ndarray:
    h_src, w_src = img.shape[:2]
    sx = w_src / w_dst
    sy = h_src / h_dst

    xs = (np.arange(w_dst) + 0.5) * sx - 0.5
    ys = (np.arange(h_dst) + 0.5) * sy - 0.5

    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1

    wx = xs - x0
    wy = ys - y0

    x0c = np.clip(x0, 0, w_src - 1)
    x1c = np.clip(x1, 0, w_src - 1)
    y0c = np.clip(y0, 0, h_src - 1)
    y1c = np.clip(y1, 0, h_src - 1)

    if img.ndim == 2:
        a = img[y0c[:, None], x0c[None, :]].astype(np.float64)
        b = img[y0c[:, None], x1c[None, :]].astype(np.float64)
        c = img[y1c[:, None], x0c[None, :]].astype(np.float64)
        d = img[y1c[:, None], x1c[None, :]].astype(np.float64)
        wxg = wx[None, :]
        wyg = wy[:, None]
    else:
        a = img[y0c[:, None], x0c[None, :], :].astype(np.float64)
        b = img[y0c[:, None], x1c[None, :], :].astype(np.float64)
        c = img[y1c[:, None], x0c[None, :], :].astype(np.float64)
        d = img[y1c[:, None], x1c[None, :], :].astype(np.float64)
        wxg = wx[None, :, None]
        wyg = wy[:, None, None]

    out = (
        a * (1 - wxg) * (1 - wyg)
        + b * wxg * (1 - wyg)
        + c * (1 - wxg) * wyg
        + d * wxg * wyg
    )

    return _cast_back(out, img.dtype)


# ---------------------------------------------------------------------------
# Bicubic
# ---------------------------------------------------------------------------

# Catmull-Rom / "Mitchell" coefficient. Standard image-processing default.
_BICUBIC_A = -0.5


def _cubic_kernel(t: np.ndarray) -> np.ndarray:
    """Catmull-Rom cubic kernel evaluated at distance ``|t|`` from the sample."""
    a = _BICUBIC_A
    t = np.abs(t)
    t2 = t * t
    t3 = t2 * t
    out = np.where(
        t <= 1,
        (a + 2) * t3 - (a + 3) * t2 + 1,
        np.where(
            t < 2,
            a * t3 - 5 * a * t2 + 8 * a * t - 4 * a,
            0.0,
        ),
    )
    return out


def _bicubic(img: np.ndarray, w_dst: int, h_dst: int) -> np.ndarray:
    h_src, w_src = img.shape[:2]
    sx = w_src / w_dst
    sy = h_src / h_dst

    xs = (np.arange(w_dst) + 0.5) * sx - 0.5
    ys = (np.arange(h_dst) + 0.5) * sy - 0.5

    x_floor = np.floor(xs).astype(np.int64)
    y_floor = np.floor(ys).astype(np.int64)

    # Sample 4 taps in each axis: floor-1, floor, floor+1, floor+2.
    tx = xs - x_floor  # in [0, 1)
    ty = ys - y_floor

    # Kernel weights for each tap.
    wx = np.stack(
        [_cubic_kernel(tx + 1), _cubic_kernel(tx), _cubic_kernel(tx - 1), _cubic_kernel(tx - 2)],
        axis=0,
    )  # (4, W_dst)
    wy = np.stack(
        [_cubic_kernel(ty + 1), _cubic_kernel(ty), _cubic_kernel(ty - 1), _cubic_kernel(ty - 2)],
        axis=0,
    )  # (4, H_dst)

    # Normalize so each row of weights sums to 1 (suppresses minor numerical
    # drift; mathematically the Catmull-Rom kernel is already a partition of
    # unity for any t).
    wx /= wx.sum(axis=0, keepdims=True)
    wy /= wy.sum(axis=0, keepdims=True)

    # Build per-tap source indices, clipped to image bounds.
    xs_taps = [np.clip(x_floor + k, 0, w_src - 1) for k in (-1, 0, 1, 2)]
    ys_taps = [np.clip(y_floor + k, 0, h_src - 1) for k in (-1, 0, 1, 2)]

    if img.ndim == 2:
        out = np.zeros((h_dst, w_dst), dtype=np.float64)
    else:
        out = np.zeros((h_dst, w_dst, img.shape[2]), dtype=np.float64)

    for j, yi in enumerate(ys_taps):
        for i, xi in enumerate(xs_taps):
            if img.ndim == 2:
                tap = img[yi[:, None], xi[None, :]].astype(np.float64)
                w = wy[j][:, None] * wx[i][None, :]
            else:
                tap = img[yi[:, None], xi[None, :], :].astype(np.float64)
                w = (wy[j][:, None] * wx[i][None, :])[..., None]
            out += tap * w

    return _cast_back(out, img.dtype)


# ---------------------------------------------------------------------------
# dtype helpers
# ---------------------------------------------------------------------------


def _cast_back(arr: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if dtype == np.uint8:
        return np.clip(arr, 0, 255).astype(np.uint8)
    if dtype == np.uint16:
        return np.clip(arr, 0, 65535).astype(np.uint16)
    return arr.astype(dtype)
