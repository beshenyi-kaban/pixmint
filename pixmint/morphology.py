"""Morphological operations.

These work on either binary or grayscale images. For binary images the
expected dtype is ``bool`` or ``uint8`` (with values 0 / non-zero treated as
foreground); for grayscale images, ``uint8``, ``uint16`` or floating-point
arrays are supported.

The structuring element is a 2-D NumPy array of any odd shape; non-zero
values mark "foreground" cells of the SE. Two convenience builders are
provided: :func:`square` and :func:`disk`.
"""

from __future__ import annotations

import numpy as np

from .exceptions import InvalidImageError


# ---------------------------------------------------------------------------
# Structuring elements
# ---------------------------------------------------------------------------


def square(size: int) -> np.ndarray:
    """A solid square structuring element of side ``size`` (must be odd)."""
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    return np.ones((size, size), dtype=np.uint8)


def disk(radius: int) -> np.ndarray:
    """A solid disk structuring element of the given integer radius."""
    if radius < 0:
        raise ValueError("radius must be non-negative")
    n = 2 * radius + 1
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return ((x * x + y * y) <= radius * radius).astype(np.uint8)


# ---------------------------------------------------------------------------
# Core operations
# ---------------------------------------------------------------------------


def _check(img: np.ndarray, se: np.ndarray) -> None:
    if img.ndim != 2:
        raise InvalidImageError("morphology operations require a 2-D image")
    if se.ndim != 2:
        raise InvalidImageError("structuring element must be 2-D")
    if se.shape[0] % 2 == 0 or se.shape[1] % 2 == 0:
        raise InvalidImageError("structuring element must have odd dimensions")


def erode(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Grayscale erosion. For each output pixel, take the minimum of the
    image values under the structuring element.

    The image is padded with the maximum representable value of its dtype, so
    that pixels at the boundary are not artificially eroded.
    """
    _check(img, se)
    kh, kw = se.shape
    pad_y, pad_x = kh // 2, kw // 2
    pad_value = _max_value(img.dtype)
    padded = np.pad(img, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant", constant_values=pad_value)
    out = np.full_like(img, pad_value)
    for j in range(kh):
        for i in range(kw):
            if se[j, i]:
                window = padded[j : j + img.shape[0], i : i + img.shape[1]]
                out = np.minimum(out, window)
    return out


def dilate(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Grayscale dilation. For each output pixel, take the maximum of the
    image values under the structuring element.
    """
    _check(img, se)
    kh, kw = se.shape
    pad_y, pad_x = kh // 2, kw // 2
    padded = np.pad(img, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant", constant_values=0)
    out = np.zeros_like(img)
    for j in range(kh):
        for i in range(kw):
            if se[j, i]:
                window = padded[j : j + img.shape[0], i : i + img.shape[1]]
                out = np.maximum(out, window)
    return out


def opening(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Erosion followed by dilation. Suppresses bright features smaller
    than the structuring element.
    """
    return dilate(erode(img, se), se)


def closing(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Dilation followed by erosion. Suppresses dark features smaller
    than the structuring element.
    """
    return erode(dilate(img, se), se)


def gradient(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Morphological gradient: ``dilate(img) - erode(img)``."""
    d = dilate(img, se).astype(np.int64)
    e = erode(img, se).astype(np.int64)
    diff = d - e
    if img.dtype == np.uint8:
        return np.clip(diff, 0, 255).astype(np.uint8)
    if img.dtype == np.uint16:
        return np.clip(diff, 0, 65535).astype(np.uint16)
    return diff.astype(img.dtype)


def tophat(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Top-hat transform: ``img - opening(img)``. Highlights bright features
    smaller than the structuring element.
    """
    o = opening(img, se).astype(np.int64)
    diff = img.astype(np.int64) - o
    if img.dtype == np.uint8:
        return np.clip(diff, 0, 255).astype(np.uint8)
    if img.dtype == np.uint16:
        return np.clip(diff, 0, 65535).astype(np.uint16)
    return diff.astype(img.dtype)


def blackhat(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Black-hat transform: ``closing(img) - img``. Highlights dark features
    smaller than the structuring element.
    """
    c = closing(img, se).astype(np.int64)
    diff = c - img.astype(np.int64)
    if img.dtype == np.uint8:
        return np.clip(diff, 0, 255).astype(np.uint8)
    if img.dtype == np.uint16:
        return np.clip(diff, 0, 65535).astype(np.uint16)
    return diff.astype(img.dtype)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _max_value(dtype: np.dtype) -> float:
    if dtype == np.uint8:
        return 255
    if dtype == np.uint16:
        return 65535
    if np.issubdtype(dtype, np.floating):
        return 1.0
    if np.issubdtype(dtype, np.integer):
        return np.iinfo(dtype).max
    return 1.0
