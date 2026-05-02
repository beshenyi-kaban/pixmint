"""Image thresholding routines.

All routines return an image of the same dtype as the input, with foreground
pixels set to the dtype's max value and background pixels set to 0.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .exceptions import InvalidImageError


def _max_value(dtype: np.dtype) -> float:
    if dtype == np.uint8:
        return 255
    if dtype == np.uint16:
        return 65535
    return 1.0


def fixed(img: np.ndarray, level: float, *, invert: bool = False) -> np.ndarray:
    """Threshold at a fixed level. Pixels strictly greater than ``level`` are
    foreground.
    """
    if img.ndim != 2:
        raise InvalidImageError("threshold expects a single-channel image")
    mx = _max_value(img.dtype)
    mask = img > level
    if invert:
        mask = ~mask
    return np.where(mask, mx, 0).astype(img.dtype)


def percentile(img: np.ndarray, p: float = 50.0, *, invert: bool = False) -> np.ndarray:
    """Threshold at the ``p``-th percentile of pixel intensities."""
    if not 0.0 <= p <= 100.0:
        raise ValueError("percentile must be in [0, 100]")
    level = float(np.percentile(img, p))
    return fixed(img, level, invert=invert)


# ---------------------------------------------------------------------------
# Otsu
# ---------------------------------------------------------------------------


def otsu(img: np.ndarray) -> Tuple[int, np.ndarray]:
    """Otsu's method.

    Returns ``(level, mask)`` where ``level`` is the chosen threshold (in the
    image's dtype range) and ``mask`` is the thresholded image.
    """
    if img.ndim != 2:
        raise InvalidImageError("otsu expects a single-channel image")
    if img.dtype == np.uint8:
        levels = 256
        flat = img.ravel()
    elif img.dtype == np.uint16:
        levels = 65536
        flat = img.ravel()
    else:
        # Quantize float images to 16-bit for the search, then map back.
        flt = np.clip(img, 0.0, 1.0)
        flat = (flt * 65535.0 + 0.5).astype(np.uint16).ravel()
        levels = 65536

    hist = np.bincount(flat, minlength=levels).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0, np.zeros_like(img)

    intensities = np.arange(levels, dtype=np.float64)
    sum_total = (hist * intensities).sum()

    weight_bg = 0.0
    sum_bg = 0.0
    best_var = -1.0
    best_t = 0

    for t in range(levels):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if between > best_var:
            best_var = between
            best_t = t

    if img.dtype == np.uint8:
        level: float = float(best_t)
    elif img.dtype == np.uint16:
        level = float(best_t)
    else:
        level = best_t / 65535.0

    return int(best_t), fixed(img, level)


# ---------------------------------------------------------------------------
# Adaptive (mean) thresholding
# ---------------------------------------------------------------------------


def adaptive_mean(
    img: np.ndarray,
    block_size: int = 15,
    offset: float = 0.0,
    *,
    invert: bool = False,
) -> np.ndarray:
    """Adaptive thresholding by local mean.

    For each pixel ``p``, the threshold is the mean of a ``block_size``
    neighborhood centered on ``p``, minus ``offset``. ``block_size`` must be
    odd.
    """
    if img.ndim != 2:
        raise InvalidImageError("adaptive_mean expects a single-channel image")
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd integer >= 3")
    from .filter import box_blur

    local = box_blur(img.astype(np.float64), block_size)
    mask = img > local - offset
    if invert:
        mask = ~mask
    mx = _max_value(img.dtype)
    return np.where(mask, mx, 0).astype(img.dtype)
