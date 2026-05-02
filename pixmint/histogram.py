"""Histogram analysis and tone-mapping primitives."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .exceptions import InvalidImageError


# ---------------------------------------------------------------------------
# Basic histogram
# ---------------------------------------------------------------------------


def histogram(
    img: np.ndarray,
    bins: int = 256,
    *,
    range: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Compute the histogram of a single-channel image.

    For ``uint8`` images the default range is ``(0, 255)`` and for ``uint16``
    it is ``(0, 65535)``. Floating-point inputs default to ``(0.0, 1.0)``.
    """
    if img.ndim != 2:
        raise InvalidImageError("histogram requires a single-channel image")
    if range is None:
        if img.dtype == np.uint8:
            range = (0, 255)
        elif img.dtype == np.uint16:
            range = (0, 65535)
        else:
            range = (0.0, 1.0)
    hist, _ = np.histogram(img, bins=bins, range=range)
    return hist.astype(np.int64)


def cdf(hist: np.ndarray) -> np.ndarray:
    """Cumulative distribution function of a histogram, normalized to ``[0, 1]``."""
    c = np.cumsum(hist).astype(np.float64)
    total = c[-1]
    if total <= 0:
        return c
    return c / total


# ---------------------------------------------------------------------------
# Histogram equalization
# ---------------------------------------------------------------------------


def equalize(img: np.ndarray) -> np.ndarray:
    """Global histogram equalization on a single-channel image.

    The result has the same dtype as the input and uses the full dynamic range
    of that dtype. Color images should be equalized in a luminance channel
    (e.g. on the Y component of YCbCr) rather than per-channel in RGB.
    """
    if img.ndim != 2:
        raise InvalidImageError("equalize requires a single-channel image")
    if img.dtype == np.uint8:
        levels = 256
    elif img.dtype == np.uint16:
        levels = 65536
    else:
        # Float input: convert to uint16 internally for best precision.
        return _equalize_float(img)

    flat = img.ravel()
    hist = np.bincount(flat, minlength=levels)
    c = np.cumsum(hist).astype(np.float64)
    total = c[-1]
    if total <= 0:
        return img.copy()
    # Normalize CDF to [0, levels - 1].
    lut = (c * (levels - 1) / total).astype(img.dtype)
    return lut[flat].reshape(img.shape)


def _equalize_float(img: np.ndarray) -> np.ndarray:
    """Equalize a float image in [0, 1] by routing through 16-bit."""
    flt = np.clip(img, 0.0, 1.0)
    as16 = (flt * 65535.0 + 0.5).astype(np.uint16)
    eq = equalize(as16)
    return eq.astype(np.float64) / 65535.0


# ---------------------------------------------------------------------------
# Contrast stretching
# ---------------------------------------------------------------------------


def stretch(
    img: np.ndarray,
    low: Optional[float] = None,
    high: Optional[float] = None,
    *,
    percentiles: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Linearly stretch ``[low, high]`` to fill the dtype's range.

    If ``percentiles`` is given (e.g. ``(2, 98)``), ``low`` and ``high`` are
    computed from those percentiles of the data and any explicit ``low`` /
    ``high`` arguments are ignored.
    """
    if img.ndim not in (2, 3):
        raise InvalidImageError("stretch expects a 2-D or 3-D array")
    if percentiles is not None:
        plo, phi = percentiles
        low = float(np.percentile(img, plo))
        high = float(np.percentile(img, phi))
    if low is None or high is None:
        low = float(img.min())
        high = float(img.max())
    if high <= low:
        return img.copy()

    if img.dtype == np.uint8:
        out_max = 255
    elif img.dtype == np.uint16:
        out_max = 65535
    else:
        out_max = 1.0

    flt = (img.astype(np.float64) - low) / (high - low) * out_max
    flt = np.clip(flt, 0, out_max)
    if img.dtype in (np.uint8, np.uint16):
        return flt.astype(img.dtype)
    return flt.astype(img.dtype)


# ---------------------------------------------------------------------------
# CLAHE (contrast-limited adaptive histogram equalization)
# ---------------------------------------------------------------------------


def clahe(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Contrast-Limited Adaptive Histogram Equalization.

    The image is divided into a grid of tiles; each tile is equalized
    independently, with histogram clipping at ``clip_limit`` (per-bin
    fraction of the average). Output is bilinearly interpolated between
    tile transforms to avoid blocky boundaries.

    Currently restricted to 8-bit grayscale input.
    """
    if img.ndim != 2 or img.dtype != np.uint8:
        raise InvalidImageError("clahe currently requires a 2-D uint8 image")
    h, w = img.shape
    th, tw = tile_size
    if th <= 0 or tw <= 0:
        raise ValueError("tile_size must be positive")
    levels = 256

    # Ensure the image is divisible into whole tiles by padding on the right /
    # bottom (mirror padding to keep statistics meaningful).
    pad_h = (-h) % th
    pad_w = (-w) % tw
    padded = np.pad(img, ((0, pad_h), (0, pad_w)), mode="reflect")
    H, W = padded.shape
    n_tiles_y = H // th
    n_tiles_x = W // tw

    # Build per-tile lookup tables.
    luts = np.zeros((n_tiles_y, n_tiles_x, levels), dtype=np.uint8)
    avg = th * tw / levels  # average bin count under uniform distribution
    cap = max(1.0, clip_limit * avg)

    for ty in range(n_tiles_y):
        for tx in range(n_tiles_x):
            tile = padded[ty * th : (ty + 1) * th, tx * tw : (tx + 1) * tw]
            hist = np.bincount(tile.ravel(), minlength=levels).astype(np.float64)
            excess = np.maximum(hist - cap, 0).sum()
            hist = np.minimum(hist, cap)
            hist += excess / levels  # redistribute clipped mass uniformly
            c = np.cumsum(hist)
            total = c[-1] if c[-1] > 0 else 1.0
            luts[ty, tx] = np.clip(c * (levels - 1) / total, 0, 255).astype(np.uint8)

    # Bilinear interpolation between tile LUTs.
    out = np.empty_like(padded)
    for y in range(H):
        # Tile coordinates (continuous): center of tile (ty, tx) sits at
        # (ty + 0.5) * th. Solve for the tile-space coordinate of pixel y.
        fy = (y + 0.5) / th - 0.5
        ty0 = int(np.floor(fy))
        ty1 = ty0 + 1
        wy = fy - ty0
        ty0 = np.clip(ty0, 0, n_tiles_y - 1)
        ty1 = np.clip(ty1, 0, n_tiles_y - 1)
        for x in range(W):
            fx = (x + 0.5) / tw - 0.5
            tx0 = int(np.floor(fx))
            tx1 = tx0 + 1
            wx = fx - tx0
            tx0 = np.clip(tx0, 0, n_tiles_x - 1)
            tx1 = np.clip(tx1, 0, n_tiles_x - 1)
            v = padded[y, x]
            a = luts[ty0, tx0, v]
            b = luts[ty0, tx1, v]
            c = luts[ty1, tx0, v]
            d = luts[ty1, tx1, v]
            out[y, x] = int(
                (1 - wx) * (1 - wy) * a
                + wx * (1 - wy) * b
                + (1 - wx) * wy * c
                + wx * wy * d
            )
    return out[:h, :w]
