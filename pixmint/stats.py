"""Image statistics and quality metrics."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .exceptions import InvalidImageError


# ---------------------------------------------------------------------------
# Pixel-wise statistics
# ---------------------------------------------------------------------------


def mean(img: np.ndarray, *, axis: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    """Mean pixel value, computed in float64 to avoid intermediate overflow."""
    return np.asarray(img, dtype=np.float64).mean(axis=axis)


def std(img: np.ndarray, *, axis: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    """Sample standard deviation (``ddof=1``) of pixel values."""
    return np.asarray(img, dtype=np.float64).std(axis=axis, ddof=1)


def variance(img: np.ndarray, *, axis: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    """Sample variance (``ddof=1``) of pixel values."""
    return np.asarray(img, dtype=np.float64).var(axis=axis, ddof=1)


def minmax(img: np.ndarray) -> Tuple[float, float]:
    """Return ``(min, max)`` of an image as Python floats."""
    return float(img.min()), float(img.max())


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared error between two images of the same shape."""
    if a.shape != b.shape:
        raise InvalidImageError("mse: shapes must match")
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    return float(((af - bf) ** 2).mean())


def psnr(a: np.ndarray, b: np.ndarray, *, peak: Optional[float] = None) -> float:
    """Peak signal-to-noise ratio in decibels.

    ``peak`` is the maximum representable pixel value: 255 for ``uint8``,
    65535 for ``uint16``, 1.0 for floating point.
    """
    if peak is None:
        if a.dtype == np.uint8:
            peak = 255.0
        elif a.dtype == np.uint16:
            peak = 65535.0
        else:
            peak = 1.0
    err = mse(a, b)
    if err <= 0:
        return float("inf")
    return 10.0 * np.log10(peak * peak / err)


# ---------------------------------------------------------------------------
# SSIM (single-scale, Gaussian window)
# ---------------------------------------------------------------------------


def ssim(
    a: np.ndarray,
    b: np.ndarray,
    *,
    sigma: float = 1.5,
    K1: float = 0.01,
    K2: float = 0.03,
    peak: Optional[float] = None,
) -> float:
    """Structural Similarity Index between two single-channel images.

    Uses a Gaussian window of width ``radius = ceil(3*sigma)`` (the standard
    Wang et al. reference implementation uses 11x11 with sigma=1.5).
    """
    from .filter import gaussian_blur

    if a.shape != b.shape:
        raise InvalidImageError("ssim: shapes must match")
    if a.ndim != 2:
        raise InvalidImageError("ssim: single-channel images only")

    if peak is None:
        if a.dtype == np.uint8:
            peak = 255.0
        elif a.dtype == np.uint16:
            peak = 65535.0
        else:
            peak = 1.0

    af = a.astype(np.float64)
    bf = b.astype(np.float64)

    mu_a = gaussian_blur(af, sigma)
    mu_b = gaussian_blur(bf, sigma)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = gaussian_blur(af * af, sigma) - mu_a2
    sigma_b2 = gaussian_blur(bf * bf, sigma) - mu_b2
    sigma_ab = gaussian_blur(af * bf, sigma) - mu_ab

    c1 = (K1 * peak) ** 2
    c2 = (K2 * peak) ** 2

    numerator = (2 * mu_ab + c1) * (2 * sigma_ab + c2)
    denominator = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)

    ssim_map = numerator / denominator
    return float(ssim_map.mean())


# ---------------------------------------------------------------------------
# Image entropy
# ---------------------------------------------------------------------------


def entropy(img: np.ndarray) -> float:
    """Shannon entropy of the pixel intensity distribution, in bits.

    For multi-channel images the channels are flattened into a single
    distribution.
    """
    flat = np.asarray(img).ravel()
    if flat.size == 0:
        return 0.0
    if flat.dtype == np.uint8:
        hist = np.bincount(flat, minlength=256).astype(np.float64)
    elif flat.dtype == np.uint16:
        hist = np.bincount(flat, minlength=65536).astype(np.float64)
    else:
        hist, _ = np.histogram(flat, bins=256)
        hist = hist.astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())
