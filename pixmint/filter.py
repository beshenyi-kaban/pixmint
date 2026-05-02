"""Convolution-based filters.

The core primitive is :func:`convolve2d` which applies a 2-D kernel to every
channel of an image. Higher-level helpers (Gaussian blur, Sobel, Laplacian,
box blur) are thin wrappers built on top.

All operations preserve dtype: ``uint8`` in / ``uint8`` out, etc. Callers
working with high-precision intermediate state should pass float arrays.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .exceptions import InvalidImageError


# ---------------------------------------------------------------------------
# Padding
# ---------------------------------------------------------------------------


_PAD_MODES = {
    "zero": "constant",
    "edge": "edge",
    "reflect": "reflect",
    "wrap": "wrap",
}


def _pad(img: np.ndarray, ky: int, kx: int, mode: str) -> np.ndarray:
    if mode not in _PAD_MODES:
        raise ValueError(f"unknown pad mode {mode!r}")
    np_mode = _PAD_MODES[mode]
    if img.ndim == 2:
        pad_width = ((ky, ky), (kx, kx))
    else:
        pad_width = ((ky, ky), (kx, kx), (0, 0))
    if np_mode == "constant":
        return np.pad(img, pad_width, mode=np_mode, constant_values=0)
    return np.pad(img, pad_width, mode=np_mode)


# ---------------------------------------------------------------------------
# Convolution
# ---------------------------------------------------------------------------


def convolve2d(
    img: np.ndarray,
    kernel: np.ndarray,
    *,
    mode: str = "edge",
) -> np.ndarray:
    """Convolve ``img`` with a 2-D kernel.

    The kernel is treated as a true convolution kernel: it is flipped along
    both axes before being applied. (Pass an already-flipped kernel if you
    have a "correlation" kernel and want the cross-correlation operation.)
    Kernel dimensions must be odd.
    """
    if kernel.ndim != 2:
        raise InvalidImageError("convolve2d kernel must be 2-D")
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise InvalidImageError("convolve2d kernel must have odd dimensions")
    if img.ndim not in (2, 3):
        raise InvalidImageError("convolve2d expects a 2-D or 3-D array")

    # True convolution: flip the kernel.
    k = kernel[::-1, ::-1].astype(np.float64)
    pad_y = kh // 2
    pad_x = kw // 2

    padded = _pad(img.astype(np.float64), pad_y, pad_x, mode)
    h, w = img.shape[:2]

    if img.ndim == 2:
        out = np.zeros((h, w), dtype=np.float64)
        for j in range(kh):
            for i in range(kw):
                out += k[j, i] * padded[j : j + h, i : i + w]
    else:
        c = img.shape[2]
        out = np.zeros((h, w, c), dtype=np.float64)
        for j in range(kh):
            for i in range(kw):
                out += k[j, i] * padded[j : j + h, i : i + w, :]

    return _cast_to(out, img.dtype)


def _cast_to(arr: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if dtype == np.uint8:
        return np.clip(arr, 0, 255).astype(np.uint8)
    if dtype == np.uint16:
        return np.clip(arr, 0, 65535).astype(np.uint16)
    return arr.astype(dtype)


# ---------------------------------------------------------------------------
# Separable convolution
# ---------------------------------------------------------------------------


def convolve_separable(
    img: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    *,
    mode: str = "edge",
) -> np.ndarray:
    """Apply a separable 2-D filter as two 1-D convolutions.

    ``kx`` is applied along rows (x axis), then ``ky`` along columns. For a
    separable filter ``K = ky * kx.T``, this is mathematically equivalent to
    :func:`convolve2d` with kernel ``K``, but cheaper.
    """
    if kx.ndim != 1 or ky.ndim != 1:
        raise InvalidImageError("separable kernels must be 1-D")
    if kx.size % 2 == 0 or ky.size % 2 == 0:
        raise InvalidImageError("separable kernels must have odd length")

    kx = kx[::-1].astype(np.float64)
    ky = ky[::-1].astype(np.float64)

    pad_x = kx.size // 2
    pad_y = ky.size // 2

    h, w = img.shape[:2]
    flt = img.astype(np.float64)

    # Pass 1: along x.
    padded = _pad(flt, 0, pad_x, mode)
    if img.ndim == 2:
        tmp = np.zeros((h, w), dtype=np.float64)
        for i, c in enumerate(kx):
            tmp += c * padded[:, i : i + w]
    else:
        ch = img.shape[2]
        tmp = np.zeros((h, w, ch), dtype=np.float64)
        for i, c in enumerate(kx):
            tmp += c * padded[:, i : i + w, :]

    # Pass 2: along y.
    padded = _pad(tmp, pad_y, 0, mode)
    if img.ndim == 2:
        out = np.zeros((h, w), dtype=np.float64)
        for j, c in enumerate(ky):
            out += c * padded[j : j + h, :]
    else:
        out = np.zeros((h, w, ch), dtype=np.float64)
        for j, c in enumerate(ky):
            out += c * padded[j : j + h, :, :]

    return _cast_to(out, img.dtype)


# ---------------------------------------------------------------------------
# Box / mean blur
# ---------------------------------------------------------------------------


def box_blur(img: np.ndarray, size: int = 3, *, mode: str = "edge") -> np.ndarray:
    """Mean filter with a square kernel of side ``size``."""
    if size < 1 or size % 2 == 0:
        raise ValueError("box_blur size must be a positive odd integer")
    k = np.ones(size, dtype=np.float64) / size
    return convolve_separable(img, k, k, mode=mode)


# ---------------------------------------------------------------------------
# Gaussian blur
# ---------------------------------------------------------------------------


def gaussian_kernel_1d(sigma: float, *, radius: Optional[int] = None) -> np.ndarray:
    """Return a 1-D Gaussian kernel for the given ``sigma``.

    If ``radius`` is not provided, the kernel is sized to capture roughly
    99.7% of the Gaussian mass, i.e. ``radius = ceil(3 * sigma)``.
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if radius is None:
        radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    return k


def gaussian_blur(img: np.ndarray, sigma: float, *, mode: str = "edge") -> np.ndarray:
    """Gaussian blur using a separable filter."""
    k = gaussian_kernel_1d(sigma)
    return convolve_separable(img, k, k, mode=mode)


# ---------------------------------------------------------------------------
# Sobel / gradient
# ---------------------------------------------------------------------------


_SOBEL_X = np.array(
    [
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ],
    dtype=np.float64,
)

_SOBEL_Y = np.array(
    [
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1],
    ],
    dtype=np.float64,
)


def sobel_x(img: np.ndarray, *, mode: str = "edge") -> np.ndarray:
    """Sobel filter approximating ``∂I/∂x`` (response to vertical edges).

    The kernel response is signed; the result is returned in the input dtype
    after clipping. If you need the raw signed gradient, pass a float input.
    """
    return convolve2d(img, _SOBEL_X, mode=mode)


def sobel_y(img: np.ndarray, *, mode: str = "edge") -> np.ndarray:
    """Sobel filter approximating ``∂I/∂y`` (response to horizontal edges)."""
    return convolve2d(img, _SOBEL_Y, mode=mode)


def sobel(img: np.ndarray, *, mode: str = "edge") -> np.ndarray:
    """Sobel gradient magnitude ``sqrt(Gx^2 + Gy^2)``."""
    src = img.astype(np.float64)
    gx = convolve2d(src, _SOBEL_X, mode=mode)
    gy = convolve2d(src, _SOBEL_Y, mode=mode)
    mag = np.sqrt(gx * gx + gy * gy)
    return _cast_to(mag, img.dtype)


# ---------------------------------------------------------------------------
# Laplacian
# ---------------------------------------------------------------------------


_LAPLACIAN_4 = np.array(
    [
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0],
    ],
    dtype=np.float64,
)

_LAPLACIAN_8 = np.array(
    [
        [1, 1, 1],
        [1, -8, 1],
        [1, 1, 1],
    ],
    dtype=np.float64,
)


def laplacian(img: np.ndarray, *, neighbors: int = 4, mode: str = "edge") -> np.ndarray:
    """Discrete Laplacian. ``neighbors`` is 4 or 8."""
    if neighbors == 4:
        k = _LAPLACIAN_4
    elif neighbors == 8:
        k = _LAPLACIAN_8
    else:
        raise ValueError("neighbors must be 4 or 8")
    return convolve2d(img, k, mode=mode)


# ---------------------------------------------------------------------------
# Sharpen / unsharp mask
# ---------------------------------------------------------------------------


def unsharp_mask(
    img: np.ndarray,
    sigma: float = 1.0,
    amount: float = 1.0,
    *,
    mode: str = "edge",
) -> np.ndarray:
    """Unsharp-mask sharpening.

    ``amount`` controls the strength of the sharpening; the output is
    ``img + amount * (img - blur(img, sigma))``.
    """
    blurred = gaussian_blur(img.astype(np.float64), sigma, mode=mode)
    out = img.astype(np.float64) + amount * (img.astype(np.float64) - blurred)
    return _cast_to(out, img.dtype)
