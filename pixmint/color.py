"""Color space conversions.

All converters operate on NumPy arrays. Inputs are accepted as ``uint8``,
``uint16``, or floating point in ``[0, 1]``; outputs match the input dtype
unless explicitly noted otherwise.

Channel layout:
    * RGB   - ``(H, W, 3)``, channel order R, G, B.
    * RGBA  - ``(H, W, 4)``, alpha last.
    * HSV   - ``(H, W, 3)``, H in degrees ``[0, 360)``, S and V in ``[0, 1]``.
    * YCbCr - ``(H, W, 3)``, JPEG full-range BT.601, all channels in source dtype.
    * Lab   - ``(H, W, 3)``, L in ``[0, 100]``, a and b in roughly ``[-128, 127]``,
              float64.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .exceptions import InvalidImageError


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _to_float(arr: np.ndarray) -> tuple[np.ndarray, np.dtype, float]:
    """Return ``(arr_float, original_dtype, scale)`` where ``arr_float`` is in
    ``[0, 1]`` and ``scale`` is the factor used to get back.
    """
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0, arr.dtype, 255.0
    if arr.dtype == np.uint16:
        return arr.astype(np.float64) / 65535.0, arr.dtype, 65535.0
    if np.issubdtype(arr.dtype, np.floating):
        return arr.astype(np.float64), arr.dtype, 1.0
    raise InvalidImageError(f"unsupported dtype {arr.dtype}")


def _from_float(arr: np.ndarray, dtype: np.dtype, scale: float) -> np.ndarray:
    if np.issubdtype(dtype, np.floating):
        return arr.astype(dtype)
    out = np.clip(arr * scale, 0, scale)
    if dtype == np.uint8:
        return out.astype(np.uint8)
    return out.astype(np.uint16)


# ---------------------------------------------------------------------------
# Luma
# ---------------------------------------------------------------------------

# BT.709 (HDTV) luma coefficients.
_LUMA_R = 0.299
_LUMA_G = 0.587
_LUMA_B = 0.114


def rgb_to_luma(img: np.ndarray) -> np.ndarray:
    """Compute BT.709 luma from an RGB image. Returns a single-channel image
    in the same dtype as the input.
    """
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise InvalidImageError("rgb_to_luma expects an RGB or RGBA image")
    rgb = img[..., :3]
    flt, dtype, scale = _to_float(rgb)
    y = _LUMA_R * flt[..., 0] + _LUMA_G * flt[..., 1] + _LUMA_B * flt[..., 2]
    return _from_float(y, dtype, scale)


# ---------------------------------------------------------------------------
# RGB <-> grayscale
# ---------------------------------------------------------------------------


def rgb_to_gray(img: np.ndarray) -> np.ndarray:
    """Alias for :func:`rgb_to_luma`."""
    return rgb_to_luma(img)


def gray_to_rgb(img: np.ndarray) -> np.ndarray:
    """Replicate a grayscale image to three channels."""
    if img.ndim != 2:
        raise InvalidImageError("gray_to_rgb expects a 2-D array")
    return np.stack([img, img, img], axis=-1)


# ---------------------------------------------------------------------------
# RGB <-> HSV
# ---------------------------------------------------------------------------


def rgb_to_hsv(img: np.ndarray) -> np.ndarray:
    """Convert RGB to HSV. The output is float32 with H in degrees ``[0, 360)``
    and S, V in ``[0, 1]``.
    """
    if img.ndim != 3 or img.shape[2] < 3:
        raise InvalidImageError("rgb_to_hsv expects an RGB(A) image")
    rgb, _, _ = _to_float(img[..., :3])
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.max(rgb, axis=-1)
    cmin = np.min(rgb, axis=-1)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 0

    # Red is dominant.
    m = mask & (cmax == r)
    h[m] = 60.0 * ((g[m] - b[m]) / delta[m])

    # Green is dominant.
    m = mask & (cmax == g)
    h[m] = 60.0 * ((b[m] - r[m]) / delta[m] + 2.0)

    # Blue is dominant.
    m = mask & (cmax == b)
    h[m] = 60.0 * ((r[m] - g[m]) / delta[m] + 4.0)

    h = np.where(h < 0, h + 360.0, h)

    s = np.where(cmax > 0, delta / np.where(cmax > 0, cmax, 1.0), 0.0)
    v = cmax

    return np.stack([h, s, v], axis=-1).astype(np.float32)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rgb_to_hsv`. Output is float32 in ``[0, 1]``."""
    if hsv.ndim != 3 or hsv.shape[2] != 3:
        raise InvalidImageError("hsv_to_rgb expects an (H, W, 3) array")
    h = hsv[..., 0].astype(np.float64) % 360.0
    s = hsv[..., 1].astype(np.float64)
    v = hsv[..., 2].astype(np.float64)

    c = v * s
    hp = h / 60.0
    x = c * (1.0 - np.abs((hp % 2) - 1.0))
    m = v - c

    rp = np.zeros_like(h)
    gp = np.zeros_like(h)
    bp = np.zeros_like(h)

    idx = (hp >= 0) & (hp < 1)
    rp[idx], gp[idx], bp[idx] = c[idx], x[idx], 0
    idx = (hp >= 1) & (hp < 2)
    rp[idx], gp[idx], bp[idx] = x[idx], c[idx], 0
    idx = (hp >= 2) & (hp < 3)
    rp[idx], gp[idx], bp[idx] = 0, c[idx], x[idx]
    idx = (hp >= 3) & (hp < 4)
    rp[idx], gp[idx], bp[idx] = 0, x[idx], c[idx]
    idx = (hp >= 4) & (hp < 5)
    rp[idx], gp[idx], bp[idx] = x[idx], 0, c[idx]
    idx = (hp >= 5) & (hp < 6)
    rp[idx], gp[idx], bp[idx] = c[idx], 0, x[idx]

    rgb = np.stack([rp + m, gp + m, bp + m], axis=-1).astype(np.float32)
    return np.clip(rgb, 0.0, 1.0)


# ---------------------------------------------------------------------------
# RGB <-> YCbCr (JPEG / full range BT.601)
# ---------------------------------------------------------------------------


_YCBCR_FROM_RGB = np.array(
    [
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.5],
        [0.5, -0.418688, -0.081312],
    ],
    dtype=np.float64,
)


_RGB_FROM_YCBCR = np.array(
    [
        [1.0, 0.0, 1.402],
        [1.0, -0.344136, -0.714136],
        [1.0, 1.772, 0.0],
    ],
    dtype=np.float64,
)


def rgb_to_ycbcr(img: np.ndarray) -> np.ndarray:
    """Convert RGB to JPEG full-range YCbCr.

    Returned array has the same dtype as the input.
    """
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise InvalidImageError("rgb_to_ycbcr expects an RGB(A) image")
    rgb = img[..., :3]
    flt, dtype, scale = _to_float(rgb)
    ycc = flt @ _YCBCR_FROM_RGB.T
    ycc[..., 1] += 0.5
    ycc[..., 2] += 0.5
    return _from_float(ycc, dtype, scale)


def ycbcr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rgb_to_ycbcr`."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise InvalidImageError("ycbcr_to_rgb expects an (H, W, 3) array")
    flt, dtype, scale = _to_float(img)
    ycc = flt.copy()
    ycc[..., 1] -= 0.5
    ycc[..., 2] -= 0.5
    rgb = ycc @ _RGB_FROM_YCBCR.T
    return _from_float(rgb, dtype, scale)


# ---------------------------------------------------------------------------
# sRGB gamma <-> linear
# ---------------------------------------------------------------------------


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    """Apply the inverse sRGB transfer function.

    Operates only on the color channels; alpha (if present) is passed through
    unchanged. Output is float64 in ``[0, 1]``.
    """
    flt, _, _ = _to_float(img)
    rgb = flt[..., :3] if flt.ndim == 3 else flt
    out = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    if flt.ndim == 3 and flt.shape[2] == 4:
        return np.concatenate([out, flt[..., 3:4]], axis=-1)
    return out


def linear_to_srgb(img: np.ndarray) -> np.ndarray:
    """Apply the sRGB transfer function (linear -> gamma-encoded)."""
    flt, _, _ = _to_float(img)
    rgb = flt[..., :3] if flt.ndim == 3 else flt
    out = np.where(
        rgb <= 0.0031308,
        rgb * 12.92,
        1.055 * np.power(np.maximum(rgb, 0.0), 1.0 / 2.4) - 0.055,
    )
    if flt.ndim == 3 and flt.shape[2] == 4:
        return np.concatenate([out, flt[..., 3:4]], axis=-1)
    return out


# ---------------------------------------------------------------------------
# RGB <-> CIE Lab (D65)
# ---------------------------------------------------------------------------

# sRGB -> CIE XYZ (D65), assuming linear-light input.
_XYZ_FROM_LRGB = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_LRGB_FROM_XYZ = np.linalg.inv(_XYZ_FROM_LRGB)

# CIE D65 reference white in XYZ.
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

_LAB_DELTA = 6.0 / 29.0
_LAB_DELTA3 = _LAB_DELTA ** 3
_LAB_F_LIN_M = 1.0 / (3.0 * _LAB_DELTA * _LAB_DELTA)
_LAB_F_LIN_C = 4.0 / 29.0


def _lab_f(t: np.ndarray) -> np.ndarray:
    return np.where(t > _LAB_DELTA3, np.cbrt(t), _LAB_F_LIN_M * t + _LAB_F_LIN_C)


def _lab_finv(t: np.ndarray) -> np.ndarray:
    return np.where(t > _LAB_DELTA, t ** 3, 3.0 * _LAB_DELTA * _LAB_DELTA * (t - _LAB_F_LIN_C))


def rgb_to_lab(img: np.ndarray) -> np.ndarray:
    """Convert sRGB image (any supported dtype) to CIE Lab.

    The output is always ``float64`` and shape ``(H, W, 3)``.
    """
    lin = srgb_to_linear(img)
    if lin.ndim == 3 and lin.shape[2] == 4:
        lin = lin[..., :3]
    xyz = lin @ _XYZ_FROM_LRGB.T
    f = _lab_f(xyz / _D65_WHITE)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rgb_to_lab`. Returns float64 in ``[0, 1]``."""
    if lab.ndim != 3 or lab.shape[2] != 3:
        raise InvalidImageError("lab_to_rgb expects an (H, W, 3) array")
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    xyz = np.stack(
        [
            _D65_WHITE[0] * _lab_finv(fx),
            _D65_WHITE[1] * _lab_finv(fy),
            _D65_WHITE[2] * _lab_finv(fz),
        ],
        axis=-1,
    )
    lin = xyz @ _LRGB_FROM_XYZ.T
    return linear_to_srgb(np.clip(lin, 0.0, 1.0))
