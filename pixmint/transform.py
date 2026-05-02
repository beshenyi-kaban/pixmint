"""Affine transforms: rotate, flip, translate, shear, generic affine warp.

Affine transforms are stored as 3x3 matrices in homogeneous coordinates::

    | a  b  tx |
    | c  d  ty |
    | 0  0  1  |

acting on column vectors ``[x, y, 1]^T`` so that

    [x']   | a  b  tx |   [x]
    [y'] = | c  d  ty | * [y]
    [ 1 ]  | 0  0  1  |   [1]

Composition follows ``T = T_n ... T_2 T_1`` (rightmost transform applied
first).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .exceptions import InvalidImageError


# ---------------------------------------------------------------------------
# Matrix builders
# ---------------------------------------------------------------------------


def identity() -> np.ndarray:
    return np.eye(3, dtype=np.float64)


def translation(tx: float, ty: float) -> np.ndarray:
    m = np.eye(3, dtype=np.float64)
    m[0, 2] = tx
    m[1, 2] = ty
    return m


def scaling(sx: float, sy: Optional[float] = None) -> np.ndarray:
    if sy is None:
        sy = sx
    m = np.eye(3, dtype=np.float64)
    m[0, 0] = sx
    m[1, 1] = sy
    return m


def rotation(angle_deg: float, *, center: Tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Rotate by ``angle_deg`` *counter-clockwise* around ``center``.

    With y pointing down (image convention), positive angles rotate from
    +x toward +y, i.e. visually clockwise on screen.
    """
    cx, cy = center
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    rot = np.array(
        [
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    return translation(cx, cy) @ rot @ translation(-cx, -cy)


def shear(sx: float = 0.0, sy: float = 0.0) -> np.ndarray:
    m = np.eye(3, dtype=np.float64)
    m[0, 1] = sx
    m[1, 0] = sy
    return m


def compose(*matrices: np.ndarray) -> np.ndarray:
    """Compose matrices left-to-right: ``compose(A, B, C)`` produces ``C @ B @ A``,
    i.e. the transform that applies ``A`` first, then ``B``, then ``C``.
    """
    out = np.eye(3, dtype=np.float64)
    for m in matrices:
        out = m @ out
    return out


# ---------------------------------------------------------------------------
# Generic affine warp
# ---------------------------------------------------------------------------


def warp_affine(
    img: np.ndarray,
    matrix: np.ndarray,
    output_shape: Optional[Tuple[int, int]] = None,
    *,
    method: str = "bilinear",
    fill: float = 0.0,
) -> np.ndarray:
    """Apply an affine transform to ``img``.

    ``matrix`` is the *forward* transform (source coords -> destination coords).
    Internally the inverse is used for backward sampling.

    ``output_shape`` is ``(height, width)``; if omitted, it matches the input.
    """
    if matrix.shape != (3, 3):
        raise InvalidImageError("matrix must be 3x3")
    if img.ndim not in (2, 3):
        raise InvalidImageError("warp_affine expects a 2-D or 3-D array")
    if output_shape is None:
        output_shape = img.shape[:2]
    out_h, out_w = output_shape
    inv = np.linalg.inv(matrix)

    ys, xs = np.meshgrid(np.arange(out_h), np.arange(out_w), indexing="ij")
    ones = np.ones_like(xs, dtype=np.float64)
    coords = np.stack([xs.astype(np.float64), ys.astype(np.float64), ones], axis=0).reshape(3, -1)
    src = inv @ coords
    src_x = src[0].reshape(out_h, out_w)
    src_y = src[1].reshape(out_h, out_w)

    return _sample(img, src_x, src_y, method=method, fill=fill)


# ---------------------------------------------------------------------------
# Resampling helpers
# ---------------------------------------------------------------------------


def _sample(
    img: np.ndarray,
    src_x: np.ndarray,
    src_y: np.ndarray,
    *,
    method: str,
    fill: float,
) -> np.ndarray:
    h, w = img.shape[:2]
    inside = (src_x >= 0) & (src_x <= w - 1) & (src_y >= 0) & (src_y <= h - 1)

    if method == "nearest":
        xi = np.clip(np.round(src_x).astype(np.int64), 0, w - 1)
        yi = np.clip(np.round(src_y).astype(np.int64), 0, h - 1)
        if img.ndim == 2:
            sampled = img[yi, xi]
        else:
            sampled = img[yi, xi, :]
        if img.ndim == 2:
            sampled = np.where(inside, sampled, fill)
        else:
            sampled = np.where(inside[..., None], sampled, fill)
        return sampled.astype(img.dtype)

    if method == "bilinear":
        x0 = np.floor(src_x).astype(np.int64)
        y0 = np.floor(src_y).astype(np.int64)
        x1 = x0 + 1
        y1 = y0 + 1
        wx = src_x - x0
        wy = src_y - y0

        x0c = np.clip(x0, 0, w - 1)
        x1c = np.clip(x1, 0, w - 1)
        y0c = np.clip(y0, 0, h - 1)
        y1c = np.clip(y1, 0, h - 1)

        if img.ndim == 2:
            a = img[y0c, x0c].astype(np.float64)
            b = img[y0c, x1c].astype(np.float64)
            c = img[y1c, x0c].astype(np.float64)
            d = img[y1c, x1c].astype(np.float64)
            out = a * (1 - wx) * (1 - wy) + b * wx * (1 - wy) + c * (1 - wx) * wy + d * wx * wy
            out = np.where(inside, out, fill)
        else:
            a = img[y0c, x0c, :].astype(np.float64)
            b = img[y0c, x1c, :].astype(np.float64)
            c = img[y1c, x0c, :].astype(np.float64)
            d = img[y1c, x1c, :].astype(np.float64)
            wxg = wx[..., None]
            wyg = wy[..., None]
            out = a * (1 - wxg) * (1 - wyg) + b * wxg * (1 - wyg) + c * (1 - wxg) * wyg + d * wxg * wyg
            out = np.where(inside[..., None], out, fill)

        if img.dtype == np.uint8:
            return np.clip(out, 0, 255).astype(np.uint8)
        if img.dtype == np.uint16:
            return np.clip(out, 0, 65535).astype(np.uint16)
        return out.astype(img.dtype)

    raise ValueError(f"unsupported sampling method {method!r}")


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------


def rotate(
    img: np.ndarray,
    angle_deg: float,
    *,
    center: Optional[Tuple[float, float]] = None,
    method: str = "bilinear",
    fill: float = 0.0,
) -> np.ndarray:
    """Rotate an image by ``angle_deg`` around ``center`` (default: image center)."""
    if center is None:
        h, w = img.shape[:2]
        center = ((w - 1) / 2.0, (h - 1) / 2.0)
    m = rotation(angle_deg, center=center)
    return warp_affine(img, m, method=method, fill=fill)


def translate(img: np.ndarray, tx: float, ty: float, *, method: str = "bilinear") -> np.ndarray:
    return warp_affine(img, translation(tx, ty), method=method)


def flip_horizontal(img: np.ndarray) -> np.ndarray:
    """Flip an image left/right (mirror across the vertical axis)."""
    return img[:, ::-1].copy() if img.ndim == 2 else img[:, ::-1, :].copy()


def flip_vertical(img: np.ndarray) -> np.ndarray:
    """Flip an image top/bottom (mirror across the horizontal axis)."""
    return img[::-1, :].copy() if img.ndim == 2 else img[::-1, :, :].copy()


def transpose(img: np.ndarray) -> np.ndarray:
    """Transpose: rows become columns. The output has swapped width/height."""
    if img.ndim == 2:
        return img.T.copy()
    return np.transpose(img, (1, 0, 2)).copy()
