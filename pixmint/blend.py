"""Alpha compositing and Photoshop-style blend modes.

The Porter-Duff family (``over``, ``in``, ``out``, ``atop``, ``xor``) operates
on RGBA images with **straight (non-premultiplied) alpha**: the color channels
hold un-multiplied colors and the alpha channel records coverage. All other
blend modes (``multiply``, ``screen``, ``overlay`` ...) operate on the color
channels of two same-shape images; an alpha channel, if present on either
input, is composited by the standard "over" rule on top of the result.

Inputs may be ``uint8`` or float. ``uint8`` inputs return ``uint8`` outputs;
mixing dtypes promotes to float64.
"""

from __future__ import annotations

import numpy as np

from .exceptions import InvalidImageError


# ---------------------------------------------------------------------------
# Internal scaling helpers
# ---------------------------------------------------------------------------


def _split(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rgb_float_in_0_1, alpha_float_in_0_1)`` for an image with or
    without an alpha channel. Color-only inputs receive an implicit alpha of 1.
    """
    if rgba.dtype == np.uint8:
        scale = 255.0
    elif rgba.dtype == np.uint16:
        scale = 65535.0
    else:
        scale = 1.0
    flt = rgba.astype(np.float64) / scale
    if flt.ndim == 2:
        rgb = np.stack([flt, flt, flt], axis=-1)
        alpha = np.ones(flt.shape, dtype=np.float64)
    elif flt.shape[2] == 4:
        rgb = flt[..., :3]
        alpha = flt[..., 3]
    elif flt.shape[2] == 3:
        rgb = flt
        alpha = np.ones(flt.shape[:2], dtype=np.float64)
    else:
        raise InvalidImageError("expected grayscale, RGB or RGBA image")
    return rgb, alpha


def _join(rgb: np.ndarray, alpha: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Reconstruct an image from RGB + alpha in the given dtype."""
    out = np.concatenate([rgb, alpha[..., None]], axis=-1)
    out = np.clip(out, 0.0, 1.0)
    if dtype == np.uint8:
        return (out * 255.0 + 0.5).astype(np.uint8)
    if dtype == np.uint16:
        return (out * 65535.0 + 0.5).astype(np.uint16)
    return out.astype(dtype)


def _common_dtype(a: np.ndarray, b: np.ndarray) -> np.dtype:
    if a.dtype == b.dtype:
        return a.dtype
    return np.float64


# ---------------------------------------------------------------------------
# Porter-Duff
# ---------------------------------------------------------------------------


def over(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Porter-Duff "source over destination".

    The formula on straight (non-premultiplied) alpha is::

        out_a = src_a + dst_a * (1 - src_a)
        out_c = (src_c * src_a + dst_c * dst_a * (1 - src_a)) / out_a

    with ``out_c = 0`` where ``out_a == 0``.
    """
    if src.shape[:2] != dst.shape[:2]:
        raise InvalidImageError("over: src and dst must have matching shape")
    sc, sa = _split(src)
    dc, da = _split(dst)
    out_a = sa + da * (1 - sa)
    safe = np.where(out_a > 0, out_a, 1.0)
    out_c = (sc * sa[..., None] + dc * da[..., None] * (1 - sa[..., None])) / safe[..., None]
    out_c = np.where(out_a[..., None] > 0, out_c, 0.0)
    return _join(out_c, out_a, _common_dtype(src, dst))


def src_in(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Porter-Duff "source in destination": keep ``src`` only where ``dst``
    has coverage.
    """
    sc, sa = _split(src)
    _, da = _split(dst)
    out_a = sa * da
    return _join(sc, out_a, _common_dtype(src, dst))


def src_out(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Porter-Duff "source out destination": keep ``src`` only where ``dst``
    has *no* coverage.
    """
    sc, sa = _split(src)
    _, da = _split(dst)
    out_a = sa * (1 - da)
    return _join(sc, out_a, _common_dtype(src, dst))


def src_atop(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Porter-Duff "source atop destination"."""
    sc, sa = _split(src)
    dc, da = _split(dst)
    out_a = da
    safe = np.where(out_a > 0, out_a, 1.0)
    out_c = (sc * sa[..., None] * da[..., None] + dc * da[..., None] * (1 - sa[..., None])) / safe[..., None]
    out_c = np.where(out_a[..., None] > 0, out_c, 0.0)
    return _join(out_c, out_a, _common_dtype(src, dst))


# ---------------------------------------------------------------------------
# Photoshop-style modes
# ---------------------------------------------------------------------------


def _color_blend(
    src: np.ndarray, dst: np.ndarray, fn
) -> np.ndarray:
    sc, sa = _split(src)
    dc, da = _split(dst)
    blended = fn(sc, dc)
    # Composite the blended color over dst using src's alpha.
    out_a = sa + da * (1 - sa)
    safe = np.where(out_a > 0, out_a, 1.0)
    out_c = (blended * sa[..., None] + dc * da[..., None] * (1 - sa[..., None])) / safe[..., None]
    out_c = np.where(out_a[..., None] > 0, out_c, 0.0)
    return _join(out_c, out_a, _common_dtype(src, dst))


def multiply(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Multiply blend mode: ``a * b``, both in ``[0, 1]``."""
    return _color_blend(src, dst, lambda a, b: a * b)


def screen(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Screen blend mode: ``1 - (1-a)*(1-b)``."""
    return _color_blend(src, dst, lambda a, b: 1 - (1 - a) * (1 - b))


def overlay(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Overlay blend mode: multiply where ``b < 0.5``, screen otherwise."""

    def fn(a, b):
        # Per W3C Compositing-1: overlay is the symmetric companion to hard
        # light, branching on the *destination* layer.
        return np.where(b < 0.5, 2 * a * b, 1 - 2 * (1 - a) * (1 - b))

    return _color_blend(src, dst, fn)


def hard_light(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Hard-light blend mode: branches on the source layer (the inverse of
    overlay).
    """

    def fn(a, b):
        return np.where(a < 0.5, 2 * a * b, 1 - 2 * (1 - a) * (1 - b))

    return _color_blend(src, dst, fn)


def soft_light(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Soft-light blend mode using the Pegtop formula (smooth, no branch)."""

    def fn(a, b):
        return (1 - 2 * a) * b * b + 2 * a * b

    return _color_blend(src, dst, fn)


def darken(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Pixel-wise minimum across color channels."""
    return _color_blend(src, dst, lambda a, b: np.minimum(a, b))


def lighten(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Pixel-wise maximum across color channels."""
    return _color_blend(src, dst, lambda a, b: np.maximum(a, b))


def difference(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Absolute difference of color channels."""
    return _color_blend(src, dst, lambda a, b: np.abs(a - b))


def color_dodge(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Color-dodge: brightens the destination based on the source."""

    def fn(a, b):
        out = np.where(a >= 1.0, 1.0, np.minimum(1.0, b / np.maximum(1 - a, 1e-12)))
        return out

    return _color_blend(src, dst, fn)


def color_burn(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Color-burn: darkens the destination based on the source."""

    def fn(a, b):
        out = np.where(a <= 0.0, 0.0, 1.0 - np.minimum(1.0, (1 - b) / np.maximum(a, 1e-12)))
        return out

    return _color_blend(src, dst, fn)
