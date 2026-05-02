"""Basic rasterization primitives.

All drawing functions mutate the input image in place and return it for
chaining. Coordinates are integer pixel positions ``(x, y)`` with ``(0, 0)``
at the top-left corner. ``color`` is either a scalar (for grayscale images)
or an iterable matching the number of channels.

Intentionally minimal: lines, rectangles, circles, ellipses, filled polygons.
For richer rasterization use Cairo / Skia.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple, Union

import numpy as np

from .exceptions import InvalidImageError


Color = Union[int, float, Sequence[Union[int, float]]]


def _set_pixel(img: np.ndarray, x: int, y: int, color: Color) -> None:
    h, w = img.shape[:2]
    if 0 <= x < w and 0 <= y < h:
        img[y, x] = color


# ---------------------------------------------------------------------------
# Lines (Bresenham)
# ---------------------------------------------------------------------------


def line(
    img: np.ndarray,
    p0: Tuple[int, int],
    p1: Tuple[int, int],
    color: Color,
    *,
    width: int = 1,
) -> np.ndarray:
    """Draw a line from ``p0`` to ``p1`` using Bresenham's algorithm.

    ``width`` thickens the line in the direction perpendicular to the line
    by drawing parallel lines (cheap, blocky). For antialiased lines see
    :func:`aa_line`.
    """
    x0, y0 = p0
    x1, y1 = p1
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        for d in range(-width // 2 + 1, width // 2 + 1):
            if dx >= dy:
                _set_pixel(img, x0, y0 + d, color)
            else:
                _set_pixel(img, x0 + d, y0, color)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy
    return img


def aa_line(
    img: np.ndarray,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: Color,
) -> np.ndarray:
    """Anti-aliased line using Xiaolin Wu's algorithm.

    Only sensible for ``uint8`` images at the moment (the alpha blending uses
    fixed-point math under that assumption).
    """
    if img.dtype != np.uint8:
        raise InvalidImageError("aa_line currently only supports uint8 images")
    x0, y0 = p0
    x1, y1 = p1

    steep = abs(y1 - y0) > abs(x1 - x0)
    if steep:
        x0, y0 = y0, x0
        x1, y1 = y1, x1
    if x0 > x1:
        x0, x1 = x1, x0
        y0, y1 = y1, y0

    dx = x1 - x0
    dy = y1 - y0
    gradient = dy / dx if dx != 0 else 1.0

    def plot(x: int, y: int, c: float) -> None:
        if c <= 0:
            return
        if steep:
            xi, yi = y, x
        else:
            xi, yi = x, y
        h, w = img.shape[:2]
        if not (0 <= xi < w and 0 <= yi < h):
            return
        existing = img[yi, xi].astype(np.float64)
        # Alpha-blend `color` over `existing` with coverage c.
        target = np.asarray(color, dtype=np.float64)
        blended = existing * (1 - c) + target * c
        img[yi, xi] = blended.astype(np.uint8)

    # Endpoint 1.
    xend = round(x0)
    yend = y0 + gradient * (xend - x0)
    xgap = 1 - ((x0 + 0.5) - int(x0 + 0.5))
    xpx1 = xend
    ypx1 = int(yend)
    plot(xpx1, ypx1, (1 - (yend - ypx1)) * xgap)
    plot(xpx1, ypx1 + 1, (yend - ypx1) * xgap)
    intery = yend + gradient

    # Endpoint 2.
    xend = round(x1)
    yend = y1 + gradient * (xend - x1)
    xgap = (x1 + 0.5) - int(x1 + 0.5)
    xpx2 = xend
    ypx2 = int(yend)
    plot(xpx2, ypx2, (1 - (yend - ypx2)) * xgap)
    plot(xpx2, ypx2 + 1, (yend - ypx2) * xgap)

    # Main loop.
    for x in range(int(xpx1) + 1, int(xpx2)):
        ypx = int(intery)
        plot(x, ypx, 1 - (intery - ypx))
        plot(x, ypx + 1, intery - ypx)
        intery += gradient

    return img


# ---------------------------------------------------------------------------
# Rectangles
# ---------------------------------------------------------------------------


def rectangle(
    img: np.ndarray,
    top_left: Tuple[int, int],
    size: Tuple[int, int],
    color: Color,
    *,
    fill: bool = False,
) -> np.ndarray:
    """Draw an axis-aligned rectangle.

    ``size = (w, h)`` is the rectangle's width and height in pixels. The
    rectangle covers columns ``[x, x + w)`` and rows ``[y, y + h)``.
    """
    x, y = top_left
    w, h = size
    if fill:
        h_img, w_img = img.shape[:2]
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(w_img, x + w)
        y1 = min(h_img, y + h)
        if x0 < x1 and y0 < y1:
            img[y0:y1, x0:x1] = color
        return img

    # Outline: draw four edges.
    line(img, (x, y), (x + w, y), color)
    line(img, (x + w, y), (x + w, y + h), color)
    line(img, (x + w, y + h), (x, y + h), color)
    line(img, (x, y + h), (x, y), color)
    return img


# ---------------------------------------------------------------------------
# Circles (midpoint algorithm)
# ---------------------------------------------------------------------------


def circle(
    img: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    color: Color,
    *,
    fill: bool = False,
) -> np.ndarray:
    """Draw a circle using the midpoint circle algorithm."""
    cx, cy = center
    if radius < 0:
        raise ValueError("radius must be non-negative")
    if fill:
        h, w = img.shape[:2]
        ys, xs = np.ogrid[:h, :w]
        mask = (xs - cx) ** 2 + (ys - cy) ** 2 <= radius * radius
        img[mask] = color
        return img

    x = radius
    y = 0
    err = 1 - x  # midpoint decision variable

    while x >= y:
        for px, py in (
            (cx + x, cy + y),
            (cx - x, cy + y),
            (cx + x, cy - y),
            (cx - x, cy - y),
            (cx + y, cy + x),
            (cx - y, cy + x),
            (cx + y, cy - x),
            (cx - y, cy - x),
        ):
            _set_pixel(img, px, py, color)
        y += 1
        if err < 0:
            err += 2 * y + 1
        else:
            x -= 1
            err += 2 * (y - x) + 1

    return img


# ---------------------------------------------------------------------------
# Polygons
# ---------------------------------------------------------------------------


def polygon(
    img: np.ndarray,
    vertices: Iterable[Tuple[int, int]],
    color: Color,
    *,
    fill: bool = False,
) -> np.ndarray:
    """Draw a polygon connecting ``vertices`` in order, closing the loop."""
    pts = list(vertices)
    if len(pts) < 2:
        return img
    if not fill:
        for i in range(len(pts)):
            line(img, pts[i], pts[(i + 1) % len(pts)], color)
        return img

    # Scanline fill.
    h, w = img.shape[:2]
    ys = [p[1] for p in pts]
    y_min = max(0, min(ys))
    y_max = min(h - 1, max(ys))
    n = len(pts)
    for y in range(y_min, y_max + 1):
        crossings = []
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            if (y0 <= y < y1) or (y1 <= y < y0):
                # Linear interpolation of the x where this edge crosses y.
                t = (y - y0) / (y1 - y0)
                x = x0 + t * (x1 - x0)
                crossings.append(x)
        crossings.sort()
        for k in range(0, len(crossings) - 1, 2):
            x_start = max(0, int(round(crossings[k])))
            x_end = min(w, int(round(crossings[k + 1])))
            if x_start < x_end:
                img[y, x_start:x_end] = color

    return img
