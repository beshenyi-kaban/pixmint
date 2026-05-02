# pixmint

A small, dependency-light image processing toolkit for Python. `pixmint` aims to
give you a clean, NumPy-native API for the image operations you reach for over
and over: loading and saving NetPBM files, color-space conversion, resampling,
convolution-based filtering, morphology, histogram analysis, alpha compositing,
affine transforms and basic rasterization.

It is designed for situations where pulling in Pillow + OpenCV is overkill: data
pipelines, batch jobs, automated test fixtures, scientific imaging, and
educational settings where having every step happen in pure Python/NumPy is
valuable for inspection and reproducibility.

## Installation

```bash
pip install pixmint
```

`pixmint` requires Python 3.9+ and NumPy 1.20+.

## Quick start

```python
import numpy as np
from pixmint import Image, io, resize, filter as flt, color

img = io.read_pnm("photo.ppm")              # uint8, (H, W, 3)
gray = color.rgb_to_luma(img)               # BT.709 luma
small = resize.resample(gray, (320, 240), method="bicubic")
edges = flt.sobel(small)
io.write_pnm("edges.pgm", edges)
```

## Modules

| Module        | Description                                                           |
|---------------|-----------------------------------------------------------------------|
| `image`       | The `Image` wrapper, basic geometry (crop, pad, copy, get/set pixel). |
| `io`          | NetPBM reader/writer (PBM/PGM/PPM, ASCII and binary, 8/16-bit).       |
| `color`       | RGB/HSV/YCbCr/CIE-Lab conversions, gamma encode/decode, luma.         |
| `resize`      | Nearest-neighbor, bilinear, bicubic resampling.                       |
| `filter`      | Generic convolution, separable filters, Gaussian, Sobel, Laplacian.   |
| `morphology`  | Erosion, dilation, opening, closing for grayscale and binary images.  |
| `histogram`   | Histograms, CDFs, equalization, contrast stretching.                  |
| `threshold`   | Fixed, percentile and Otsu thresholding.                              |
| `blend`       | Porter-Duff and Photoshop-style blend modes.                          |
| `transform`   | Affine warps, rotation, flip, translation.                            |
| `draw`        | Lines (Bresenham), rectangles, circles, antialiased points.           |
| `stats`       | Pixel-wise statistics, PSNR, SSIM.                                    |

## Conventions

- Images are stored as `numpy.ndarray` of shape `(H, W)` for grayscale or
  `(H, W, C)` for multi-channel, with `C ∈ {2, 3, 4}` for LA/RGB/RGBA.
- Default dtype is `uint8` (range `[0, 255]`). 16-bit (`uint16`) and float
  (`float32`, `float64` in `[0.0, 1.0]`) are supported throughout.
- Channel order is **RGB** (with optional alpha last). There is no implicit
  BGR. If you need BGR, swap explicitly.
- Pixel `(0, 0)` is the **top-left** corner. The first axis is `y` (row), the
  second axis is `x` (column). Functions accepting `(x, y)` coordinates note
  it explicitly in their docstring; otherwise assume `(row, col)`.
- All operations are pure: they never mutate their input. Callers that want
  in-place semantics should use `Image.apply_` variants.

## Example: histogram equalization

```python
from pixmint import io, color, histogram

img = io.read_pnm("portrait.ppm")
ycbcr = color.rgb_to_ycbcr(img)
ycbcr[..., 0] = histogram.equalize(ycbcr[..., 0])
out = color.ycbcr_to_rgb(ycbcr)
io.write_pnm("portrait_eq.ppm", out)
```

## Status

`pixmint` is used in production at a handful of small shops; the API is
considered stable for the 0.x line. We follow semantic versioning and a strict
deprecation policy on public symbols (anything not prefixed with `_`).

## License

MIT.
