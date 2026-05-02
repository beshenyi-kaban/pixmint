# Changelog

## 0.4.2 - 2026-03-12
- `clahe` now pads with reflection on the right and bottom edges before
  splitting into tiles, removing the artifacts that used to appear at
  non-tile-aligned image sizes.
- Fix: `read_pnm` no longer hangs on files whose last header field is
  immediately followed by EOF.
- Documentation pass on `transform` matrix conventions.

## 0.4.1 - 2026-01-30
- New: `histogram.clahe` (contrast-limited adaptive histogram equalization).
- New: `blend.color_dodge`, `blend.color_burn`.
- `convolve_separable` is now a true separable convolution and avoids the
  intermediate `(H, W)` allocation that previous versions held when the
  source image was already float.

## 0.4.0 - 2025-11-08
- New `transform` module: `warp_affine`, `rotate`, `translate`, plus
  matrix builders (`rotation`, `scaling`, `shear`).
- `resize` now uses half-pixel center coordinates, matching Pillow / OpenCV
  / scikit-image. Output for fixed-point dtypes is the same up to 1 LSB; if
  you depended on the old "no-offset" behavior, pin to 0.3.x.

## 0.3.0 - 2025-08-22
- Added `morphology` module (erode, dilate, opening, closing, gradient,
  top-hat, black-hat).
- `color.rgb_to_lab` now uses the D65 reference white. Previous versions
  silently used D50 for some inputs.

## 0.2.0 - 2025-05-11
- Added `histogram.equalize` and `histogram.stretch`.
- Added `stats.psnr` and `stats.ssim`.
- Initial public release.
