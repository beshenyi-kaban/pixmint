"""NetPBM image I/O.

The NetPBM family (PBM/PGM/PPM, magic numbers ``P1`` through ``P6``) is the
lowest-common-denominator image format on Unix and is convenient for testing
and pipelines because the binary variants store raw pixel data after a tiny
ASCII header. This module reads and writes both the ASCII (``P1``/``P2``/``P3``)
and binary (``P4``/``P5``/``P6``) variants.

Supported max values:
    * 1-255   : returned as ``uint8``.
    * 256-65535 : returned as ``uint16``. Stored big-endian on disk per spec.
"""

from __future__ import annotations

import io as _io
import os
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .exceptions import InvalidImageError, UnsupportedFormatError


PathLike = Union[str, "os.PathLike[str]", Path]


# ---------------------------------------------------------------------------
# Header parsing
# ---------------------------------------------------------------------------


def _read_token(stream: _io.BufferedReader) -> bytes:
    """Read a whitespace-delimited token from ``stream``, skipping NetPBM
    ``#`` comments. Comments run to the end of the line.
    """
    # Skip leading whitespace and comment lines.
    while True:
        b = stream.read(1)
        if not b:
            raise UnsupportedFormatError("unexpected EOF while reading header")
        if b in b" \t\r\n":
            continue
        if b == b"#":
            stream.readline()  # discard rest of comment line
            continue
        break
    token = bytearray(b)
    while True:
        b = stream.read(1)
        if not b or b in b" \t\r\n":
            return bytes(token)
        token.extend(b)


def _read_header(stream: _io.BufferedReader):
    magic = _read_token(stream)
    if magic not in (b"P1", b"P2", b"P3", b"P4", b"P5", b"P6"):
        raise UnsupportedFormatError(f"not a NetPBM file (magic={magic!r})")
    width = int(_read_token(stream))
    height = int(_read_token(stream))
    if magic in (b"P1", b"P4"):
        maxval = 1
    else:
        maxval = int(_read_token(stream))
    if width <= 0 or height <= 0:
        raise UnsupportedFormatError("invalid image dimensions")
    if maxval < 1 or maxval > 65535:
        raise UnsupportedFormatError(f"maxval out of range: {maxval}")
    return magic, width, height, maxval


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


def read_pnm(path: PathLike) -> np.ndarray:
    """Read a NetPBM file and return its pixel data as a NumPy array.

    Grayscale images come back with shape ``(H, W)``; color images come back
    with shape ``(H, W, 3)``. The dtype is ``uint8`` when ``maxval <= 255`` and
    ``uint16`` otherwise.
    """
    with open(path, "rb") as f:
        magic, width, height, maxval = _read_header(f)
        body = f.read()

    return _decode_body(magic, width, height, maxval, body)


def _decode_body(
    magic: bytes, width: int, height: int, maxval: int, body: bytes
) -> np.ndarray:
    if magic == b"P1":
        # ASCII bitmap: each pixel is '0' or '1', whitespace-separated. PBM
        # convention: 1 = black, 0 = white.
        text = body.decode("ascii", errors="ignore")
        bits = np.fromstring(" ".join(text.split()), dtype=np.uint8, sep=" ")
        if bits.size < width * height:
            raise UnsupportedFormatError("truncated P1 file")
        bits = bits[: width * height].reshape((height, width))
        # Promote to 0/255 for downstream code that expects uint8 grayscale.
        return (bits * 255).astype(np.uint8)

    if magic == b"P4":
        # Binary bitmap. Rows are padded to a whole byte at the right edge.
        row_bytes = (width + 7) // 8
        expected = row_bytes * height
        if len(body) < expected:
            raise UnsupportedFormatError("truncated P4 file")
        packed = np.frombuffer(body[:expected], dtype=np.uint8).reshape((height, row_bytes))
        bits = np.unpackbits(packed, axis=1)[:, :width]
        return (bits * 255).astype(np.uint8)

    if magic in (b"P2", b"P3"):
        # ASCII grayscale or RGB.
        channels = 1 if magic == b"P2" else 3
        text = body.decode("ascii", errors="ignore")
        values = np.fromstring(text, dtype=np.int32, sep=" ")
        expected = width * height * channels
        if values.size < expected:
            raise UnsupportedFormatError("truncated ASCII NetPBM body")
        values = values[:expected]
        if maxval != 255:
            values = (values * 255) // maxval
        out = values.astype(np.uint8 if maxval <= 255 else np.uint16)
        if channels == 1:
            return out.reshape((height, width))
        return out.reshape((height, width, 3))

    # Binary grayscale or RGB.
    channels = 1 if magic == b"P5" else 3
    bytes_per_sample = 1 if maxval <= 255 else 2
    expected = width * height * channels * bytes_per_sample
    if len(body) < expected:
        raise UnsupportedFormatError("truncated binary NetPBM body")
    if bytes_per_sample == 1:
        arr = np.frombuffer(body[:expected], dtype=np.uint8)
    else:
        # NetPBM stores 16-bit samples big-endian per spec.
        arr = np.frombuffer(body[:expected], dtype=">u2").astype(np.uint16)
    if channels == 1:
        arr = arr.reshape((height, width))
    else:
        arr = arr.reshape((height, width, 3))
    return arr


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def write_pnm(
    path: PathLike,
    image: np.ndarray,
    *,
    binary: bool = True,
    maxval: Optional[int] = None,
) -> None:
    """Write a NumPy array to a NetPBM file.

    The format is selected from the array shape and dtype:

    * 2-D ``uint8``/``uint16`` -> PGM.
    * 3-D ``(H, W, 3)``        -> PPM.
    * 3-D ``(H, W, 4)``        -> PPM (the alpha channel is dropped, with a
      warning emitted via :mod:`warnings`).

    ``binary`` selects between the binary (``P4``/``P5``/``P6``) and ASCII
    variants. ``maxval`` overrides the auto-detected maximum sample value.
    """
    if image.ndim not in (2, 3):
        raise InvalidImageError("PNM output requires a 2-D or 3-D array")
    if image.ndim == 3 and image.shape[2] == 4:
        import warnings

        warnings.warn("dropping alpha channel for PNM output", stacklevel=2)
        image = image[..., :3]
    if image.ndim == 3 and image.shape[2] != 3:
        raise InvalidImageError(
            f"PNM color output requires 3 channels; got {image.shape[2]}"
        )

    if image.dtype == np.uint8:
        auto_max = 255
    elif image.dtype == np.uint16:
        auto_max = 65535
    elif np.issubdtype(image.dtype, np.floating):
        # Float images are assumed to be normalized to [0, 1].
        image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
        auto_max = 255
    else:
        raise InvalidImageError(f"unsupported dtype for PNM output: {image.dtype}")
    if maxval is None:
        maxval = auto_max

    height, width = image.shape[:2]
    color = image.ndim == 3

    if binary:
        magic = b"P6" if color else b"P5"
        header = f"{magic.decode()}\n{width} {height}\n{maxval}\n".encode("ascii")
        with open(path, "wb") as f:
            f.write(header)
            if image.dtype == np.uint16:
                f.write(image.astype(">u2").tobytes())
            else:
                f.write(image.tobytes())
    else:
        magic = "P3" if color else "P2"
        flat = image.reshape(-1)
        with open(path, "w") as f:
            f.write(f"{magic}\n{width} {height}\n{maxval}\n")
            # 70-char lines per the spec; chunk for readability.
            line: list[str] = []
            line_len = 0
            for v in flat:
                tok = str(int(v))
                if line_len + len(tok) + 1 > 70:
                    f.write(" ".join(line) + "\n")
                    line = [tok]
                    line_len = len(tok)
                else:
                    line.append(tok)
                    line_len += len(tok) + 1
            if line:
                f.write(" ".join(line) + "\n")


# Convenience re-exports.
read = read_pnm
write = write_pnm
