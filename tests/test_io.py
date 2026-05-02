import io as _io
import os
import tempfile

import numpy as np
import pytest

from pixmint import io


def _roundtrip(arr, *, binary=True, suffix=".pgm"):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        path = f.name
    try:
        io.write_pnm(path, arr, binary=binary)
        return io.read_pnm(path)
    finally:
        os.unlink(path)


def test_pgm_uint8_binary():
    src = np.arange(256, dtype=np.uint8).reshape(16, 16)
    out = _roundtrip(src)
    assert out.shape == (16, 16)
    assert out.dtype == np.uint8
    assert (out == src).all()


def test_pgm_uint8_ascii():
    src = (np.random.RandomState(0).randint(0, 256, size=(8, 12))).astype(np.uint8)
    out = _roundtrip(src, binary=False)
    assert out.shape == (8, 12)
    assert out.dtype == np.uint8
    assert (out == src).all()


def test_ppm_binary():
    src = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    out = _roundtrip(src, suffix=".ppm")
    assert out.shape == (4, 4, 3)
    assert (out == src).all()


def test_pgm_uint16():
    src = (np.arange(64, dtype=np.uint16) * 1000).reshape(8, 8)
    out = _roundtrip(src)
    assert out.dtype == np.uint16
    assert (out == src).all()


def test_unsupported_magic():
    with tempfile.NamedTemporaryFile(suffix=".pnm", delete=False) as f:
        f.write(b"P9\n2 2\n255\n\x00\x00\x00\x00")
        path = f.name
    try:
        with pytest.raises(io.UnsupportedFormatError):
            io.read_pnm(path)
    finally:
        os.unlink(path)
