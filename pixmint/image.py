"""The :class:`Image` wrapper and basic geometric operations.

The :class:`Image` type is a thin convenience layer over a NumPy array. Most
algorithms in pixmint operate on raw arrays so that callers never have to
unwrap; ``Image`` exists primarily for ergonomic geometry (cropping, padding,
indexing) and to keep mode metadata (RGB vs RGBA, etc.) attached to the buffer.
"""

from __future__ import annotations

from enum import Enum
from typing import Iterable, Optional, Tuple, Union

import numpy as np

from .exceptions import InvalidImageError


class ImageMode(Enum):
    """Pixel layout of an image.

    ``L``    - single-channel grayscale.
    ``LA``   - grayscale with alpha.
    ``RGB``  - three channels in red/green/blue order.
    ``RGBA`` - RGB with an alpha channel last.
    """

    L = "L"
    LA = "LA"
    RGB = "RGB"
    RGBA = "RGBA"

    @classmethod
    def from_channels(cls, c: int) -> "ImageMode":
        return _MODE_BY_CHANNELS[c]


_MODE_BY_CHANNELS = {
    1: ImageMode.L,
    2: ImageMode.LA,
    3: ImageMode.RGB,
    4: ImageMode.RGBA,
}


_VALID_DTYPES = (np.uint8, np.uint16, np.float32, np.float64)


def _validate_array(arr: np.ndarray) -> None:
    if not isinstance(arr, np.ndarray):
        raise InvalidImageError("expected numpy.ndarray")
    if arr.ndim not in (2, 3):
        raise InvalidImageError(
            f"image array must be 2-D (grayscale) or 3-D (multi-channel); got ndim={arr.ndim}"
        )
    if arr.ndim == 3 and arr.shape[2] not in (2, 3, 4):
        raise InvalidImageError(
            f"channel count must be one of {{2, 3, 4}}; got {arr.shape[2]}"
        )
    if arr.dtype.type not in _VALID_DTYPES:
        raise InvalidImageError(f"unsupported dtype {arr.dtype}")


class Image:
    """Wrap a NumPy array as an image with a known pixel layout.

    Construction does *not* copy: the underlying array is held by reference. If
    you need an independent buffer, call :meth:`copy` or pass ``copy=True``.
    """

    __slots__ = ("_data", "_mode")

    def __init__(
        self,
        data: np.ndarray,
        mode: Optional[ImageMode] = None,
        copy: bool = False,
    ) -> None:
        _validate_array(data)
        if copy:
            data = np.array(data)
        if mode is None:
            channels = 1 if data.ndim == 2 else data.shape[2]
            mode = ImageMode.from_channels(channels)
        self._data = data
        self._mode = mode

    # ------------------------------------------------------------------ shape

    @property
    def height(self) -> int:
        return int(self._data.shape[0])

    @property
    def width(self) -> int:
        return int(self._data.shape[1])

    @property
    def channels(self) -> int:
        if self._data.ndim == 2:
            return 1
        return int(self._data.shape[2])

    @property
    def mode(self) -> ImageMode:
        return self._mode

    @property
    def dtype(self) -> np.dtype:
        return self._data.dtype

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self._data.shape)

    @property
    def array(self) -> np.ndarray:
        """Return the underlying ``ndarray`` (no copy)."""
        return self._data

    # ---------------------------------------------------------- construction

    @classmethod
    def from_array(cls, arr: np.ndarray, mode: Optional[ImageMode] = None) -> "Image":
        return cls(arr, mode=mode, copy=False)

    @classmethod
    def new(
        cls,
        size: Tuple[int, int],
        mode: ImageMode = ImageMode.RGB,
        fill: Union[int, float, Iterable[Union[int, float]]] = 0,
        dtype: np.dtype = np.uint8,
    ) -> "Image":
        """Create a new image of the given ``(width, height)`` filled with ``fill``."""
        w, h = size
        channels = {
            ImageMode.L: 1,
            ImageMode.LA: 2,
            ImageMode.RGB: 3,
            ImageMode.RGBA: 4,
        }[mode]
        if channels == 1:
            shape = (h, w)
        else:
            shape = (h, w, channels)
        arr = np.empty(shape, dtype=dtype)
        arr[...] = fill
        return cls(arr, mode=mode)

    def copy(self) -> "Image":
        """Return an independent copy of this image."""
        return Image(np.asarray(self._data), mode=self._mode)

    # ---------------------------------------------------------------- pixels

    def get_pixel(self, x: int, y: int):
        """Return the pixel at column ``x`` and row ``y``.

        For multi-channel images the result is an ``ndarray`` of length equal
        to the channel count; for grayscale it is a Python scalar.
        """
        if self._data.ndim == 2:
            return self._data[y, x].item()
        return self._data[y, x]

    def set_pixel(
        self,
        x: int,
        y: int,
        value: Union[int, float, Iterable[Union[int, float]]],
    ) -> None:
        """Set the pixel at column ``x`` and row ``y``."""
        self._data[y, x] = value

    # --------------------------------------------------------- geometric ops

    def crop(self, box: Tuple[int, int, int, int]) -> "Image":
        """Crop to ``box = (left, top, right, bottom)``.

        ``right`` and ``bottom`` are *exclusive*, matching Python slice
        semantics. Coordinates are clipped to the image bounds.
        """
        left, top, right, bottom = box
        h, w = self._data.shape[:2]
        left = max(0, min(w, left))
        right = max(0, min(w, right))
        top = max(0, min(h, top))
        bottom = max(0, min(h, bottom))
        if right < left or bottom < top:
            raise ValueError(f"invalid crop box {box}")
        return Image(self._data[top : bottom + 1, left:right], mode=self._mode)

    def pad(
        self,
        border: Union[int, Tuple[int, int, int, int]],
        mode: str = "constant",
        value: Union[int, float, Iterable[Union[int, float]]] = 0,
    ) -> "Image":
        """Add a border around the image.

        ``border`` is either an integer (same on all sides) or a 4-tuple
        ``(left, top, right, bottom)``. ``mode`` is one of ``"constant"``,
        ``"edge"``, ``"reflect"`` or ``"wrap"``.
        """
        if isinstance(border, int):
            l = t = r = b = border
        else:
            l, t, r, b = border
        if self._data.ndim == 2:
            pad_width = ((t, b), (l, r))
        else:
            pad_width = ((t, b), (l, r), (0, 0))
        np_mode = {
            "constant": "constant",
            "edge": "edge",
            "reflect": "reflect",
            "wrap": "wrap",
        }.get(mode, "edge")
        if np_mode == "constant":
            out = np.pad(self._data, pad_width, mode="constant", constant_values=value)
        else:
            out = np.pad(self._data, pad_width, mode=np_mode)
        return Image(out, mode=self._mode)

    # ---------------------------------------------------- functional helpers

    def apply(self, fn) -> "Image":
        """Apply ``fn`` to a copy of the underlying array and return a new Image."""
        out = fn(self._data.copy())
        return Image(out, mode=self._mode)

    def apply_(self, fn) -> "Image":
        """Apply ``fn`` in place and return ``self`` for chaining."""
        out = fn(self._data)
        if out is not None and out is not self._data:
            self._data[...] = out
        return self

    # ----------------------------------------------------------------- repr

    def __repr__(self) -> str:
        return (
            f"Image(mode={self._mode.value}, size=({self.width}, {self.height}), "
            f"dtype={self._data.dtype})"
        )

    def __array__(self, dtype=None):
        if dtype is None:
            return self._data
        return self._data.astype(dtype)


def as_array(img: Union[Image, np.ndarray]) -> np.ndarray:
    """Return ``img`` as a NumPy array, accepting either an :class:`Image` or
    a raw ndarray.
    """
    if isinstance(img, Image):
        return img.array
    if isinstance(img, np.ndarray):
        return img
    raise InvalidImageError(f"expected Image or ndarray, got {type(img).__name__}")


def wrap(arr: np.ndarray, like: Optional[Image] = None) -> Image:
    """Wrap a raw array back into an Image, optionally inheriting the mode of
    ``like``.
    """
    mode = like.mode if like is not None else None
    return Image(arr, mode=mode)
