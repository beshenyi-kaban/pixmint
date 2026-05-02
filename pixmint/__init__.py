"""pixmint - a small image processing toolkit.

The public API lives across submodules; the most common types and helpers are
re-exported here for convenience.
"""

from .image import Image, ImageMode
from .exceptions import (
    PixmintError,
    InvalidImageError,
    UnsupportedFormatError,
)
from . import io
from . import color
from . import resize
from . import filter
from . import morphology
from . import histogram
from . import threshold
from . import blend
from . import transform
from . import draw
from . import stats

__version__ = "0.4.2"

__all__ = [
    "Image",
    "ImageMode",
    "PixmintError",
    "InvalidImageError",
    "UnsupportedFormatError",
    "io",
    "color",
    "resize",
    "filter",
    "morphology",
    "histogram",
    "threshold",
    "blend",
    "transform",
    "draw",
    "stats",
    "__version__",
]
