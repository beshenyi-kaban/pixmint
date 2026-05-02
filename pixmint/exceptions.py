"""Exception hierarchy for pixmint.

All errors raised by pixmint inherit from :class:`PixmintError`, so callers can
catch the base class to handle anything thrown by the library.
"""


class PixmintError(Exception):
    """Base class for all pixmint exceptions."""


class InvalidImageError(PixmintError, ValueError):
    """Raised when an array does not represent a valid image.

    Triggers include wrong dtype, wrong number of dimensions, an unsupported
    channel count, or out-of-range pixel values for the declared dtype.
    """


class UnsupportedFormatError(PixmintError, IOError):
    """Raised when reading or writing a file in an unsupported format."""


class ConvergenceError(PixmintError, RuntimeError):
    """Raised by iterative routines that fail to converge in their budget."""
