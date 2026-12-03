"""Screenshots as PNG files a vision model reads, written with the standard library.

PNG is lossless, so the text on a screen stays sharp, and every vision model the
gateway serves accepts it. Images are first shrunk by a whole factor until the
long side fits ``MAX_SIDE_PX``: a model's cost grows with an image's area.
"""

from __future__ import annotations

import struct
import zlib
from math import ceil
from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

MAX_SIDE_PX: Final = 1280
_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"
_RGB: Final = 2
_CHANNELS: Final = 3
# No row filter: on a real 1920x1080 screen it gave 186 KiB against 223 for Sub and
# 232 for Up, and cost less, since flat UI and repeated text are exact repeats.
_FILTER_NONE: Final = 0
_LEVEL: Final = 6


def shrink(
    pixels: NDArray[np.uint8], *, max_side: int = MAX_SIDE_PX
) -> NDArray[np.uint8]:
    """``pixels`` averaged over square blocks until the long side fits ``max_side``.

    The factor is whole, so every output pixel is the mean of the same number
    of input pixels; edge rows and columns that do not fill a block are dropped.
    """
    if max_side <= 0:
        msg = f"max_side must be positive: {max_side=}"
        raise ValueError(msg)
    height, width, channels = pixels.shape
    factor = ceil(max(height, width) / max_side)
    if factor <= 1:
        return pixels
    rows, columns = height // factor, width // factor
    blocks = pixels[: rows * factor, : columns * factor].reshape(
        rows, factor, columns, factor, channels
    )
    sums = blocks.sum(axis=(1, 3), dtype=np.uint32)
    area = factor * factor
    return ((sums + area // 2) // area).astype(np.uint8)


def png(pixels: NDArray[np.uint8]) -> bytes:
    """An RGB ``uint8`` image of shape ``(height, width, 3)`` as PNG bytes."""
    height, width, channels = pixels.shape
    if channels != _CHANNELS or pixels.dtype != np.uint8 or height == 0 or width == 0:
        msg = f"PNG needs a non-empty RGB uint8 image: {pixels.shape=}, {pixels.dtype=}"
        raise ValueError(msg)
    scanlines = np.empty((height, width * _CHANNELS + 1), dtype=np.uint8)
    scanlines[:, 0] = _FILTER_NONE
    scanlines[:, 1:] = pixels.reshape(height, width * _CHANNELS)
    header = struct.pack(">IIBBBBB", width, height, 8, _RGB, 0, 0, 0)
    return b"".join(
        (
            _SIGNATURE,
            _chunk(b"IHDR", header),
            _chunk(b"IDAT", zlib.compress(scanlines.tobytes(), _LEVEL)),
            _chunk(b"IEND", b""),
        )
    )


def _chunk(kind: bytes, data: bytes) -> bytes:
    return b"".join(
        (
            struct.pack(">I", len(data)),
            kind,
            data,
            struct.pack(">I", zlib.crc32(kind + data)),
        )
    )
