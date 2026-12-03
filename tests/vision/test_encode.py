from __future__ import annotations

import base64
import struct
import sys
import zlib

import numpy as np
import pytest

from synthia.vision.encode import MAX_SIDE_PX, png, shrink


def _chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    found: list[tuple[bytes, bytes]] = []
    at = 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        kind = data[at + 4 : at + 8]
        body = data[at + 8 : at + 8 + length]
        (crc,) = struct.unpack(">I", data[at + 8 + length : at + 12 + length])
        assert crc == zlib.crc32(kind + body), kind
        found.append((kind, body))
        at += 12 + length
    return found


def _decode(data: bytes) -> np.ndarray:
    """A reader written from the PNG spec, for filter-0 RGB images only."""
    chunks = _chunks(data)
    assert [kind for kind, _ in chunks] == [b"IHDR", b"IDAT", b"IEND"]
    width, height, depth, colour, _, _, interlace = struct.unpack(
        ">IIBBBBB", chunks[0][1]
    )
    assert (depth, colour, interlace) == (8, 2, 0)
    raw = np.frombuffer(zlib.decompress(chunks[1][1]), dtype=np.uint8)
    lines = raw.reshape(height, width * 3 + 1)
    assert not lines[:, 0].any()
    return lines[:, 1:].reshape(height, width, 3)


def test_png_round_trips_every_pixel_of_an_odd_sized_image() -> None:
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 256, size=(7, 13, 3), dtype=np.uint8)

    assert np.array_equal(_decode(png(pixels)), pixels)


@pytest.mark.skipif(sys.platform != "win32", reason="Tk needs a display")
def test_tk_reads_the_png_to_the_same_pixels() -> None:
    import tkinter as tk  # noqa: PLC0415 - an independent PNG reader, Windows only

    pixels = np.array(
        [
            [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            [[18, 164, 240], [0, 0, 0], [255, 255, 255]],
        ],
        dtype=np.uint8,
    )
    root = tk.Tk()
    try:
        image = tk.PhotoImage(
            master=root, data=base64.b64encode(png(pixels)), format="png"
        )
        read = [[tuple(image.get(x, y)) for x in range(3)] for y in range(2)]
    finally:
        root.destroy()

    assert read == [[tuple(int(c) for c in p) for p in row] for row in pixels]


def test_png_refuses_what_is_not_a_non_empty_rgb_byte_image() -> None:
    for bad in (
        np.zeros((2, 2, 4), dtype=np.uint8),
        np.zeros((2, 2, 3), dtype=np.uint16),
        np.zeros((0, 2, 3), dtype=np.uint8),
    ):
        with pytest.raises(ValueError, match=r"non-empty RGB uint8"):
            png(bad)  # pyright: ignore[reportArgumentType] - wrong on purpose


def test_shrink_keeps_an_image_that_already_fits() -> None:
    pixels = np.zeros((720, MAX_SIDE_PX, 3), dtype=np.uint8)

    assert shrink(pixels) is pixels


def test_shrink_averages_whole_blocks_rounding_to_nearest() -> None:
    pixels = np.zeros((4, 6, 3), dtype=np.uint8)
    pixels[0:2, 0:2] = [[0, 0, 0], [1, 1, 1]], [[1, 1, 1], [0, 0, 0]]  # mean 0.5 -> 1
    pixels[2:4, 4:6] = 255

    out = shrink(pixels, max_side=3)

    assert out.shape == (2, 3, 3)
    assert out[0, 0].tolist() == [1, 1, 1]
    assert out[1, 2].tolist() == [255, 255, 255]
    assert out[0, 1].tolist() == [0, 0, 0]


@pytest.mark.parametrize(
    ("height", "width", "expected"),
    [(1080, 1920, (540, 960)), (1080, 3840, (360, 1280)), (1081, 2561, (360, 853))],
)
def test_shrink_brings_the_long_side_within_the_limit(
    height: int, width: int, expected: tuple[int, int]
) -> None:
    out = shrink(np.zeros((height, width, 3), dtype=np.uint8))

    assert out.shape[:2] == expected
    assert max(out.shape[:2]) <= MAX_SIDE_PX


def test_shrink_refuses_a_limit_below_one() -> None:
    with pytest.raises(ValueError, match=r"max_side must be positive"):
        shrink(np.zeros((2, 2, 3), dtype=np.uint8), max_side=0)
