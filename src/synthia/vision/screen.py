"""Pixels from the screen, as RGB arrays.

Windows only so far. GDI copies the virtual desktop, every monitor in one
coordinate space, into a bitmap the program owns. The copy runs with the
calling thread made per-monitor DPI aware, so a display scaled to 150 % gives
its real pixels rather than a blurred stand-in, and the process-wide setting is
left alone.

The pixels stay in this process. Sending them anywhere is a separate decision
made above this module.
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from synthia.kernel.errors import SynthiaError

if TYPE_CHECKING:
    from collections.abc import Generator

    from numpy.typing import NDArray


class ScreenUnavailableError(SynthiaError):
    """The screen cannot be read on this system, or the system refused a copy."""


@dataclass(frozen=True, slots=True)
class Region:
    """A rectangle of the virtual desktop, in physical pixels.

    ``left`` and ``top`` can be negative: a monitor placed left of or above the
    main one has negative coordinates.
    """

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            msg = f"a region needs a positive size: {self.width=}, {self.height=}"
            raise ValueError(msg)

    def contains(self, other: Region) -> bool:
        """Whether ``other`` lies wholly inside this region."""
        return (
            other.left >= self.left
            and other.top >= self.top
            and other.left + other.width <= self.left + self.width
            and other.top + other.height <= self.top + self.height
        )


@dataclass(frozen=True, slots=True)
class Screenshot:
    """One copy of a screen region.

    ``pixels`` has shape ``(height, width, 3)``, RGB, ``uint8``, top row first.
    ``captured_ns`` is on the :func:`time.perf_counter_ns` clock, the one
    :class:`synthia.voice.audio.Frame` uses, so sight and sound line up.
    """

    pixels: NDArray[np.uint8]
    region: Region
    captured_ns: int


def bgra_to_rgb(bgra: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """GDI's 32-bit BGRA rows as contiguous RGB; the unused fourth byte is dropped."""
    # Plane by plane: one reversed-stride copy of all three is about a third slower.
    rgb = np.empty((*bgra.shape[:2], 3), dtype=np.uint8)
    rgb[..., 0] = bgra[..., 2]
    rgb[..., 1] = bgra[..., 1]
    rgb[..., 2] = bgra[..., 0]
    return rgb


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _USER32 = ctypes.WinDLL("user32", use_last_error=True)
    _GDI32 = ctypes.WinDLL("gdi32", use_last_error=True)

    _USER32.GetSystemMetrics.restype = ctypes.c_int
    _USER32.GetSystemMetrics.argtypes = (ctypes.c_int,)
    _USER32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
    _USER32.SetThreadDpiAwarenessContext.argtypes = (wintypes.HANDLE,)
    _USER32.GetDC.restype = wintypes.HDC
    _USER32.GetDC.argtypes = (wintypes.HWND,)
    _USER32.ReleaseDC.restype = ctypes.c_int
    _USER32.ReleaseDC.argtypes = (wintypes.HWND, wintypes.HDC)
    _GDI32.CreateCompatibleDC.restype = wintypes.HDC
    _GDI32.CreateCompatibleDC.argtypes = (wintypes.HDC,)
    _GDI32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    _GDI32.CreateCompatibleBitmap.argtypes = (wintypes.HDC, ctypes.c_int, ctypes.c_int)
    _GDI32.SelectObject.restype = wintypes.HGDIOBJ
    _GDI32.SelectObject.argtypes = (wintypes.HDC, wintypes.HGDIOBJ)
    _GDI32.BitBlt.restype = wintypes.BOOL
    _GDI32.BitBlt.argtypes = (
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.DWORD,
    )
    _GDI32.GetDIBits.restype = ctypes.c_int
    _GDI32.GetDIBits.argtypes = (
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        wintypes.LPVOID,
        wintypes.LPVOID,
        wintypes.UINT,
    )
    _GDI32.DeleteObject.restype = wintypes.BOOL
    _GDI32.DeleteObject.argtypes = (wintypes.HGDIOBJ,)
    _GDI32.DeleteDC.restype = wintypes.BOOL
    _GDI32.DeleteDC.argtypes = (wintypes.HDC,)

    _SM_XVIRTUALSCREEN: Final = 76
    _SM_YVIRTUALSCREEN: Final = 77
    _SM_CXVIRTUALSCREEN: Final = 78
    _SM_CYVIRTUALSCREEN: Final = 79
    _PER_MONITOR_AWARE_V2: Final = wintypes.HANDLE(-4)
    # The window manager composes layered windows before the copy, so CAPTUREBLT,
    # slower and flickering the cursor, is not needed to include them.
    _SRCCOPY: Final = 0x00CC0020
    _BI_RGB: Final = 0
    _DIB_RGB_COLORS: Final = 0
    _BGRA: Final = 4

    class _BitmapInfoHeader(ctypes.Structure):
        _fields_ = (
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        )

    class _BitmapInfo(ctypes.Structure):
        _fields_ = (
            ("bmiHeader", _BitmapInfoHeader),
            ("bmiColors", wintypes.DWORD * 3),
        )

    def _require[T](result: T, call: str) -> T:
        if not result:
            reason = ctypes.FormatError(ctypes.get_last_error())
            msg = f"{call} failed: {reason}"
            raise ScreenUnavailableError(msg)
        return result

    @contextmanager
    def _physical_pixels() -> Generator[None]:
        # Null means Windows before 10 1607: the copy keeps the process's awareness.
        previous = _USER32.SetThreadDpiAwarenessContext(_PER_MONITOR_AWARE_V2)
        try:
            yield
        finally:
            if previous:
                _USER32.SetThreadDpiAwarenessContext(previous)

    def _virtual_desktop() -> Region:
        return Region(
            left=_USER32.GetSystemMetrics(_SM_XVIRTUALSCREEN),
            top=_USER32.GetSystemMetrics(_SM_YVIRTUALSCREEN),
            width=_USER32.GetSystemMetrics(_SM_CXVIRTUALSCREEN),
            height=_USER32.GetSystemMetrics(_SM_CYVIRTUALSCREEN),
        )

    def _copy(region: Region) -> NDArray[np.uint8]:
        screen = _require(_USER32.GetDC(None), "GetDC")
        try:
            memory = _require(_GDI32.CreateCompatibleDC(screen), "CreateCompatibleDC")
            try:
                bitmap = _require(
                    _GDI32.CreateCompatibleBitmap(screen, region.width, region.height),
                    "CreateCompatibleBitmap",
                )
                try:
                    return _blit(screen, memory, bitmap, region)
                finally:
                    _GDI32.DeleteObject(bitmap)
            finally:
                _GDI32.DeleteDC(memory)
        finally:
            _USER32.ReleaseDC(None, screen)

    def _blit(
        screen: int, memory: int, bitmap: int, region: Region
    ) -> NDArray[np.uint8]:
        previous = _GDI32.SelectObject(memory, bitmap)
        try:
            _require(
                _GDI32.BitBlt(
                    memory,
                    0,
                    0,
                    region.width,
                    region.height,
                    screen,
                    region.left,
                    region.top,
                    _SRCCOPY,
                ),
                "BitBlt",
            )
        finally:
            _GDI32.SelectObject(memory, previous)
        info = _BitmapInfo()
        info.bmiHeader.biSize = ctypes.sizeof(_BitmapInfoHeader)
        info.bmiHeader.biWidth = region.width
        # Negative height asks for the top row first.
        info.bmiHeader.biHeight = -region.height
        info.bmiHeader.biPlanes = 1
        info.bmiHeader.biBitCount = 8 * _BGRA
        info.bmiHeader.biCompression = _BI_RGB
        bgra = np.empty((region.height, region.width, _BGRA), dtype=np.uint8)
        rows = _GDI32.GetDIBits(
            memory,
            bitmap,
            0,
            region.height,
            bgra.ctypes.data,
            ctypes.byref(info),
            _DIB_RGB_COLORS,
        )
        _require(rows == region.height, "GetDIBits")
        return bgra

    def desktop() -> Region:
        """The smallest rectangle around every monitor, in physical pixels."""
        with _physical_pixels():
            return _virtual_desktop()

    def capture(region: Region | None = None) -> Screenshot:
        """Copy ``region`` of the screen, or the whole virtual desktop for ``None``.

        Blocking, tens of milliseconds for a full HD screen: call it through
        :func:`asyncio.to_thread` from a coroutine.

        Raises:
            ValueError: ``region`` reaches outside the virtual desktop, where
                GDI would return black rather than fail.
            ScreenUnavailableError: Windows refused the copy, as it does on a
                locked workstation or with no interactive desktop.
        """
        with _physical_pixels():
            whole = _virtual_desktop()
            wanted = whole if region is None else region
            if not whole.contains(wanted):
                msg = f"{wanted!r} reaches outside the desktop {whole!r}"
                raise ValueError(msg)
            captured_ns = time.perf_counter_ns()
            bgra = _copy(wanted)
        return Screenshot(
            pixels=bgra_to_rgb(bgra), region=wanted, captured_ns=captured_ns
        )

else:
    _NOT_BUILT: Final = (
        f"screen capture is built for Windows only so far, not {sys.platform}"
    )

    def desktop() -> Region:
        """The virtual desktop; screen capture is built for Windows only so far."""
        raise ScreenUnavailableError(_NOT_BUILT)

    def capture(region: Region | None = None) -> Screenshot:
        """Copy the screen; screen capture is built for Windows only so far."""
        del region
        raise ScreenUnavailableError(_NOT_BUILT)
