from __future__ import annotations

import subprocess
import sys
import time
from typing import TYPE_CHECKING

import numpy as np
import pytest

from synthia.vision.screen import (
    Region,
    ScreenUnavailableError,
    bgra_to_rgb,
    capture,
    desktop,
)

if TYPE_CHECKING:
    import tkinter as tk
    from collections.abc import Iterator

windows_only = pytest.mark.skipif(
    sys.platform != "win32", reason="screen capture is built for Windows only"
)

# Three distinct channels, so a capture that swapped red and blue would not match.
PROBE_RGB = (0x12, 0xA4, 0xF0)
PROBE_SHOWN_TIMEOUT_S = 30.0


def test_region_refuses_an_empty_size() -> None:
    with pytest.raises(ValueError, match=r"positive size: self.width=0, self.height=5"):
        Region(left=0, top=0, width=0, height=5)


def test_region_contains_only_what_lies_wholly_inside() -> None:
    outer = Region(left=-1920, top=0, width=3840, height=1080)

    assert outer.contains(Region(left=-1920, top=0, width=3840, height=1080))
    assert outer.contains(Region(left=-10, top=10, width=20, height=20))
    assert not outer.contains(Region(left=1900, top=0, width=21, height=10))
    assert not outer.contains(Region(left=-1921, top=0, width=10, height=10))
    assert not outer.contains(Region(left=0, top=1075, width=10, height=6))


def test_bgra_to_rgb_reorders_channels_and_drops_the_fourth_byte() -> None:
    bgra = np.array([[[1, 2, 3, 255], [4, 5, 6, 0]]], dtype=np.uint8)

    rgb = bgra_to_rgb(bgra)

    assert rgb.tolist() == [[[3, 2, 1], [6, 5, 4]]]
    assert rgb.flags["C_CONTIGUOUS"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has a screen capture")
def test_capture_elsewhere_says_it_is_not_built_yet() -> None:
    with pytest.raises(ScreenUnavailableError, match=r"Windows only so far, not "):
        capture()


def _physical_rect(frame: int) -> Region:
    """Where Windows itself puts the window, asked in physical pixels."""
    assert sys.platform == "win32"
    import ctypes  # noqa: PLC0415 - Windows only
    from ctypes import wintypes  # noqa: PLC0415 - Windows only

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
    user32.SetThreadDpiAwarenessContext.argtypes = (wintypes.HANDLE,)
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    rect = wintypes.RECT()
    previous = user32.SetThreadDpiAwarenessContext(wintypes.HANDLE(-4))
    try:
        assert user32.GetWindowRect(frame, ctypes.byref(rect))
    finally:
        user32.SetThreadDpiAwarenessContext(previous)
    return Region(
        left=rect.left,
        top=rect.top,
        width=rect.right - rect.left,
        height=rect.bottom - rect.top,
    )


@pytest.fixture
def probe_window() -> Iterator[Region]:
    """A solid, borderless, topmost, layered window of ``PROBE_RGB``, and its place."""
    import tkinter as tk  # noqa: PLC0415 - only the Windows tests open a window

    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(
            f"Tk cannot start in this Python, so there is no probe window: {error}"
        )
    root.overrideredirect(boolean=True)
    root.geometry("160x90+200+200")
    root.configure(bg="#{:02x}{:02x}{:02x}".format(*PROBE_RGB))
    # An alpha below 1 makes the window layered.
    root.tk.call("wm", "attributes", root, "-topmost", 1, "-alpha", 0.999)
    try:
        yield _shown(root)
    finally:
        root.destroy()


def _shown(root: tk.Tk) -> Region:
    """The probe's place once all of it is on screen; a bound, not a timing.

    The compositor shows a new window frames after Tk maps it, seconds later on
    a busy machine (a full suite on 4 workers missed it after 10 s).
    """
    deadline = time.monotonic() + PROBE_SHOWN_TIMEOUT_S
    while time.monotonic() < deadline and not root.winfo_viewable():
        root.update()
    place = _physical_rect(int(root.wm_frame(), 16))
    shown = 0.0
    while time.monotonic() < deadline:
        root.update()
        shown = float(np.all(capture(place).pixels == PROBE_RGB, axis=2).mean())
        if shown == 1.0:
            return place
        time.sleep(0.05)
    pytest.fail(f"the probe at {place} was {shown:.0%} on screen after the wait")


@windows_only
def test_capture_finds_a_window_in_rgb_where_windows_places_it(
    probe_window: Region,
) -> None:
    whole = capture()
    rows, columns = np.nonzero(np.all(whole.pixels == PROBE_RGB, axis=2))
    assert rows.size, "the probe window is not in the capture"

    # The probe fills exactly the rectangle Windows reports, so the capture is
    # neither scaled nor shifted, and every pixel of it is the probe.
    assert rows.size == probe_window.width * probe_window.height
    assert int(columns.min()) + whole.region.left == probe_window.left
    assert int(rows.min()) + whole.region.top == probe_window.top

    part = capture(probe_window)
    assert part.pixels.shape == (probe_window.height, probe_window.width, 3)
    assert np.all(part.pixels == PROBE_RGB)


_SYSTEM_AWARE_CHILD = """
import ctypes
from ctypes import wintypes

user32 = ctypes.WinDLL("user32")
user32.SetProcessDpiAwarenessContext.argtypes = (wintypes.HANDLE,)
user32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
user32.SetThreadDpiAwarenessContext.argtypes = (wintypes.HANDLE,)
assert user32.SetProcessDpiAwarenessContext(wintypes.HANDLE(-2))

from synthia.vision.screen import desktop

found = desktop()
user32.SetThreadDpiAwarenessContext(wintypes.HANDLE(-4))
physical = [user32.GetSystemMetrics(i) for i in (76, 77, 78, 79)]
print([found.left, found.top, found.width, found.height] == physical)
"""


@windows_only
def test_desktop_is_in_physical_pixels_inside_a_system_dpi_aware_program() -> None:
    # A toolkit may make its process system DPI aware; on a scaled display the
    # metrics it then sees are stretched to the main monitor's scale.
    child = subprocess.run(  # noqa: S603 - this interpreter, a fixed script
        [sys.executable, "-c", _SYSTEM_AWARE_CHILD],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )

    assert child.stdout.strip() == "True"


@windows_only
def test_capture_refuses_a_region_outside_the_desktop() -> None:
    whole = desktop()
    beyond = Region(
        left=whole.left + whole.width - 5, top=whole.top, width=10, height=10
    )

    with pytest.raises(ValueError, match=r"reaches outside the desktop"):
        capture(beyond)
