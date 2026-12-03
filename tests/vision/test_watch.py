from __future__ import annotations

import threading
from contextlib import aclosing
from typing import TYPE_CHECKING

import numpy as np
import pytest

from synthia.vision.screen import Region, Screenshot, ScreenUnavailableError
from synthia.vision.watch import watch

if TYPE_CHECKING:
    from collections.abc import Iterator

REGION = Region(left=0, top=0, width=32, height=32)


def _shot(value: int) -> Screenshot:
    pixels = np.full((32, 32, 3), value, dtype=np.uint8)
    return Screenshot(pixels=pixels, region=REGION, captured_ns=value)


class _Screen:
    """Hands out scripted screenshots and refusals, noting each call's thread."""

    def __init__(self, script: list[int | None]) -> None:
        self._script: Iterator[int | None] = iter(script)
        self.threads: list[int] = []

    def __call__(self, region: Region | None) -> Screenshot:
        assert region == REGION
        self.threads.append(threading.get_ident())
        value = next(self._script)
        if value is None:
            msg = "BitBlt failed: Access is denied."
            raise ScreenUnavailableError(msg)
        return _shot(value)


class _Clock:
    def __init__(self) -> None:
        self.slept: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.slept.append(seconds)


async def _collect(
    script: list[int | None], wanted: int
) -> tuple[list[int], _Screen, _Clock]:
    fake, clock = _Screen(script), _Clock()
    seen: list[int] = []
    async with aclosing(
        watch(region=REGION, interval_s=0.5, capture=fake, sleep=clock)
    ) as frames:
        async for frame in frames:
            seen.append(frame.shot.captured_ns)
            if len(seen) == wanted:
                break
    return seen, fake, clock


async def test_watch_yields_the_first_screen_and_then_only_changes() -> None:
    seen, fake, clock = await _collect([1, 1, 1, 2, 2, 3], wanted=3)

    assert seen == [1, 2, 3]
    assert len(fake.threads) == 6
    assert clock.slept == [0.5] * 5


async def test_watch_captures_off_the_event_loop_thread() -> None:
    _, fake, _ = await _collect([1], wanted=1)

    assert threading.get_ident() not in fake.threads


async def test_watch_waits_through_a_locked_screen_and_says_so_once_each_way(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO", logger="synthia.vision.watch")

    seen, _, _ = await _collect([1, None, None, None, 2], wanted=2)

    assert seen == [1, 2]
    assert [r.getMessage() for r in caplog.records] == [
        "screen not readable, waiting: BitBlt failed: Access is denied.",
        "screen readable again",
    ]


async def test_watch_refuses_an_interval_below_zero() -> None:
    with pytest.raises(ValueError, match=r"interval_s must be positive"):
        await anext(watch(interval_s=0))
