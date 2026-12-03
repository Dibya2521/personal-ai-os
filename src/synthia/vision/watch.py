"""Watch the screen: a screenshot every interval, kept only when enough changed.

The watcher never starts on its own; the person's command starts it, and
closing the generator stops it. While the screen cannot be read, as on a
locked workstation, it waits and tries again rather than ending, and says so
once on each change of state.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from synthia.vision import screen
from synthia.vision.change import Change, SceneGate
from synthia.vision.screen import Region, Screenshot, ScreenUnavailableError

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

logger = logging.getLogger(__name__)

DEFAULT_INTERVAL_S: Final = 1.0


@dataclass(frozen=True, slots=True)
class Seen:
    """A screenshot the gate let through, and what changed in it."""

    shot: Screenshot
    change: Change


async def watch(
    *,
    region: Region | None = None,
    interval_s: float = DEFAULT_INTERVAL_S,
    gate: SceneGate | None = None,
    capture: Callable[[Region | None], Screenshot] = screen.capture,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> AsyncGenerator[Seen]:
    """Yield each screenshot of ``region`` (``None``: the desktop) worth a look.

    ``capture`` runs in a worker thread, since a copy of the desktop blocks for
    tens of milliseconds.
    """
    if interval_s <= 0:
        msg = f"interval_s must be positive: {interval_s=}"
        raise ValueError(msg)
    gate = SceneGate() if gate is None else gate
    readable = True
    while True:
        try:
            shot = await asyncio.to_thread(capture, region)
        except ScreenUnavailableError as error:
            if readable:
                logger.info("screen not readable, waiting: %s", error)
            readable = False
        else:
            if not readable:
                logger.info("screen readable again")
            readable = True
            change = gate.offer(shot)
            if change is not None:
                yield Seen(shot=shot, change=change)
        await sleep(interval_s)
