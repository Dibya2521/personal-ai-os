"""What ``synthia watch`` does: ask about the screen each time enough of it changed."""

from __future__ import annotations

import asyncio
import time
from contextlib import aclosing
from typing import TYPE_CHECKING, Final

from synthia.interfaces.daemon_client import DaemonError, conversation, current_daemon
from synthia.interfaces.look import look, refuse_every_tool
from synthia.vision.encode import png, shrink

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable
    from pathlib import Path

    from synthia.interfaces.daemon_client import Consenting
    from synthia.server.conversation import Reply
    from synthia.server.session import TurnReport
    from synthia.vision.screen import Region, Screenshot
    from synthia.vision.watch import Seen

DEFAULT_EVERY_S: Final = 60
"""At most one ask a minute, so a watch left running for an hour asks at most
60 times, under a third of the remote model's default 200 requests a day."""
DEFAULT_MAX_ASKS: Final = 20
"""A run stops by itself after 20 asks: a tenth of the default 200 remote
requests a day, however long the screen keeps changing."""


class CountedCapture:
    """A screen capture that counts how many screenshots it took."""

    def __init__(self, capture: Callable[[Region | None], Screenshot]) -> None:
        """Count the screenshots ``capture`` takes."""
        self.capture = capture
        self.taken = 0

    def __call__(self, region: Region | None) -> Screenshot:
        """Take a screenshot of ``region`` and count it."""
        shot = self.capture(region)
        self.taken += 1
        return shot


async def paced(
    frames: AsyncGenerator[Seen],
    *,
    every_s: float,
    max_asks: int,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> AsyncGenerator[Seen]:
    """Yield at most ``max_asks`` frames, each at least ``every_s`` after the last.

    The wait starts when a frame is yielded and covers the time its caller
    spent on it. The frames are not read meanwhile, so the next one shows the
    screen as it is once the wait is over, measured against the last one
    yielded. ``frames`` is closed when this ends, however it ends.
    """
    if every_s <= 0 or max_asks <= 0:
        msg = f"both must be positive: {every_s=}, {max_asks=}"
        raise ValueError(msg)
    yielded = 0
    async with aclosing(frames) as each:
        async for seen in each:
            started = clock()
            yield seen
            yielded += 1
            if yielded == max_asks:
                return
            if (left := every_s - (clock() - started)) > 0:
                await sleep(left)


async def watch_through_daemon(  # noqa: PLR0913 - each is a separate choice of the caller
    home: Path,
    question: str,
    frames: AsyncGenerator[Seen],
    folder: Path,
    *,
    use_remote: bool,
    consent: Consenting,
    write: Callable[[str], None],
    told: Callable[[Reply], None],
    seeing: Callable[[Seen], None],
    answered: Callable[[TurnReport | None], None],
) -> None:
    """Ask the running daemon ``question`` about each of ``frames``, until they end.

    One conversation serves the whole watch. It is private, so nothing is
    remembered, no tool runs, and it is forgotten before each ask, so each
    request carries only the screen it asks about. Each screen is written to
    ``folder`` as a PNG for the daemon to read. ``seeing`` hears of a frame
    before its answer streams through ``write``, and ``answered`` gets the
    turn's report, ``None`` if the answer was cut off before its end. With
    ``use_remote`` remote is switched on first, as ``/remote on`` does, and
    ``consent`` asks for the chat's yes if none is saved; ``told`` gets that
    switch's reply.

    Raises:
        DaemonError: If the daemon cannot be started, or will not forget.
        ImageError: If the daemon could not read a screen.
        GatewayError: If no model could answer.
    """
    info = await current_daemon(home)
    image = folder / "screen.png"
    async with conversation(info, refuse_every_tool, consent) as talk:
        await talk.private(on=True)
        if use_remote:
            told(await talk.remote(on=True))
        async with aclosing(frames) as each:
            async for seen in each:
                forgot = await talk.reset()
                if forgot.errors:
                    msg = f"the daemon kept the last screen: {'; '.join(forgot.errors)}"
                    raise DaemonError(msg)
                image.write_bytes(png(shrink(seen.shot.pixels)))
                seeing(seen)
                answered(await look(talk, question, image, write))
