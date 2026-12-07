"""What ``synthia look`` does: show the model the screen once and ask about it."""

from __future__ import annotations

from contextlib import aclosing
from typing import TYPE_CHECKING, Final

from synthia.gateway.types import ChatChunk
from synthia.interfaces.daemon_client import conversation, current_daemon
from synthia.server.session import TurnReport
from synthia.vision import screen
from synthia.vision.encode import png, shrink

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from synthia.interfaces.daemon_client import Consenting
    from synthia.server.conversation import Reply, Talk
    from synthia.vision.screen import Region, Screenshot

DEFAULT_QUESTION: Final = "What is on my screen?"


STAYED_PRIVATE: Final = (
    "the screen stayed on this machine: the question recalled private text"
)


def stayed_local(provider: str) -> str:
    """Return the line saying the screen stayed on this machine, and the way out."""
    return (
        f"the screen stayed on this machine: {provider} has no consent for images "
        f"of the screen; synthia consent grant {provider} --screen allows it"
    )


def held_line(report: TurnReport, provider: str) -> str | None:
    """Return why the screen stayed on this machine, or ``None`` if nothing held it."""
    if report.no_screen_consent:
        return stayed_local(provider)
    if report.held_private:
        return STAYED_PRIVATE
    return None


def screen_png(
    capture: Callable[[Region | None], Screenshot] = screen.capture,
) -> bytes:
    """Capture every monitor and return it as a PNG a vision model can read.

    Raises:
        ScreenUnavailableError: If the screen cannot be read, as when locked.
    """
    return png(shrink(capture(None).pixels))


async def look(
    talk: Talk, question: str, image: Path, write: Callable[[str], None]
) -> TurnReport | None:
    """Ask ``question`` about the screen in ``image``, writing the answer as it comes.

    The image goes as the person's screen, so it leaves the machine only with
    the remote provider's ``screen`` consent.

    Raises:
        ImageError: If the image could not be read.
        GatewayError: If no model could answer.
    """
    report: TurnReport | None = None
    steps = talk.turn(question, images=(image,), screen=True)
    async with aclosing(steps):
        async for step in steps:
            if isinstance(step, ChatChunk):
                write(step.text)
            elif isinstance(step, TurnReport):
                report = step
    return report


async def refuse_every_tool(_tool: str, _arguments: str, *, confined: bool) -> bool:
    """Answer no to every tool the model asks to run."""
    del confined
    return False


async def look_through_daemon(  # noqa: PLR0913 - each is a separate choice of the caller
    home: Path,
    question: str,
    image: Path,
    *,
    use_remote: bool,
    consent: Consenting,
    write: Callable[[str], None],
    told: Callable[[Reply], None],
) -> TurnReport | None:
    """Ask the running daemon, starting it if needed, about the screen in ``image``.

    The turn is not remembered, and no tool runs. With ``use_remote`` remote
    is switched on first, as ``/remote on`` does, and ``consent`` asks for the
    chat's yes if none is saved; ``told`` gets that switch's reply.

    Raises:
        DaemonError: If the daemon cannot be started.
        ImageError: If the daemon could not read the image.
        GatewayError: If no model could answer.
    """
    info = await current_daemon(home)
    async with conversation(info, refuse_every_tool, consent) as talk:
        await talk.private(on=True)
        if use_remote:
            told(await talk.remote(on=True))
        return await look(talk, question, image, write)
