"""The commands about one conversation, answered as text, with no terminal.

A command (switch persona, allow the remote, show the budget) changes the
session or reads the gateway and says what happened in a :class:`Reply`. The
terminal prints a reply; the daemon sends it to its client. Either way the
words are the same, because they are made here once.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, Protocol

from synthia.agent.policy import Decision
from synthia.gateway.providers import REMOTE_KEY_HINT
from synthia.kernel.consent import ConsentError, Provider, Scope
from synthia.memory.store import FactKind
from synthia.persona.model import PersonaError
from synthia.server.session import TURN_RUNNING, load_image

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable
    from pathlib import Path

    from synthia.gateway.assemble import Gateway
    from synthia.gateway.types import Reasoning
    from synthia.memory.remembering import Remembering, Resumed
    from synthia.server.session import ChatSession, TurnItem

RULE_SHOWN: Final = {
    Decision.ALLOW: "",
    Decision.ASK: " | asks first",
    Decision.DENY: " | never runs",
}
NO_REMOTE: Final = f"no remote model is configured: {REMOTE_KEY_HINT}"
NO_MEMORY: Final = "nothing is remembered in this conversation"
SCREEN_TOOLS: Final = "no tools: this chat saw the screen; /reset gives them back"
ALREADY_TALKING: Final = (
    "this conversation has turns already; resume from a new chat: synthia chat --resume"
)
RESUMED_PRIVATE: Final = "the resumed conversation read private text"
REMOTE_ON_PRIVATE: Final = "remote: on, turns may leave this machine, private text too"
PRIVATE_NEEDS_LOCAL: Final = (
    "the last conversation read private text, so it can only go on with a "
    "local model that takes tools (install one with `synthia models install`) "
    "or once private text may go to the remote provider "
    "(synthia consent grant <provider> --private)"
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Reply:
    """What a command says back: lines of news, and lines of what went wrong."""

    notes: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def note(*lines: str) -> Reply:
    """Return a reply of ``lines`` of news."""
    return Reply(notes=lines)


def error(*lines: str) -> Reply:
    """Return a reply of ``lines`` saying what went wrong."""
    return Reply(errors=lines)


def counted(count: int, thing: str) -> str:
    """Return ``count`` and ``thing``, plural unless it is one."""
    return f"{count} {thing}" if count == 1 else f"{count} {thing}s"


class Talk(Protocol):
    """A conversation a terminal can hold: here, or in a daemon over the wire."""

    @property
    def persona_name(self) -> str:
        """Return the name of the persona answering."""
        ...

    def turn(
        self,
        text: str,
        *,
        images: tuple[Path, ...] = (),
        screen: bool = False,
        plan: bool = False,
        deep: bool = False,
    ) -> AsyncGenerator[TurnItem]:
        """Yield the answer as it streams, tool calls, plan marks, then the report.

        With ``deep`` the person's files are first searched deep for ``text``;
        with ``screen`` the images are of the person's screen.

        Raises:
            ImageError: If an image cannot be sent, when the call is made or
                when the turn starts.
        """
        ...

    async def think(self, level: Reasoning | None) -> Reply:
        """Set or show the thinking level."""
        ...

    async def remote(self, *, on: bool | None) -> Reply:
        """Allow, stop or show turns going to the remote model."""
        ...

    async def persona(self, key: str) -> Reply:
        """Switch persona, or list them."""
        ...

    async def adjust(self, values: dict[str, float]) -> Reply:
        """Move trait sliders."""
        ...

    async def budget(self) -> Reply:
        """Show today's remote budget."""
        ...

    async def model(self) -> Reply:
        """Show the model and the last route."""
        ...

    async def tools(self) -> Reply:
        """List the tools."""
        ...

    async def reset(self) -> Reply:
        """Forget the conversation."""
        ...

    async def private(self, *, on: bool | None) -> Reply:
        """Stop or resume remembering and tracing turns, or show which."""
        ...

    async def forget(self) -> Reply:
        """Forget the last turn."""
        ...

    async def facts(self) -> Reply:
        """List the facts learned about the person."""
        ...

    async def forget_fact(self, fact: int) -> Reply:
        """Forget one fact by its number."""
        ...

    async def forget_about(self, words: str) -> Reply:
        """Forget every fact and turn holding all of ``words``."""
        ...

    async def resume(self) -> Reply:
        """Take up the newest remembered conversation, before any turn."""
        ...


type AskConsent = Callable[[Provider], Awaitable[bool | None]]


async def never_asked(_receiver: Provider) -> bool | None:
    """Answer no consent question: nobody is there to ask."""
    return None


class Conversation:
    """One conversation and the commands about it.

    ``ask_consent`` asks the person whether this chat's text may go to the
    named provider: True or False is their answer, None means they could not
    be asked.
    """

    def __init__(
        self,
        session: ChatSession,
        gateway: Gateway,
        ask_consent: AskConsent = never_asked,
    ) -> None:
        self.session = session
        self.gateway = gateway
        self.learning: asyncio.Task[int | None] | None = None
        self._resuming = False
        self._ask_consent = ask_consent

    @property
    def persona_name(self) -> str:
        """Return the name of the persona answering."""
        return self.session.persona.name

    async def turn(
        self,
        text: str,
        *,
        images: tuple[Path, ...] = (),
        screen: bool = False,
        plan: bool = False,
        deep: bool = False,
    ) -> AsyncGenerator[TurnItem]:
        """Yield the answer as it streams, tool calls, plan marks, then the report.

        With ``screen`` the images are of the person's screen, so they leave
        the machine only with the provider's ``screen`` consent.

        Raises:
            ImageError: When the turn starts, if an image is missing, of the
                wrong kind or too large.
        """
        # Up to 20 MB read, maybe from a drive mapped to a share: off the loop.
        loaded = [
            replace(await asyncio.to_thread(load_image, path), screen=screen)
            for path in images
        ]
        async with aclosing(
            self.session.turn(text, *loaded, plan=plan, deep=deep)
        ) as steps:
            async for step in steps:
                yield step

    async def think(self, level: Reasoning | None) -> Reply:
        """Set how much each answer may think, or with None say what it is."""
        if level is not None:
            self.session.reasoning = level
        return note(f"thinking: {self.session.reasoning.value}")

    async def remote(self, *, on: bool | None) -> Reply:
        """Allow or stop turns going to the remote model, or with None say which.

        The person's choice is kept even in a chat that holds private text,
        which stays on this machine unless private text may go to the
        provider, so the chat goes remote after /reset.
        """
        remote = self.gateway.router.remote
        if on and remote is None:
            return error(NO_REMOTE)
        if on and remote is not None:
            refused = await self._consented(remote.receiver)
            if refused is not None:
                return refused
        if on is not None:
            self.session.use_remote = on
        if self.session.use_remote and self.learning is None:
            # Not before remote is on, so the key never leaves unasked; beside
            # the turns, so no answer waits for it.
            self.learning = asyncio.get_running_loop().create_task(
                self.gateway.learn_daily_cap()
            )
        confinement = self.session.confinement
        if self.session.use_remote and confinement.confined:
            if self.gateway.router.private_may_leave:
                return note(REMOTE_ON_PRIVATE)
            return note(
                f"remote: stays off in this chat: {confinement.reason}; "
                "/reset starts a chat that may leave this machine"
            )
        if self.session.use_remote:
            return note("remote: on, turns may leave this machine")
        return note("remote: off, every turn stays on this machine")

    async def _consented(self, receiver: Provider) -> Reply | None:
        """Return None once ``receiver`` may receive this chat, else why not.

        The person is asked only when no yes is recorded, and their answer is
        recorded either way.
        """
        provider = receiver.name
        book = self.gateway.consent
        try:
            if book.granted(receiver, Scope.CHAT):
                return None
        except ConsentError as problem:
            return error(str(problem))
        said = await self._ask_consent(receiver)
        if said is None:
            return error(
                f"remote: stays off, {provider} has no consent and this client "
                f"cannot ask; run synthia consent grant {provider}"
            )
        try:
            book.decide(receiver, Scope.CHAT, granted=said, by="chat")
        except ConsentError as problem:
            return error(str(problem))
        if said:
            return None
        return note(
            f"remote: stays off, {provider} refused; every turn stays on this machine"
        )

    async def persona(self, key: str) -> Reply:
        """Continue as the persona ``key``; an empty key lists them."""
        if not key:
            return note(f"personas: {', '.join(self.session.persona_names())}")
        try:
            self.session.switch(key)
        except PersonaError as problem:
            return error(str(problem))
        return self._now()

    async def adjust(self, values: dict[str, float]) -> Reply:
        """Move some trait sliders of the current persona."""
        try:
            self.session.adjust(values)
        except PersonaError as problem:
            return error(str(problem))
        return self._now()

    async def budget(self) -> Reply:
        """Say how much of today's remote budget is used."""
        health = self.gateway.health
        if health is None:
            return note("no remote model is configured, so there is no budget")
        status = await health.ledger.status(health.provider)
        return note(
            f"{status.used} of {status.cap} remote requests used today (UTC); "
            f"{status.remaining} left, {health.reserve} kept in reserve"
        )

    async def model(self) -> Reply:
        """Say what the model behind the router can do, and where the last turn went."""
        info = self.gateway.router.info
        images = "yes" if info.vision else "no"
        tools = "yes" if info.tools else "no"
        first = f"context {info.context_window} tokens, images {images}, tools {tools}"
        last = self.session.routes.decision
        if last is None:
            return note(first, "no turn yet")
        return note(first, f"last turn: {last.route} to {last.model} ({last.reason})")

    async def tools(self) -> Reply:
        """List the tools, where each works, what it may change and whether it asks."""
        if self.session.confinement.saw_screen:
            return note(SCREEN_TOOLS)
        tools = list(self.session.tools)
        if not tools:
            return note("no tools")
        return note(
            *(
                f"{tool.spec.name} | {tool.reach.value}, {tool.effect.value}"
                f"{RULE_SHOWN[self.session.policy.decide(tool)]} | "
                f"{tool.spec.description}"
                for tool in tools
            )
        )

    async def reset(self) -> Reply:
        """Forget the conversation so far; refused while a turn of it runs.

        A running turn would write its history back after the reset, and a
        chat it had confined would be opened under it.
        """
        if self.session.turning:
            return error(TURN_RUNNING)
        self.session.reset()
        return note("conversation forgotten")

    async def private(self, *, on: bool | None) -> Reply:
        """Stop or resume remembering and tracing turns, or with None say which.

        A switch is refused while a turn runs, which was traced from its start.
        """
        if on is not None:
            if self.session.turning:
                return error(TURN_RUNNING)
            self.session.private = on
        if self.session.memory is None:
            state = (
                "on, nothing from here on is kept" if self.session.private else "off"
            )
            return note(f"private: {state}", NO_MEMORY)
        if self.session.private:
            return note("private: on, nothing from here on is remembered or traced")
        return note("private: off, each finished turn is remembered")

    async def forget(self) -> Reply:
        """Take the last turn out of the conversation and out of memory.

        Refused while a turn runs, which would put its history back.
        """
        if self.session.turning:
            return error(TURN_RUNNING)
        if not self.session.drop_last():
            return note("no turn to forget")
        memory = self.session.memory
        if memory is not None:
            try:
                await memory.forget_last()
            except (sqlite3.Error, OSError) as problem:
                logger.exception("a turn was not forgotten")
                return error(f"the last turn could not be forgotten: {problem}")
        return note("the last turn is forgotten")

    async def facts(self) -> Reply:
        """List the facts held about the person, newest first, by number."""
        memory = self.session.memory
        if memory is None:
            return note(NO_MEMORY)
        try:
            held = await memory.facts()
        except (sqlite3.Error, OSError) as problem:
            logger.exception("facts were not read")
            return error(f"the facts could not be read: {problem}")
        if not held:
            return note("no facts learned yet")
        return note(
            *(
                f"{fact.id}  {fact.text}"
                + (" (preference)" if fact.kind is FactKind.PREFERENCE else "")
                for fact in held
            )
        )

    async def forget_fact(self, fact: int) -> Reply:
        """Forget the fact numbered ``fact``; it leaves the next turn's prompt."""
        memory = self.session.memory
        if memory is None:
            return note(NO_MEMORY)
        try:
            forgotten = await memory.forget_fact(fact)
        except (sqlite3.Error, OSError) as problem:
            logger.exception("a fact was not forgotten")
            return error(f"fact {fact} could not be forgotten: {problem}")
        if forgotten is None:
            return error(f"there is no fact {fact}; /facts lists them")
        return note(f"forgot fact {fact}: {forgotten.text}")

    async def forget_about(self, words: str) -> Reply:
        """Forget every fact and remembered turn holding all of ``words``."""
        memory = self.session.memory
        if memory is None:
            return note(NO_MEMORY)
        try:
            forgotten = await memory.forget_about(words)
        except (sqlite3.Error, OSError) as problem:
            logger.exception("a topic was not forgotten")
            return error(f"{words!r} could not be forgotten: {problem}")
        said = (
            f"forgot {counted(forgotten.facts, 'fact')} and "
            f"{counted(len(forgotten.turns), 'turn')} holding all of: {words}"
        )
        if not forgotten.facts and not forgotten.turns:
            return note(said)
        return note(said, "this conversation keeps what was said in it until /reset")

    async def resume(self) -> Reply:
        """Take up the newest remembered conversation, before any turn of this one.

        Its turns come back into the history and its last persona answers;
        what is said from here on is remembered as part of it. A conversation
        that held private text is taken up only where it can stay on this
        machine, and this chat is then confined.
        """
        memory = self.session.memory
        if memory is None:
            return note(NO_MEMORY)
        if self.session.history or self.session.turning or self._resuming:
            return error(ALREADY_TALKING)
        self._resuming = True
        try:
            earlier = await memory.resume()
        except (sqlite3.Error, OSError) as problem:
            logger.exception("an earlier conversation was not read")
            return error(f"the earlier conversation could not be read: {problem}")
        finally:
            self._resuming = False
        if earlier is None:
            return note("no earlier conversation to resume")
        return self._resumed(memory, earlier)

    def _resumed(self, memory: Remembering, earlier: Resumed) -> Reply:
        if any(turn.confined for turn in earlier.turns):
            if not self.gateway.router.can_keep_private:
                memory.begin_again()
                return error(PRIVATE_NEEDS_LOCAL)
            self.session.confinement.confine(RESUMED_PRIVATE)
        if any(turn.screen for turn in earlier.turns):
            self.session.confinement.see_screen()
        kept = self.session.resume(earlier.turns, earlier.persona)
        when = earlier.turns[-1].at.astimezone().strftime("%Y-%m-%d %H:%M")
        resumed = (
            f"resumed the conversation of {when}: "
            f"{counted(kept, 'turn')}, as {self.session.persona.name}"
        )
        left = len(earlier.turns) - kept
        if not left:
            return note(resumed)
        return note(
            resumed,
            f"{counted(left, 'older turn')} did not fit the context window; "
            "search_memory can still find them",
        )

    async def close(self) -> None:
        """Stop asking for the daily cap, and the summary, if still under way."""
        if self.learning is not None:
            self.learning.cancel()
            await asyncio.wait([self.learning])
        await self.session.close()

    def _now(self) -> Reply:
        persona = self.session.persona
        sliders = ", ".join(
            f"{k}={v:g}" for k, v in persona.traits.model_dump().items()
        )
        return note(f"now {persona.name}: {sliders}")
