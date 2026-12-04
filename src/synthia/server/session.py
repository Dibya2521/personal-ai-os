"""One conversation: its history, its persona, and a report on each turn.

The session knows nothing about terminals, so a web UI or a voice loop can
drive the same object later. Only a turn that finished enters the history and
the memory: an answer that failed or was interrupted is dropped whole, question
and all, so the model is never shown half of an exchange as if it had happened.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import json
import logging
import os
import secrets
import time
from contextlib import aclosing
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Final

from synthia.agent.loop import (
    Agent,
    Finished,
    Limits,
    ModelChunk,
    ModelTurn,
    ToolFinished,
    ToolStarted,
    failure,
)
from synthia.agent.plan import PlanAnswerBegun, Planned, Planner, PlanStepBegun
from synthia.agent.policy import Policy, nobody_approves
from synthia.agent.quoting import flags, quote
from synthia.agent.tools import GatedToolbox, Toolbox, ToolError
from synthia.agent.trace import utc_now
from synthia.gateway.confinement import CONFINEMENT, Confinement
from synthia.gateway.errors import GatewayError, IncompleteResponseError
from synthia.gateway.router import RouteDecided, RouteReason
from synthia.gateway.types import (
    ChatChunk,
    ChatRequest,
    ChatResponse,
    ImagePart,
    Message,
    Reasoning,
    ToolCall,
    ToolSpec,
)
from synthia.kernel.files import on_network_drive
from synthia.knowledge.tool import CITED, DEEP, SEARCH_KNOWLEDGE
from synthia.memory.store import ToolUse, Turn
from synthia.memory.window import ContextWindow, message_chars, tools_chars

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Iterable
    from pathlib import Path

    from synthia.agent.plan import PlanEvent
    from synthia.agent.policy import Approver
    from synthia.agent.tools import Tool
    from synthia.agent.trace import Trace
    from synthia.gateway.protocol import ChatModel
    from synthia.kernel.bus import Event
    from synthia.memory.remembering import Remembering
    from synthia.memory.store import Remembered
    from synthia.memory.summary import Summarizer
    from synthia.persona.library import PersonaLibrary
    from synthia.persona.model import Persona

logger = logging.getLogger(__name__)

MEDIA_TYPES: Final = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
# Inline images grow a third as base64; a wrong path (a video renamed .png)
# should fail here, not as a request of hundreds of megabytes.
MAX_IMAGE_BYTES: Final = 20 * 1024 * 1024
# Each turn's depth is decided from what it asks, until the user sets a level.
DEFAULT_REASONING: Final = Reasoning.AUTO
# No deadline: the answer streams in view and Ctrl+C stops it when the person
# chooses; a long local answer at 2 threads can pass the agent's 5 minutes.
CHAT_LIMITS: Final = Limits(deadline_s=None)
PINNED_TOKENS: Final = 1000
NO_KNOWLEDGE_INDEX: Final = (
    "this chat has no knowledge index to search deep: it needs an embedding "
    "model; install one with `synthia models install`"
)
DEEP_CALL_ID_BYTES: Final = 8
TURN_RUNNING: Final = "a turn is still running: wait for its answer, or stop it first"

type PlanMark = Planned | PlanStepBegun | PlanAnswerBegun
"""Where a planned turn is: the plan made, a step begun, the answer begun."""
type TurnItem = ChatChunk | ToolFinished | PlanMark | TurnReport
"""What a turn yields: streamed answer, tool calls, plan marks, then its report."""


class ImageError(ValueError):
    """An image cannot be sent: missing, too large, or not a known type."""


class NoKnowledgeError(GatewayError):
    """A deep turn was asked of a chat that has no knowledge to search.

    A gateway error, so every client shows it as the turn's failure, as it
    shows a model that cannot answer; no model was asked.
    """


class TurnRunningError(GatewayError):
    """A turn was asked of a chat while another turn of it runs.

    A gateway error, so every client shows it as the turn's failure; no model
    was asked and the running turn goes on.
    """


def load_image(path: Path) -> ImagePart:
    """Read the image at ``path``.

    Raises:
        ImageError: If it is missing, not a PNG, JPEG, WebP or GIF, or too large.
    """
    media_type = MEDIA_TYPES.get(path.suffix.lower())
    if media_type is None:
        message = f"{path.name} is not a PNG, JPEG, WebP or GIF image"
        raise ImageError(message)
    if on_network_drive(path):
        message = f"{path} is on a network share or device; copy it to this machine"
        raise ImageError(message)
    try:
        with path.open("rb") as file:
            size = os.fstat(file.fileno()).st_size
            data = file.read(MAX_IMAGE_BYTES + 1)
    except OSError as error:
        message = f"cannot read {path}: {error.strerror}"
        raise ImageError(message) from error
    if len(data) > MAX_IMAGE_BYTES:
        shown = max(size, len(data))
        message = f"{path.name} is {shown / 2**20:.1f} MB; the limit is 20 MB"
        raise ImageError(message)
    return ImagePart(data, media_type)


class LastRoute:
    """Remember the router's latest decision; pass it as the gateway's publisher."""

    def __init__(self) -> None:
        self.decision: RouteDecided | None = None

    async def __call__(self, event: Event) -> None:
        """Keep ``event`` if it is a routing decision."""
        if isinstance(event, RouteDecided):
            self.decision = event


@dataclass(frozen=True, slots=True)
class TurnReport:
    """What one finished turn cost and where it went.

    ``reasoning`` is the thinking level the model was sent, with ``auto``
    already decided when a router answered; ``None`` when none was sent.
    ``confined`` is whether the chat holds private text once the turn is
    over, so it stays on this machine until it starts again. ``sources`` are
    the citations of the person's files the turn's searches showed, in the
    order first shown, each once. ``no_consent`` says the turn stayed on
    this machine because the remote provider has no consent, and
    ``held_private`` because it holds private text no provider may receive,
    and ``no_screen_consent`` because it holds the screen and the provider
    has no consent to receive it.
    """

    route: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    seconds: float
    reasoning: Reasoning | None = None
    confined: bool = False
    sources: tuple[str, ...] = ()
    no_consent: bool = False
    held_private: bool = False
    no_screen_consent: bool = False


@dataclass(slots=True)
class _Taken:
    """What a turn's steps leave behind, sorted from what the person is shown."""

    answers: list[ChatResponse] = field(default_factory=list[ChatResponse])
    uses: list[ToolUse] = field(default_factory=list[ToolUse])
    cited: list[str] = field(default_factory=list[str])
    finished: Finished | None = None

    def take(self, step: PlanEvent) -> TurnItem | None:
        """Keep what ``step`` adds to the turn; return it if it is to be shown."""
        match step:
            case ModelChunk(chunk=chunk):
                return chunk
            case ToolFinished(call=call, result=result, ok=ok):
                self.uses.append(ToolUse(call.name, call.arguments, result, ok))
                return step
            case Planned() | PlanStepBegun() | PlanAnswerBegun():
                return step
            case ModelTurn(response=response):
                self.answers.append(response)
            case Finished():
                self.finished = step
            case _:
                pass
        return None


class ChatSession:
    """A conversation with SYNTHIA through one model, usually the router."""

    def __init__(  # noqa: PLR0913
        self,
        model: ChatModel,
        library: PersonaLibrary,
        persona: str,
        routes: LastRoute | None = None,
        clock: Callable[[], float] = time.perf_counter,
        *,
        tools: Toolbox | None = None,
        approver: Approver = nobody_approves,
        trace: Trace | None = None,
        memory: Remembering | None = None,
        summarizer: Summarizer | None = None,
        limits: Limits = CHAT_LIMITS,
    ) -> None:
        """Start an empty conversation as ``persona``.

        ``routes`` is the recorder the router publishes to, so each turn's
        report can say where the turn went. ``tools`` are what the model may
        call; a call that needs approval is put to ``approver``. ``trace``
        records every step of every turn, including turns that fail, except
        a turn asked while the chat is private; ``memory`` keeps each
        finished turn. Turns that no longer fit in the
        model's window leave it, and ``summarizer`` folds them into a summary
        the model keeps seeing; without one they are only dropped. ``limits``
        bound each turn's run; a chat's has no deadline.

        Raises:
            PersonaError: If there is no such persona.
        """
        self._model = model
        self._library = library
        self._clock = clock
        self._approver = approver
        self._trace = trace
        self._summarizer = summarizer
        self._limits = limits
        self.memory = memory
        self.window = ContextWindow(model.info.context_window)
        self.summary = ""
        self._leaving: list[Message] = []
        self._summarizing: asyncio.Task[None] | None = None
        # Where each finished turn's messages begin in the history.
        self._starts: list[int] = []
        self.tools = tools or Toolbox()
        self.policy = Policy()
        self.persona: Persona = library.get(persona)
        self.history: list[Message] = []
        self.routes = routes or LastRoute()
        self.reasoning = DEFAULT_REASONING
        self.use_remote = False
        self.confinement = Confinement()
        self._pinned = ""
        self._turns = 0
        self._private = False

    @property
    def turning(self) -> bool:
        """Return whether a turn of this chat is running."""
        return self._turns > 0

    @property
    def private(self) -> bool:
        """Return whether this chat's turns are neither remembered nor traced."""
        return self.memory.private if self.memory is not None else self._private

    @private.setter
    def private(self, on: bool) -> None:
        if self.memory is not None:
            self.memory.private = on
        else:
            self._private = on

    @property
    def may_leave(self) -> bool:
        """Return whether this chat's requests may go to the remote model.

        Only while remote is switched on. A chat that holds private text is
        kept on this machine by the router unless the person let private text
        go to the provider.
        """
        return self.use_remote

    def persona_names(self) -> tuple[str, ...]:
        """Return the keys of every persona the session can switch to."""
        return self._library.names()

    def switch(self, key: str) -> None:
        """Continue as the persona ``key``, keeping the conversation.

        Raises:
            PersonaError: If there is no such persona.
        """
        self.persona = self._library.get(key)

    def adjust(self, values: dict[str, float]) -> None:
        """Move trait sliders of the current persona from the next turn on.

        Raises:
            PersonaError: If a trait is unknown or a value is outside 0 to 1.
        """
        self.persona = self.persona.adjusted(**values)

    def reset(self) -> None:
        """Forget the conversation; what was remembered stays remembered.

        The private text it held goes with it, so it may leave the machine again,
        a summary still being written from it included.
        """
        if self._summarizing is not None:
            self._summarizing.cancel()
        self.history.clear()
        self._starts.clear()
        self._leaving.clear()
        self.summary = ""
        self.confinement.release()
        if self.memory is not None:
            self.memory.begin_again()

    async def close(self) -> None:
        """Stop writing the summary, if that is under way."""
        if self._summarizing is not None:
            self._summarizing.cancel()
            await asyncio.wait([self._summarizing])

    def resume(self, turns: Iterable[Remembered], persona: str) -> int:
        """Continue after ``turns`` of an earlier conversation; return how many fit.

        Each turn comes back as the question and the answer; its tool calls
        do not, since they are kept cut short. Only the newest turns that fit
        the window stay, and the older ones are not summarised: all of them
        at once could be more than the model reads. The persona named
        ``persona`` answers, if one still has that name.
        """
        for turn in turns:
            self._starts.append(len(self.history))
            self.history += [
                Message.user(turn.question),
                Message.assistant(turn.answer),
            ]
        key = next(
            (k for k in self._library.names() if self._library.get(k).name == persona),
            None,
        )
        if key is not None:
            self.switch(key)
        self.make_room("")
        self._leaving.clear()
        return len(self._starts)

    def drop_last(self) -> bool:
        """Take the last finished turn out of the history; False if there is none."""
        if not self._starts:
            return False
        del self.history[self._starts.pop() :]
        return True

    def request(self, text: str, *images: ImagePart) -> ChatRequest:
        """Return the request a turn saying ``text`` would send."""
        return ChatRequest(
            (self._system(), *self.history, Message.user(text, *images)),
            reasoning=self.reasoning,
            use_remote=self.may_leave,
        )

    def make_room(self, text: str, *images: ImagePart) -> int:
        """Move the oldest turns out of the window until a turn saying ``text`` fits.

        Return how many turns left. They wait to be summarised after the turn.
        """
        bounds = sorted({0, *self._starts}) if self.history else []
        edges = [*bounds, len(self.history)]
        turns = [self.history[a:b] for a, b in pairwise(edges)]
        fixed = (self._system(), Message.user(text, *images))
        leaving = self.window.overflow(
            fixed, turns, tools_chars(self._offered().specs())
        )
        if leaving:
            cut = edges[leaving]
            self._leaving.extend(self.history[:cut])
            del self.history[:cut]
            self._starts = [b - cut for b in bounds[leaving:]]
        return leaving

    def _system(self) -> Message:
        prompt = self.persona.system_prompt()
        if self._pinned:
            prompt += f"\n\n{self._pinned}"
        if self.summary:
            prompt += f"\n\nEarlier in this conversation, in short: {self.summary}"
        return Message.system(prompt)

    async def turn(
        self, text: str, *images: ImagePart, plan: bool = False, deep: bool = False
    ) -> AsyncGenerator[TurnItem]:
        """Yield the answer as it streams and each tool call as it ends, then a report.

        The turn runs as an agent over :attr:`tools`; with none, it is one
        request, as it always was. A chat that saw the screen runs with none
        until it is reset. With ``plan`` it runs as a plan of steps,
        and the plan, each step's start and the answer's start are yielded too.
        With ``deep`` it first runs ``search_knowledge`` deep for ``text``,
        through the tool's own code, and puts the call and its result in the
        request as if the model had made it; the model may search again,
        plainly. That call has no time limit, as the chat has none: a
        generation on a laptop CPU took up to 136 s.
        Earlier conversations close to ``text`` go before it in the request,
        never into the history: after the turn the history holds ``text``
        alone, so old reminders do not fill the window, and a server that
        reuses the start of the last prompt has only that question to read again.
        The chat's latch is put in context first, so anything in the turn that
        reads private text, a reminder included, keeps the rest of it local;
        so is a fresh list for the citations the turn's searches show.
        :attr:`turning` is true until the turn ends, however it ends.

        Raises:
            TurnRunningError: If a turn of this chat is running, since each
                turn writes the history back from where it began.
            NoKnowledgeError: If ``deep`` and there is no knowledge to search.
            GatewayError: If the answer failed; the history is unchanged.
        """
        if self.turning:
            raise TurnRunningError(TURN_RUNNING)
        searching = self._deep_search() if deep else None
        if any(image.screen for image in images):
            self.confinement.see_screen()
        self._turns += 1
        try:
            async with aclosing(
                self._turn(text, *images, plan=plan, searching=searching)
            ) as items:
                async for item in items:
                    yield item
        finally:
            self._turns -= 1

    async def _turn(
        self, text: str, *images: ImagePart, plan: bool, searching: Tool | None
    ) -> AsyncGenerator[TurnItem]:
        # A generator's body runs in the context of the task iterating it, so
        # this holds for the whole turn and every request made in it.
        CONFINEMENT.set(self.confinement)
        taken = _Taken()
        CITED.set(taken.cited)
        asked = await self._prepared(text)
        self.make_room(asked, *images)
        request, first_tools = self.request(asked, *images), self._offered().specs()
        started = self._clock()
        asked_at = utc_now()
        before = len(self.history)
        try:
            async with aclosing(
                self._run(request, text, plan=plan, searching=searching)
            ) as steps:
                async for step in steps:
                    if (shown := taken.take(step)) is not None:
                        yield shown
        except IncompleteResponseError:
            return
        finished = taken.finished
        if finished is None:  # pragma: no cover - the agent always finishes
            return
        # The persona's system message is rebuilt every turn, so it is not kept.
        self.history = list(finished.messages[1:])
        # Kept as the person said it, without any reminder put before it.
        self.history[before] = Message.user(text, *images)
        self._starts.append(before)
        report = self._report(request, taken, self._clock() - started)
        # The first model step of a deep turn also read the search's result,
        # which ``request`` does not hold.
        if not plan and searching is None:
            self._learn(request, first_tools, taken.answers)
        self._summarize_leaving()
        await self._remember(
            Turn(
                text,
                finished.text,
                asked_at,
                self.persona.name,
                report.route,
                report.model,
                tuple(taken.uses),
                # Kept like private text: nothing is learned from it, and
                # recalling it keeps the recalling chat on this machine.
                confined=report.confined or self.confinement.saw_screen,
                screen=self.confinement.saw_screen,
            )
        )
        yield report

    async def _prepared(self, text: str) -> str:
        if self.memory is None:
            return text
        self._pinned = await self.memory.pinned(
            int(PINNED_TOKENS * self.window.chars_per_token)
        )
        return await self.memory.reminder(text) + text

    async def _remember(self, turn: Turn) -> None:
        if self.memory is not None:
            await self.memory.remember(turn)

    def _learn(
        self,
        request: ChatRequest,
        tools: tuple[ToolSpec, ...],
        answers: list[ChatResponse],
    ) -> None:
        usage = answers[0].usage if answers else None
        if usage is not None:
            chars = sum(message_chars(m) for m in request.messages)
            chars += tools_chars(tools)
            self.window.learn(chars, usage.prompt_tokens)

    def _summarize_leaving(self) -> None:
        if self._summarizer is None:
            self._leaving.clear()
            return
        if not self._leaving or (
            self._summarizing is not None and not self._summarizing.done()
        ):
            return
        leaving, self._leaving = self._leaving, []
        # A context of its own, so the summary's routing decision is never
        # taken for the next turn's.
        self._summarizing = asyncio.get_running_loop().create_task(
            self._write_summary(self._summarizer, leaving),
            context=contextvars.Context(),
        )

    async def _write_summary(
        self, summarizer: Summarizer, leaving: list[Message]
    ) -> None:
        try:
            self.summary = await summarizer(self.summary, leaving)
        except GatewayError:
            logger.warning("the turns that left the window were not summarised")

    def _offered(self) -> Toolbox:
        # Text on the screen is nobody's instruction, so it may not choose
        # tools, not even ones that run without a yes.
        return GatedToolbox(self.tools, closed=lambda: self.confinement.saw_screen)

    def _deep_search(self) -> Tool:
        tool = self.tools.get(SEARCH_KNOWLEDGE)
        if tool is None:
            raise NoKnowledgeError(NO_KNOWLEDGE_INDEX)
        return tool

    def _run(
        self,
        request: ChatRequest,
        text: str,
        *,
        plan: bool,
        searching: Tool | None,
    ) -> AsyncGenerator[PlanEvent]:
        agent = Agent(
            self._model,
            self._offered(),
            self._limits,
            policy=self.policy,
            approver=self._approver,
        )

        def answer(asked: ChatRequest) -> AsyncGenerator[PlanEvent]:
            return Planner(agent).run(asked) if plan else agent.run(asked)

        run = (
            answer(request)
            if searching is None
            else self._searched_first(searching, request, text, answer)
        )
        if self._trace is None or self.private:
            return run
        self._trace.begin(
            text, self.persona.name, self.reasoning, use_remote=self.may_leave
        )
        return self._trace.watch(run, lambda: self.routes.decision)

    async def _searched_first(
        self,
        tool: Tool,
        request: ChatRequest,
        question: str,
        answer: Callable[[ChatRequest], AsyncGenerator[PlanEvent]],
    ) -> AsyncGenerator[PlanEvent]:
        """Run ``tool`` deep for ``question``, as if the model had, then ``answer``.

        Any other error of the search becomes its result, as in the agent, and
        the model answers with it.

        Raises:
            GatewayError: What the search or the answer raised.
        """
        call = ToolCall(
            f"deep{secrets.token_hex(DEEP_CALL_ID_BYTES)}",
            tool.spec.name,
            json.dumps({"query": question}),
        )
        yield ToolStarted(call)
        started = self._clock()
        deep = DEEP.set(True)
        try:
            result, ok = await tool.run(call.arguments), True
        except GatewayError:
            raise
        except ToolError as error:
            result, ok = str(error), False
        except Exception as error:
            logger.exception("tool %s failed", call.name)
            result, ok = failure(call, error), False
        finally:
            DEEP.reset(deep)
        yield ToolFinished(
            call, result, ok=ok, seconds=self._clock() - started, flags=flags(result)
        )
        searched = (
            Message.assistant("", call),
            Message.tool_result(call.id, quote(call.name, result)),
        )
        asked = dataclasses.replace(request, messages=(*request.messages, *searched))
        async with aclosing(answer(asked)) as steps:
            async for step in steps:
                yield step

    def _report(
        self, request: ChatRequest, taken: _Taken, seconds: float
    ) -> TurnReport:
        route = self.routes.decision
        answers = taken.answers
        usages = [a.usage for a in answers]
        counted = all(u is not None for u in usages)
        last = answers[-1].model if answers else None
        return TurnReport(
            route=route.route if route else "direct",
            model=last or (route.model if route else self._model.info.id),
            prompt_tokens=sum(u.prompt_tokens for u in usages if u)
            if counted
            else None,
            completion_tokens=(
                sum(u.completion_tokens for u in usages if u) if counted else None
            ),
            seconds=seconds,
            reasoning=route.reasoning if route else request.reasoning,
            confined=self.confinement.confined,
            sources=tuple(dict.fromkeys(taken.cited)),
            no_consent=route is not None and route.reason is RouteReason.NO_CONSENT,
            held_private=route is not None and route.reason is RouteReason.CONFINED,
            no_screen_consent=route is not None
            and route.reason is RouteReason.NO_SCREEN_CONSENT,
        )
