"""The chat's side of the daemon: find it or start it, then hold a conversation there.

A conversation in the daemon answers like one in this process (a ``Talk``),
so the terminal shows it the same way: its streamed answer, tool calls and
plan marks are rebuilt from the daemon's notifications. A tool call that
needs a yes is asked here, in the terminal; Ctrl+C cancels the request,
which tells the daemon to cancel the turn. ``synthia stop``, ``synthia
status`` and ``synthia memory consolidate`` open a conversation only to ask
the daemon to stop, how it is, or to consolidate the facts it holds; each
``synthia knowledge`` command opens one to make its one request, starting
the daemon if it is not running, so the daemon stays the index's one writer.
"""

from __future__ import annotations

import asyncio
import contextlib
import subprocess
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast

import httpx
from websockets.asyncio.client import connect

from synthia import __version__
from synthia.agent.loop import ToolFinished
from synthia.agent.plan import PlanAnswerBegun, Planned, PlanStepBegun
from synthia.gateway.clients import http_client
from synthia.gateway.errors import GatewayError
from synthia.gateway.types import (
    ChatChunk,
    PromptProgress,
    Reasoning,
    ToolCall,
    ToolCallDelta,
)
from synthia.kernel.errors import SynthiaError
from synthia.kernel.jsonrpc import ConnectionClosedError, Peer, RpcError
from synthia.knowledge.index import IndexReport
from synthia.knowledge.model import SourceKind
from synthia.memory.facts import Consolidated
from synthia.server.api import IMAGE_REFUSED
from synthia.server.conversation import Reply
from synthia.server.discovery import DAEMON_FILE, DaemonInfo, is_running, read_info
from synthia.server.session import ImageError, TurnReport
from synthia.server.upkeep import Indexed

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from websockets.asyncio.client import ClientConnection

    from synthia.kernel.jsonrpc import Method, Params
    from synthia.server.session import TurnItem

# Building the gateway and starting MCP servers (30 s each, at once) comes
# before the daemon writes its file.
START_TIMEOUT_S: Final = 90.0
# Stopping waits for the local model (10 s at most) and the MCP servers.
STOP_TIMEOUT_S: Final = 30.0
POLL_S: Final = 0.2
HEALTH_TIMEOUT: Final = httpx.Timeout(2.0)
ANSWER_PREFIX: Final = "no answer: "
SEE_LOG: Final = "see SYNTHIA_HOME/logs/synthia.log"
DAEMON_STDERR: Final = Path("logs") / "daemon-stderr.log"
PREVIOUS_STDERR: Final = Path("logs") / "daemon-stderr.1.log"
STOPPED_AT_START: Final = (
    "the daemon stopped while starting; see SYNTHIA_HOME/logs/daemon-stderr.log "
    "and SYNTHIA_HOME/logs/synthia.log"
)
_DONE: Final = object()


class Answer(Protocol):
    """Asked whether to run a tool call; True runs it."""

    def __call__(
        self, tool: str, arguments: str, /, *, confined: bool
    ) -> Awaitable[bool]:
        """Answer for the call of ``tool`` with ``arguments``.

        ``confined`` says the conversation holds private text.
        """
        ...


class DaemonError(SynthiaError):
    """The daemon could not be reached or started."""


def start_daemon(home: Path) -> subprocess.Popen[bytes]:
    """Start ``synthia serve`` for ``home`` in the background, apart from this terminal.

    Its stderr goes to ``home/logs/daemon-stderr.log``, the previous start's
    kept as ``daemon-stderr.1.log`` unless a daemon still writes it, and
    faulthandler is on, so a crash before logging starts, or one in native
    code, still leaves its reason.
    On Windows with no console window: the venv's python.exe is a launcher, and
    started without a console its interpreter would open a visible one.
    """
    stderr_path = home / DAEMON_STDERR
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    # On Windows a daemon still shutting down holds the file and the rename
    # fails; both then append to it rather than the start failing.
    with contextlib.suppress(FileNotFoundError, PermissionError):
        stderr_path.replace(home / PREVIOUS_STDERR)
    command = [sys.executable, "-X", "faulthandler", "-m", "synthia", "serve"]
    with stderr_path.open("ab") as stderr:
        if sys.platform == "win32":
            return subprocess.Popen(  # noqa: S603 - our own interpreter and module
                command,
                creationflags=subprocess.CREATE_NO_WINDOW
                | subprocess.CREATE_NEW_PROCESS_GROUP,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                close_fds=True,
            )
        return subprocess.Popen(  # noqa: S603 - our own interpreter and module
            command,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            close_fds=True,
        )


async def healthy(info: DaemonInfo) -> bool:
    """Return whether the daemon in ``info`` answers ``/health``."""
    try:
        async with http_client(timeout=HEALTH_TIMEOUT) as web:
            answer = await web.get(f"{info.base_url}/health")
    except httpx.HTTPError:
        return False
    return answer.is_success


async def running_daemon(home: Path) -> DaemonInfo | None:
    """Return the daemon described in ``home``, if it is running and answers."""
    info = read_info(home / DAEMON_FILE)
    if info is None or not is_running(info) or not await healthy(info):
        return None
    return info


async def find_or_start(
    home: Path,
    *,
    start: Callable[[Path], subprocess.Popen[bytes]] = start_daemon,
    timeout_s: float = START_TIMEOUT_S,
) -> DaemonInfo:
    """Return the running daemon, starting one if there is none.

    Raises:
        DaemonError: If it stops while starting, or does not answer within
            ``timeout_s`` (it is then stopped).
    """
    info = await running_daemon(home)
    if info is not None:
        return info
    process = start(home)
    try:
        async with asyncio.timeout(timeout_s):
            while (info := await running_daemon(home)) is None:
                if process.poll() is not None:
                    raise DaemonError(STOPPED_AT_START)
                await asyncio.sleep(POLL_S)
    except TimeoutError:
        # Left running, it could come up later unknown to anyone, or hang; and a
        # dropped live Popen is a ResourceWarning. Each start then adds another.
        process.kill()
        await asyncio.to_thread(process.wait)
        message = (
            f"the daemon did not start within {timeout_s:g} s and was stopped; "
            f"{SEE_LOG}"
        )
        raise DaemonError(message) from None
    return info


async def stopped(home: Path, info: DaemonInfo, timeout_s: float) -> None:
    """Wait until the daemon in ``info`` has gone.

    Raises:
        DaemonError: If it is still running after ``timeout_s``.
    """
    try:
        async with asyncio.timeout(timeout_s):
            # Another process is going away: there is no event to wait on.
            while read_info(home / DAEMON_FILE) == info and is_running(info):  # noqa: ASYNC110
                await asyncio.sleep(POLL_S)
    except TimeoutError:
        message = f"the daemon did not stop within {timeout_s:g} s"
        raise DaemonError(message) from None


async def _refuse(_tool: str, _arguments: str, *, confined: bool) -> bool:
    del confined
    return False


async def current_daemon(
    home: Path,
    *,
    start: Callable[[Path], subprocess.Popen[bytes]] = start_daemon,
    timeout_s: float = START_TIMEOUT_S,
) -> DaemonInfo:
    """Return a running daemon of this version, starting or restarting one.

    A daemon of another version (left from before an upgrade) is restarted if
    no other conversation is open in it; otherwise the person is told how.

    Raises:
        DaemonError: If it cannot be started, or another version is busy.
    """
    info = await find_or_start(home, start=start, timeout_s=timeout_s)
    if info.version == __version__:
        return info
    async with conversation(info, _refuse) as talk:
        busy = talk.sessions > 1
        if not busy:
            await talk.stop_daemon()
    if busy:
        message = (
            f"the daemon runs version {info.version} and this is {__version__}, "
            "and other conversations are open in it: run `synthia stop`, "
            "then chat again"
        )
        raise DaemonError(message)
    await stopped(home, info, timeout_s)
    return await find_or_start(home, start=start, timeout_s=timeout_s)


async def stop_running(home: Path) -> bool:
    """Stop the running daemon and wait until it has gone; False if none ran.

    Raises:
        DaemonError: If it is still running after ``STOP_TIMEOUT_S``.
    """
    info = await running_daemon(home)
    if info is None:
        return False
    async with conversation(info, _refuse) as talk:
        await talk.stop_daemon()
    await stopped(home, info, STOP_TIMEOUT_S)
    return True


@dataclass(frozen=True, slots=True)
class DaemonStatus:
    """The running daemon, the conversations open in it, and its local model."""

    info: DaemonInfo
    others: int
    local: str


async def daemon_status(home: Path) -> DaemonStatus | None:
    """Return the running daemon's status, or None if none runs."""
    info = await running_daemon(home)
    if info is None:
        return None
    async with conversation(info, _refuse) as talk:
        sessions, local = await talk.status()
    return DaemonStatus(info, sessions - 1, local)


async def consolidate_memory(home: Path) -> Consolidated | None:
    """Have the running daemon consolidate the facts held; None if none runs.

    Raises:
        RpcError: If the daemon learns no facts.
    """
    info = await running_daemon(home)
    if info is None:
        return None
    async with conversation(info, _refuse) as talk:
        return await talk.consolidate()


async def ask_daemon(home: Path, method: str, params: Params) -> object:
    """Make one request of the daemon, starting it if it is not running.

    Raises:
        DaemonError: If the daemon cannot be started.
        RpcError: If the daemon refuses the request.
    """
    info = await current_daemon(home)
    async with conversation(info, _refuse) as talk:
        return await talk.peer.request(method, params)


@dataclass(frozen=True, slots=True)
class KnownSource:
    """A folder knowledge reads: its name, where it is, and what it leaves out."""

    name: str
    root: Path
    kind: SourceKind
    private: bool
    excludes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FoundPassage:
    """A passage found in knowledge, with where it is and how well it matched."""

    citation: str
    title: str
    header: str
    body: str
    score: float
    private: bool


@dataclass(frozen=True, slots=True)
class Expanded:
    """What the local model added to a deep search, and where its time went.

    ``written`` is False when its reply never parsed and the search was the
    plain one, which ``note`` then says.
    """

    written: bool
    queries: tuple[str, ...]
    passage: str | None
    expand_s: float
    search_s: float
    note: str | None


@dataclass(frozen=True, slots=True)
class Searched:
    """The passages found for a question, best first, and the private ones left out.

    ``deep`` is what a deep search added; None for a plain one.
    """

    passages: tuple[FoundPassage, ...]
    withheld: int
    deep: Expanded | None = None


def source_from(result: object) -> KnownSource:
    """Rebuild a knowledge source from the daemon's answer."""
    fields = cast("dict[str, object]", result)
    return KnownSource(
        name=str(fields["name"]),
        root=Path(str(fields["root"])),
        kind=SourceKind(str(fields["kind"])),
        private=bool(fields["private"]),
        excludes=tuple(cast("list[str]", fields["excludes"])),
    )


def sources_from(result: object) -> list[KnownSource]:
    """Rebuild every source from the ``knowledge_sources`` result."""
    fields = cast("dict[str, list[object]]", result)
    return [source_from(source) for source in fields["sources"]]


def removed_from(result: object) -> bool:
    """Return whether ``knowledge_remove`` found the source it was asked to remove."""
    return bool(cast("dict[str, object]", result)["removed"])


def indexed_from(result: object) -> Indexed:
    """Rebuild an asked pass of the knowledge index from its result."""
    fields = cast("dict[str, object]", result)
    error = fields.get("error")
    if error is not None:
        return Indexed(None, scheduled=False, error=str(error))

    def count(name: str) -> int:
        return int(cast("int", fields[name]))

    report = IndexReport(
        added=count("added"),
        changed=count("changed"),
        unchanged=count("unchanged"),
        removed=count("removed"),
        unreadable=count("unreadable"),
        held_back=count("held_back"),
        passed_over=count("passed_over"),
        chunks=count("chunks"),
        cut=count("cut"),
        embedded=count("embedded"),
        unavailable=tuple(cast("list[str]", fields["unavailable"])),
        seconds=float(cast("float", fields["seconds"])),
    )
    return Indexed(report, scheduled=False, error=None)


def searched_from(result: object) -> Searched:
    """Rebuild the passages found from the ``knowledge_search`` result."""
    fields = cast("dict[str, object]", result)
    passages = cast("list[dict[str, object]]", fields["passages"])
    return Searched(
        tuple(
            FoundPassage(
                citation=str(passage["citation"]),
                title=str(passage["title"]),
                header=str(passage["header"]),
                body=str(passage["body"]),
                score=float(cast("float", passage["score"])),
                private=bool(passage["private"]),
            )
            for passage in passages
        ),
        int(cast("int", fields["withheld"])),
        _expanded_from(fields),
    )


def _expanded_from(fields: dict[str, object]) -> Expanded | None:
    if "seconds" not in fields:
        return None
    seconds = cast("dict[str, float]", fields["seconds"])
    expansion = cast("dict[str, object] | None", fields["expansion"])
    note = fields["note"]
    passage = None if expansion is None else expansion["passage"]
    return Expanded(
        written=expansion is not None,
        queries=()
        if expansion is None
        else tuple(cast("list[str]", expansion["queries"])),
        passage=None if passage is None else str(passage),
        expand_s=float(seconds["expand"]),
        search_s=float(seconds["search"]),
        note=None if note is None else str(note),
    )


def chunk_from(params: Params) -> ChatChunk:
    """Rebuild a streamed chunk from the daemon's ``chunk`` notification."""
    progress = params.get("progress")
    read = cast("list[int] | None", progress)
    return ChatChunk(
        text=str(params.get("text") or ""),
        reasoning=str(params.get("reasoning") or ""),
        tool_calls=(ToolCallDelta(0),) if params.get("tool_calls") else (),
        progress=None if read is None else PromptProgress(read[0], read[1]),
    )


def tool_from(params: Params) -> ToolFinished:
    """Rebuild a finished tool call from the daemon's ``tool`` notification."""
    call = ToolCall("", str(params["name"]), str(params["arguments"]))
    flags = cast("list[str]", params.get("flags") or [])
    return ToolFinished(
        call,
        str(params["result"]),
        bool(params["ok"]),
        float(cast("float", params["seconds"])),
        tuple(flags),
    )


def mark_from(params: Params) -> Planned | PlanStepBegun | PlanAnswerBegun:
    """Rebuild a plan mark from the daemon's ``plan`` notification."""
    match params.get("kind"):
        case "planned":
            steps = cast("list[str]", params["steps"])
            return Planned(tuple(steps), revised=bool(params["revised"]))
        case "step":
            return PlanStepBegun(
                int(cast("int", params["number"])), str(params["text"])
            )
        case _:
            return PlanAnswerBegun()


def report_from(result: object) -> TurnReport:
    """Rebuild a turn's report from the ``turn`` result."""
    fields = cast("dict[str, object]", result)
    level = fields.get("reasoning")
    return TurnReport(
        route=str(fields["route"]),
        model=str(fields["model"]),
        prompt_tokens=cast("int | None", fields.get("prompt_tokens")),
        completion_tokens=cast("int | None", fields.get("completion_tokens")),
        seconds=float(cast("float", fields["seconds"])),
        reasoning=None if level is None else Reasoning(str(level)),
        confined=fields.get("confined") is True,
        sources=tuple(map(str, cast("list[object]", fields.get("sources", [])))),
        no_consent=fields.get("no_consent") is True,
        held_private=fields.get("held_private") is True,
        no_screen_consent=fields.get("no_screen_consent") is True,
    )


def consolidated_from(result: object) -> Consolidated:
    """Rebuild a consolidation run from the ``consolidate`` result."""
    fields = cast("dict[str, object]", result)
    error = fields.get("error")
    return Consolidated(
        asked=int(cast("int", fields["asked"])),
        merged=int(cast("int", fields["merged"])),
        seconds=float(cast("float", fields["seconds"])),
        scheduled=bool(fields["scheduled"]),
        stopped=bool(fields["stopped"]),
        error=None if error is None else str(error),
    )


def reply_from(result: object) -> Reply:
    """Rebuild a command's reply."""
    fields = cast("dict[str, list[str]]", result)
    return Reply(tuple(fields["notes"]), tuple(fields["errors"]))


type Consenting = Callable[[str, str], Awaitable[bool]]


def _asking(consent: Consenting) -> Method:
    async def ask(params: Params) -> object:
        return await consent(str(params["provider"]), str(params["url"]))

    return ask


class RemoteConversation:
    """A conversation the daemon holds, reached over its WebSocket."""

    def __init__(
        self,
        socket: ClientConnection,
        answer: Answer,
        consent: Consenting | None = None,
    ) -> None:
        self._socket = socket
        self._answer = answer
        self._outgoing: asyncio.Queue[bytes] = asyncio.Queue()
        self._items: asyncio.Queue[TurnItem | object] | None = None
        self.peer = Peer(
            self._outgoing.put_nowait,
            # Without ``consent`` the method is unknown, so the daemon hears
            # that this client cannot ask rather than a no.
            methods={"approve": self._approve}
            | ({} if consent is None else {"consent": _asking(consent)}),
            notices={
                "chunk": lambda p: self._put(chunk_from(p)),
                "tool": lambda p: self._put(tool_from(p)),
                "plan": lambda p: self._put(mark_from(p)),
            },
        )
        self.version = ""
        self.sessions = 0
        self.warnings: tuple[str, ...] = ()
        self.closed = asyncio.Event()
        self._persona = ""

    @property
    def persona_name(self) -> str:
        """Return the name of the persona answering."""
        return self._persona

    async def hello(self) -> None:
        """Learn the daemon's version, the persona and its open conversations."""
        fields = cast("dict[str, object]", await self.peer.request("hello", {}))
        self.version = str(fields["version"])
        self._persona = str(fields["persona"])
        self.sessions = int(cast("int", fields["sessions"]))
        self.warnings = tuple(cast("list[str]", fields.get("warnings") or []))

    async def turn(
        self,
        text: str,
        *,
        images: tuple[Path, ...] = (),
        screen: bool = False,
        plan: bool = False,
        deep: bool = False,
    ) -> AsyncGenerator[TurnItem]:
        """Yield the turn as the daemon streams it, then its report.

        A turn cut off before its end has no report. With ``screen`` the
        images are of the person's screen.

        Raises:
            ImageError: If the daemon could not send an image.
            GatewayError: If the answer failed, or the daemon went away.
        """
        items: asyncio.Queue[TurnItem | object] = asyncio.Queue()
        self._items = items
        params: Params = {
            "text": text,
            "plan": plan,
            "deep": deep,
            "images": [str(p.absolute()) for p in images],
            "screen": screen,
        }
        request = asyncio.ensure_future(self.peer.request("turn", params))
        request.add_done_callback(lambda _: items.put_nowait(_DONE))
        try:
            while (item := await items.get()) is not _DONE:
                yield cast("TurnItem", item)
            if (result := await request) is not None:
                yield report_from(result)
        except RpcError as error:
            if error.code == IMAGE_REFUSED:
                raise ImageError(str(error)) from None
            raise GatewayError(str(error).removeprefix(ANSWER_PREFIX)) from None
        except ConnectionClosedError as error:
            message = f"the daemon went away: {error}"
            raise GatewayError(message) from None
        finally:
            request.cancel()
            self._items = None

    async def think(self, level: Reasoning | None) -> Reply:
        """Set or show the thinking level."""
        return await self._ask(
            "think", {"level": None if level is None else level.value}
        )

    async def remote(self, *, on: bool | None) -> Reply:
        """Allow, stop or show turns going to the remote model."""
        return await self._ask("remote", {"on": on})

    async def persona(self, key: str) -> Reply:
        """Switch persona, or list them."""
        reply = await self._ask("persona", {"key": key})
        await self.hello()
        return reply

    async def adjust(self, values: dict[str, float]) -> Reply:
        """Move trait sliders."""
        return await self._ask("adjust", {"values": values})

    async def budget(self) -> Reply:
        """Show today's remote budget."""
        return await self._ask("budget", {})

    async def model(self) -> Reply:
        """Show the model and the last route."""
        return await self._ask("model", {})

    async def tools(self) -> Reply:
        """List the tools."""
        return await self._ask("tools", {})

    async def reset(self) -> Reply:
        """Forget the conversation."""
        return await self._ask("reset", {})

    async def private(self, *, on: bool | None) -> Reply:
        """Stop or resume remembering turns, or show which."""
        return await self._ask("private", {"on": on})

    async def forget(self) -> Reply:
        """Forget the last turn."""
        return await self._ask("forget", {})

    async def facts(self) -> Reply:
        """List the facts learned about the person."""
        return await self._ask("facts", {})

    async def forget_fact(self, fact: int) -> Reply:
        """Forget one fact by its number."""
        return await self._ask("forget_fact", {"fact": fact})

    async def forget_about(self, words: str) -> Reply:
        """Forget every fact and turn holding all of ``words``."""
        return await self._ask("forget_about", {"words": words})

    async def resume(self) -> Reply:
        """Take up the newest remembered conversation, before any turn."""
        reply = await self._ask("resume", {})
        await self.hello()
        return reply

    async def status(self) -> tuple[int, str]:
        """Return the conversations open, this one included, and the local model."""
        fields = cast("dict[str, object]", await self.peer.request("status", {}))
        return int(cast("int", fields["sessions"])), str(fields["local"])

    async def consolidate(self) -> Consolidated:
        """Have the daemon consolidate the facts held, and say how it went.

        Raises:
            RpcError: If the daemon learns no facts.
        """
        return consolidated_from(await self.peer.request("consolidate", {}))

    async def stop_daemon(self) -> None:
        """Ask the daemon to stop."""
        await self.peer.request("stop", {})

    async def _ask(self, method: str, params: Params) -> Reply:
        return reply_from(await self.peer.request(method, params))

    def _put(self, item: TurnItem) -> None:
        if self._items is not None:
            self._items.put_nowait(item)

    async def _approve(self, params: Params) -> object:
        return await self._answer(
            str(params["tool"]),
            str(params["arguments"]),
            confined=params.get("confined") is True,
        )

    async def run(self) -> None:
        """Carry messages both ways until the connection closes."""

        async def write() -> None:
            while True:
                await self._socket.send((await self._outgoing.get()).decode())

        writer = asyncio.create_task(write())
        try:
            async for message in self._socket:
                self.peer.receive(message)
        finally:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)
            self.peer.close("the daemon closed the conversation")
            self.closed.set()


@asynccontextmanager
async def conversation(
    info: DaemonInfo,
    answer: Answer,
    consent: Consenting | None = None,
) -> AsyncGenerator[RemoteConversation]:
    """Open a conversation in the daemon described by ``info``.

    ``consent`` asks the person whether the chat may go to a remote provider.
    """
    headers = {"Authorization": f"Bearer {info.token}"}
    async with connect(info.socket_url, additional_headers=headers) as socket:
        talk = RemoteConversation(socket, answer, consent)
        carrying = asyncio.create_task(talk.run())
        try:
            await talk.hello()
            yield talk
        finally:
            await socket.close()
            await asyncio.gather(carrying, return_exceptions=True)
