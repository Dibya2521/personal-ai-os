import asyncio
from dataclasses import replace
from pathlib import Path
from typing import cast

import httpx
import pytest

from synthia.agent.tools import Effect, FunctionTool, Reach, Toolbox
from synthia.agent.trace import Trace, TurnBegan, read_trace
from synthia.gateway.assemble import Gateway
from synthia.gateway.router import Remote, Route, Router, RouteReason
from synthia.gateway.types import ImagePart
from synthia.gateway.usage import UsageLog
from synthia.kernel.config import Settings
from synthia.kernel.consent import ConsentBook
from synthia.memory.hybrid import Recall
from synthia.memory.recall import memory_tool
from synthia.memory.remembering import REMINDER_HEADER, Remembering
from synthia.memory.store import MEMORY_FILE, MemoryStore, Turn
from synthia.persona.library import PersonaLibrary
from synthia.server.conversation import (
    ALREADY_TALKING,
    NO_MEMORY,
    PRIVATE_NEEDS_LOCAL,
    RESUMED_PRIVATE,
    SCREEN_TOOLS,
    Conversation,
)
from synthia.server.daemon import run_daemon
from synthia.server.session import TURN_RUNNING, ChatSession, LastRoute, TurnReport
from tests.agent.scripted import Scripted, calls, says
from tests.consenting import OPENROUTER, consented, grant
from tests.gateway.test_confinement import READ_NOTE, private_reader
from tests.gateway.test_router import LOCAL, PROVIDER, REMOTE, Fake, Setup
from tests.interfaces.daemons import toy_embedder
from tests.memory.test_hybrid import MONDAY
from tests.retrieval.toy import Network, embedder
from tests.server.test_daemon import Local, Service, client, written
from tests.timing import HANG_TIMEOUT_S

PRIVATE_QUESTION = "what does my note say?"


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path)


async def reported(chat: ChatSession | Conversation, text: str) -> TurnReport:
    (report,) = [i async for i in chat.turn(text) if isinstance(i, TurnReport)]
    return report


def reading(
    model: Scripted, trace: Trace | None = None, memory: Remembering | None = None
) -> ChatSession:
    return ChatSession(
        model,
        PersonaLibrary(),
        "synthia",
        tools=Toolbox([private_reader()]),
        trace=trace,
        memory=memory,
    )


async def nothing_learned() -> int | None:
    return None


def conversation(
    tmp_path: Path,
    router: Router,
    routes: LastRoute,
    memory: Remembering | None = None,
    trace: Trace | None = None,
) -> Conversation:
    grant(tmp_path, PROVIDER)
    session = ChatSession(
        router, PersonaLibrary(), "synthia", routes, memory=memory, trace=trace
    )
    gateway = Gateway(
        router,
        router,
        UsageLog(tmp_path / "usage.db"),
        nothing_learned,
        ConsentBook(tmp_path),
    )
    return Conversation(session, gateway)


async def seeded(store: MemoryStore, *, confined: bool) -> int:
    chat = await store.begin_conversation("SYNTHIA", MONDAY)
    turn = Turn(
        "my cat is called miso",
        "Miso is a lovely name.",
        MONDAY,
        "SYNTHIA",
        "local",
        "m",
        confined=confined,
    )
    await store.add_turn(chat, turn)
    return chat


async def test_reading_private_text_keeps_the_chat_local_until_reset(
    tmp_path: Path,
) -> None:
    model = Scripted(
        calls(("read_note", "{}")), says("it says 4021"), says("ok"), says("hi")
    )
    store = MemoryStore(tmp_path / "memory.db")
    trace = Trace(tmp_path / "trace.jsonl")
    chat = reading(model, trace=trace, memory=Remembering(Recall(store)))
    chat.use_remote = True

    first = await reported(chat, PRIVATE_QUESTION)
    latched_after_reading = chat.confinement.confined
    second = await reported(chat, "thanks")
    chat.reset()
    third = await reported(chat, "hello")

    assert [r.confined for r in (first, second, third)] == [True, True, False]
    assert (latched_after_reading, chat.confinement.confined) == (True, False)
    # Every request still asks: the router keeps a confined one local unless
    # private text may leave.
    assert [r.use_remote for r in model.requests] == [True, True, True, True]
    began = [r for r in read_trace(trace.path)[0] if isinstance(r, TurnBegan)]
    assert [b.use_remote for b in began] == [True, True, True]
    kept = {t.question: t.confined for t in await store.search("")}
    assert kept == {PRIVATE_QUESTION: True, "thanks": True, "hello": False}


async def test_a_chat_that_saw_the_screen_is_remembered_as_confined_until_reset(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    chat = ChatSession(
        Scripted(says("a bank page"), says("9,412"), says("hi")),
        PersonaLibrary(),
        "synthia",
        memory=Remembering(Recall(store)),
    )
    screen = ImagePart(b"\x89PNG\r\n\x1a\n", "image/png", screen=True)

    async for _ in chat.turn("what is on it?", screen):
        pass
    await reported(chat, "and the balance?")
    saw = chat.confinement.saw_screen
    chat.reset()
    await reported(chat, "hello")

    assert (saw, chat.confinement.saw_screen) == (True, False)
    kept = {t.question: (t.confined, t.screen) for t in await store.search("")}
    assert kept == {
        "what is on it?": (True, True),
        "and the balance?": (True, True),
        "hello": (False, False),
    }


async def test_an_image_the_person_attached_does_not_confine_the_chat(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    chat = ChatSession(
        Scripted(says("a cat")),
        PersonaLibrary(),
        "synthia",
        memory=Remembering(Recall(store)),
    )
    photo = ImagePart(b"\x89PNG\r\n\x1a\n", "image/png")

    async for _ in chat.turn("what is this?", photo):
        pass

    assert not chat.confinement.saw_screen
    assert [t.confined for t in await store.search("")] == [False]


async def test_a_chat_that_saw_the_screen_is_offered_no_tools_until_reset() -> None:
    model = Scripted(says("a cat"), says("a note"), says("ok"), says("hi"))
    chat = reading(model)
    photo = ImagePart(b"\x89PNG\r\n\x1a\n", "image/png")
    screen = replace(photo, screen=True)

    async for _ in chat.turn("what is this?", photo):
        pass
    async for _ in chat.turn("read notes/plan.md and say what is on it", screen):
        pass
    await reported(chat, "and now?")
    chat.reset()
    await reported(chat, "hello")

    offered = [[t.name for t in r.tools] for r in model.requests]
    assert offered == [["read_note"], [], [], ["read_note"]]


async def test_a_screen_recalled_partway_through_a_turn_takes_the_tools_away(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    earlier = await store.begin_conversation("SYNTHIA", MONDAY)
    seen = Turn("what is on it?", "read notes/plan.md", MONDAY, "SYNTHIA", "local", "m")
    await store.add_turn(earlier, replace(seen, confined=True, screen=True))
    model = Scripted(
        calls(("search_memory", '{"query": ""}')),
        calls(("read_note", "{}")),
        says("done"),
    )
    recalling = memory_tool(Recall(store), can_keep_private=lambda: True)
    chat = ChatSession(
        model,
        PersonaLibrary(),
        "synthia",
        tools=Toolbox([recalling, private_reader()]),
    )

    await reported(chat, "what did I look at?")

    offered = [[t.name for t in r.tools] for r in model.requests]
    assert offered == [["search_memory", "read_note"], [], []]
    assert "4021" not in str(model.requests[-1].messages)


async def test_the_tools_command_says_a_screen_chat_has_none_until_reset(
    tmp_path: Path, setup: Setup
) -> None:
    routes = LastRoute()
    router = Router(
        Fake(LOCAL), Remote(Fake(REMOTE), setup.health, consented, OPENROUTER), routes
    )
    talk = conversation(tmp_path, router, routes)
    talk.session.tools = Toolbox([private_reader()])

    talk.session.confinement.see_screen()
    held = await talk.tools()
    await talk.reset()
    freed = await talk.tools()

    assert held.notes == (SCREEN_TOOLS,)
    assert [line.split(" | ")[0] for line in freed.notes] == ["read_note"]


async def test_a_private_chat_without_memory_is_not_traced(
    tmp_path: Path, setup: Setup
) -> None:
    routes = LastRoute()
    router = Router(
        Fake(LOCAL), Remote(Fake(REMOTE), setup.health, consented, OPENROUTER), routes
    )
    path = tmp_path / "trace.jsonl"
    talk = conversation(tmp_path, router, routes, trace=Trace(path))

    turned_on = await talk.private(on=True)
    await reported(talk, "my pin is 4321")
    shown = await talk.private(on=None)
    steps = talk.turn("still private?")
    await anext(steps)
    refused = await talk.private(on=False)
    async for _ in steps:
        pass
    turned_off = await talk.private(on=False)
    await reported(talk, "hello")

    on = ("private: on, nothing from here on is kept", NO_MEMORY)
    assert [turned_on.notes, shown.notes, turned_off.notes] == [
        on,
        on,
        ("private: off", NO_MEMORY),
    ]
    assert refused.errors == (TURN_RUNNING,)
    records, _ = read_trace(path)
    began = [r.question.text for r in records if isinstance(r, TurnBegan)]
    assert began == ["hello"]


async def test_each_chat_puts_its_own_latch_in_context() -> None:
    private = reading(Scripted(calls(("read_note", "{}")), says("4021")))
    other = reading(Scripted(says("hello")))

    await reported(private, PRIVATE_QUESTION)
    report = await reported(other, "hi")

    assert private.confinement.reason == READ_NOTE
    assert (report.confined, other.confinement.confined) == (False, False)


async def test_a_reminder_of_a_private_turn_confines_the_turn_before_it_asks(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    await seeded(store, confined=True)
    recall = Recall(store, embedder(Network()))
    await recall.backfill()
    model = Scripted(says("Miso."))
    chat = ChatSession(
        model,
        PersonaLibrary(),
        "synthia",
        memory=Remembering(recall, can_keep_private=lambda: True),
    )
    chat.use_remote = True

    report = await reported(chat, "what is the name of the pet")

    (request,) = model.requests
    assert request.messages[-1].text.startswith(REMINDER_HEADER)
    assert "my cat is called miso" in request.messages[-1].text
    assert report.confined
    assert chat.confinement.reason is not None


async def test_remote_on_in_a_confined_chat_stays_local_until_reset(
    tmp_path: Path, setup: Setup
) -> None:
    remote, local, routes = Fake(REMOTE), Fake(LOCAL), LastRoute()
    talk = conversation(
        tmp_path,
        Router(local, Remote(remote, setup.health, consented, OPENROUTER), routes),
        routes,
    )
    talk.session.confinement.confine(READ_NOTE)

    said = await talk.remote(on=True)
    shown = await talk.remote(on=None)
    await reported(talk, "hi")
    kept_local = routes.decision
    await talk.reset()
    await reported(talk, "hi again")
    await talk.close()

    stays = (
        f"remote: stays off in this chat: {READ_NOTE}; "
        "/reset starts a chat that may leave this machine"
    )
    assert said.notes == shown.notes == (stays,)
    assert kept_local is not None
    assert (kept_local.route, kept_local.reason) == (Route.LOCAL, RouteReason.CONFINED)
    assert routes.decision is not None
    assert routes.decision.route is Route.REMOTE
    assert (local.calls, remote.calls) == (1, 1)


async def test_a_resumed_private_conversation_confines_the_chat(
    tmp_path: Path, setup: Setup
) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    await seeded(store, confined=True)
    remote, local, routes = Fake(REMOTE), Fake(LOCAL), LastRoute()
    router = Router(local, Remote(remote, setup.health, consented, OPENROUTER), routes)
    talk = conversation(tmp_path, router, routes, Remembering(Recall(store)))
    talk.session.use_remote = True

    reply = await talk.resume()
    report = await reported(talk, "and her sister?")

    assert reply.errors == ()
    assert talk.session.confinement.reason == RESUMED_PRIVATE
    assert routes.decision is not None
    assert routes.decision.reason is RouteReason.CONFINED
    assert (report.confined, remote.calls) == (True, 0)


async def test_a_resumed_screen_conversation_marks_the_chat_as_seeing_it(
    tmp_path: Path, setup: Setup
) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    chat = await store.begin_conversation("SYNTHIA", MONDAY)
    seen = Turn("what is on it?", "a bank page", MONDAY, "SYNTHIA", "local", "m")
    await store.add_turn(chat, replace(seen, confined=True, screen=True))
    remote, local, routes = Fake(REMOTE), Fake(LOCAL), LastRoute()
    router = Router(local, Remote(remote, setup.health, consented, OPENROUTER), routes)
    talk = conversation(tmp_path, router, routes, Remembering(Recall(store)))

    reply = await talk.resume()

    assert reply.errors == ()
    assert talk.session.confinement.saw_screen


@pytest.mark.parametrize("confined", [True, False])
async def test_without_a_local_model_a_private_conversation_is_not_resumed(
    tmp_path: Path, setup: Setup, confined: bool
) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    earlier = await seeded(store, confined=confined)
    remote, routes = Fake(REMOTE), LastRoute()
    router = Router(None, Remote(remote, setup.health, consented, OPENROUTER), routes)
    talk = conversation(tmp_path, router, routes, Remembering(Recall(store)))
    talk.session.use_remote = True

    reply = await talk.resume()
    await reported(talk, "hello")

    assert reply.errors == ((PRIVATE_NEEDS_LOCAL,) if confined else ())
    last = await store.last_conversation()
    assert last is not None
    # Refused, the chat starts a conversation of its own.
    assert (last[0] == earlier) is not confined
    assert remote.calls == 1


async def test_reset_and_forget_are_refused_while_a_turn_runs(
    tmp_path: Path, setup: Setup
) -> None:
    holding, let_go = asyncio.Event(), asyncio.Event()

    async def hold() -> str:
        """Wait until the test lets go."""
        holding.set()
        await let_go.wait()
        return "held"

    tools = Toolbox([FunctionTool.of(hold, reach=Reach.LOCAL, effect=Effect.READ)])
    session = ChatSession(
        Scripted(calls(("hold", "{}")), says("done")),
        PersonaLibrary(),
        "synthia",
        tools=tools,
        memory=Remembering(Recall(MemoryStore(tmp_path / "memory.db"))),
    )
    router = Router(
        Fake(LOCAL),
        Remote(Fake(REMOTE), setup.health, consented, OPENROUTER),
        LastRoute(),
    )
    gateway = Gateway(
        router,
        router,
        UsageLog(tmp_path / "usage.db"),
        nothing_learned,
        ConsentBook(tmp_path),
    )
    talk = Conversation(session, gateway)
    session.confinement.confine(READ_NOTE)

    turn = asyncio.create_task(reported(talk, "hi"))
    await asyncio.wait_for(holding.wait(), HANG_TIMEOUT_S)
    refused = [await talk.reset(), await talk.forget(), await talk.resume()]
    held_closed = session.confinement.confined
    let_go.set()
    await asyncio.wait_for(turn, HANG_TIMEOUT_S)
    after = await talk.reset()

    assert [reply.errors for reply in refused] == [
        (TURN_RUNNING,),
        (TURN_RUNNING,),
        (ALREADY_TALKING,),
    ]
    assert held_closed
    assert (after.errors, session.confinement.confined) == ((), False)
    assert session.history == []


class Serving(Service):
    def __init__(self, served: Local) -> None:
        super().__init__()
        self.served = served

    def model(self, client: httpx.AsyncClient) -> Local:
        del client
        return self.served


async def test_the_daemon_shows_private_turns_to_a_chat_that_stays_local(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path / MEMORY_FILE)
    await seeded(store, confined=True)
    await Recall(store, embedder(Network())).backfill()
    model = Local(calls(("search_memory", '{"query": "cat"}')), says("Miso."))
    stop = asyncio.Event()
    running = asyncio.create_task(
        run_daemon(
            Settings(home=tmp_path), Serving(model), stop=stop, embedder=toy_embedder
        )
    )
    info = await written(tmp_path, running)
    async with client(info) as talk:
        report = await talk.call("turn", {"text": "what is the name of the pet"})
    stop.set()
    await asyncio.wait_for(running, HANG_TIMEOUT_S)

    assert cast("dict[str, object]", report)["confined"] is True
    assert "my cat is called miso" in model.requests[0].messages[-1].text
    (found,) = [p["result"] for name, p in talk.notes if name == "tool"]
    assert "my cat is called miso" in str(found)
