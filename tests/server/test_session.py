import asyncio
import os
import tracemalloc
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NoReturn

import pytest

from synthia.gateway.errors import GatewayError, ProviderError
from synthia.gateway.router import Route, RouteDecided, RouteReason
from synthia.gateway.types import (
    ChatChunk,
    ChatRequest,
    FinishReason,
    ImagePart,
    ModelInfo,
    Reasoning,
    Role,
    Usage,
)
from synthia.kernel.bus import Event
from synthia.memory.hybrid import Recall
from synthia.memory.remembering import PINNED_HEADER, REMINDER_HEADER, Remembering
from synthia.memory.store import FactKind, MemoryStore, Remembered
from synthia.persona.library import PersonaLibrary
from synthia.persona.model import PersonaError
from synthia.server.session import (
    MAX_IMAGE_BYTES,
    TURN_RUNNING,
    ChatSession,
    ImageError,
    LastRoute,
    TurnReport,
    load_image,
)
from tests.memory.test_hybrid import MONDAY, remember
from tests.retrieval.toy import Network, embedder
from tests.timing import HANG_TIMEOUT_S

INFO = ModelInfo("fake", 1000, vision=True, tools=False)


class Echo:
    """Answer 'you said: <text>', or fail when told to."""

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []
        self.fail: ProviderError | None = None
        self.unfinished = False

    @property
    def info(self) -> ModelInfo:
        return INFO

    async def stream(self, request: ChatRequest) -> AsyncGenerator[ChatChunk]:
        self.requests.append(request)
        yield ChatChunk(text="you said: ", model="vendor/echo")
        if self.fail:
            raise self.fail
        yield ChatChunk(text=request.messages[-1].text)
        if not self.unfinished:
            yield ChatChunk(finish_reason=FinishReason.STOP, usage=Usage(40, 3))


class Ticks:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 0.75
        return self.now


@pytest.fixture
def library() -> PersonaLibrary:
    return PersonaLibrary()


def session(library: PersonaLibrary, model: Echo) -> ChatSession:
    return ChatSession(model, library, "synthia", clock=Ticks())


async def run(chat: ChatSession, text: str) -> tuple[str, list[TurnReport]]:
    text_out: list[str] = []
    reports: list[TurnReport] = []
    async for item in chat.turn(text):
        if isinstance(item, TurnReport):
            reports.append(item)
        elif isinstance(item, ChatChunk):
            text_out.append(item.text)
    return "".join(text_out), reports


async def test_a_turn_streams_the_answer_then_reports_it(
    library: PersonaLibrary,
) -> None:
    chat = session(library, Echo())

    text, reports = await run(chat, "hello")

    assert text == "you said: hello"
    assert reports == [
        TurnReport("direct", "vendor/echo", 40, 3, 0.75, reasoning=Reasoning.AUTO)
    ]


async def test_close_earlier_turns_go_before_the_question_not_into_the_history(
    library: PersonaLibrary, tmp_path: Path
) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    recall = Recall(store, embedder(Network()))
    await remember(store, "my cat is called miso", "my sister lives in pune")
    await recall.backfill()
    model = Echo()
    chat = ChatSession(
        model, library, "synthia", clock=Ticks(), memory=Remembering(recall)
    )
    question = "what is the name of the pet"

    await run(chat, question)
    await run(chat, "thanks")

    asked = model.requests[0].messages[-1].text
    assert asked.startswith(f"{REMINDER_HEADER}\n")
    assert "  person: my cat is called miso\n" in asked
    assert "pune" not in asked
    assert asked.endswith(f"\n\n{question}")
    assert chat.history[0].text == question
    assert model.requests[1].messages[1].text == question
    assert [t.question for t in await store.search("name pet")] == [question]


async def test_facts_are_pinned_once_a_conversation_and_again_after_a_reset(
    library: PersonaLibrary, tmp_path: Path
) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    (source,) = await remember(store, "about me")
    await store.add_fact(source, "Has a cat named Miso.", FactKind.FACT, MONDAY)
    model = Echo()
    chat = ChatSession(
        model, library, "synthia", clock=Ticks(), memory=Remembering(Recall(store))
    )

    await run(chat, "one")
    later = MONDAY + timedelta(minutes=1)
    await store.add_fact(source, "Lives in Mumbai.", FactKind.FACT, later)
    await run(chat, "two")
    chat.reset()
    await run(chat, "three")

    persona = library.get("synthia").system_prompt()
    cat = f"{persona}\n\n{PINNED_HEADER}\n- Has a cat named Miso."
    assert [r.messages[0].text for r in model.requests] == [
        cat,
        cat,
        f"{persona}\n\n{PINNED_HEADER}\n- Lives in Mumbai.\n- Has a cat named Miso.",
    ]


async def test_every_request_starts_with_the_persona_and_carries_the_history(
    library: PersonaLibrary,
) -> None:
    model = Echo()
    chat = session(library, model)

    await run(chat, "one")
    await run(chat, "two")

    first, second = model.requests
    assert first.messages[0].role is Role.SYSTEM
    assert first.messages[0].text == library.get("synthia").system_prompt()
    assert [m.text for m in second.messages[1:]] == ["one", "you said: one", "two"]
    assert len(chat.history) == 4


async def test_a_failed_turn_leaves_no_trace_in_the_history(
    library: PersonaLibrary,
) -> None:
    model = Echo()
    chat = session(library, model)
    model.fail = ProviderError("down")

    with pytest.raises(ProviderError):
        await run(chat, "hello")

    assert chat.history == []


async def test_an_interrupted_turn_leaves_no_trace_in_the_history(
    library: PersonaLibrary,
) -> None:
    chat = session(library, Echo())

    turn = chat.turn("hello")
    await anext(turn)
    await turn.aclose()

    assert chat.history == []


class Held(Echo):
    """Echo, but the first answer waits until it is let go."""

    def __init__(self) -> None:
        super().__init__()
        self.holding = asyncio.Event()
        self.let_go = asyncio.Event()
        self._streams = 0

    async def stream(self, request: ChatRequest) -> AsyncGenerator[ChatChunk]:
        self._streams += 1
        if self._streams == 1:
            self.holding.set()
            await self.let_go.wait()
        async for chunk in super().stream(request):
            yield chunk


async def test_a_turn_asked_while_one_runs_is_refused_and_the_first_is_kept(
    library: PersonaLibrary,
) -> None:
    model = Held()
    chat = session(library, model)
    first = asyncio.create_task(run(chat, "first"))
    await asyncio.wait_for(model.holding.wait(), HANG_TIMEOUT_S)

    refused = ""
    try:
        await asyncio.wait_for(run(chat, "second"), HANG_TIMEOUT_S)
    except GatewayError as error:
        refused = str(error)
    model.let_go.set()
    answered, _ = await asyncio.wait_for(first, HANG_TIMEOUT_S)

    assert refused == TURN_RUNNING
    assert answered == "you said: first"
    assert [m.text for m in chat.history] == ["first", "you said: first"]
    assert (chat.drop_last(), chat.drop_last()) == (True, False)


async def test_an_answer_without_a_finish_is_shown_but_not_kept_or_reported(
    library: PersonaLibrary,
) -> None:
    model = Echo()
    model.unfinished = True
    chat = session(library, model)

    text, reports = await run(chat, "hello")

    assert text == "you said: hello"
    assert reports == []
    assert chat.history == []


async def test_the_report_names_the_route_the_router_announced(
    library: PersonaLibrary,
) -> None:
    routes = LastRoute()
    chat = ChatSession(Echo(), library, "synthia", routes, clock=Ticks())
    await routes(
        RouteDecided(route=Route.LOCAL, reason=RouteReason.BACKGROUND, model="qwen")
    )

    await routes(Event())  # other events are not routes and change nothing
    _, (report,) = await run(chat, "hello")

    assert (report.route, report.model) == (Route.LOCAL, "vendor/echo")


@pytest.mark.parametrize(
    "reason", [RouteReason.NO_SCREEN_CONSENT, RouteReason.NO_CONSENT]
)
async def test_the_report_says_which_consent_held_the_turn(
    library: PersonaLibrary, reason: RouteReason
) -> None:
    routes = LastRoute()
    chat = ChatSession(Echo(), library, "synthia", routes, clock=Ticks())
    await routes(RouteDecided(route=Route.LOCAL, reason=reason, model="qwen"))

    _, (report,) = await run(chat, "hello")

    assert report.no_screen_consent is (reason is RouteReason.NO_SCREEN_CONSENT)
    assert report.no_consent is (reason is RouteReason.NO_CONSENT)


async def test_each_turn_asks_for_the_sessions_level_and_reports_the_one_sent(
    library: PersonaLibrary,
) -> None:
    model = Echo()
    routes = LastRoute()
    chat = ChatSession(model, library, "synthia", routes, clock=Ticks())
    _, (direct,) = await run(chat, "one")
    chat.reasoning = Reasoning.HIGH
    await routes(
        RouteDecided(
            route=Route.REMOTE,
            reason=RouteReason.REMOTE_ASKED,
            model="m",
            reasoning=Reasoning.MEDIUM,
        )
    )
    _, (routed,) = await run(chat, "two")

    assert [r.reasoning for r in model.requests] == [Reasoning.AUTO, Reasoning.HIGH]
    assert direct.reasoning is Reasoning.AUTO
    assert routed.reasoning is Reasoning.MEDIUM


async def test_a_turn_may_leave_the_machine_only_after_remote_is_switched_on(
    library: PersonaLibrary,
) -> None:
    model = Echo()
    chat = session(library, model)

    await run(chat, "one")
    chat.use_remote = True
    await run(chat, "two")
    chat.use_remote = False
    await run(chat, "three")

    assert [r.use_remote for r in model.requests] == [False, True, False]


async def test_switching_and_adjusting_persona_change_the_next_prompt_only(
    library: PersonaLibrary,
) -> None:
    model = Echo()
    chat = session(library, model)
    await run(chat, "one")

    chat.switch("horizon")
    chat.adjust({"wit": 1.0})
    await run(chat, "two")

    system = model.requests[1].messages[0].text
    assert system.startswith("You are SYNTHIA Horizon, ")
    assert "Use dry wit freely" in system
    assert len(chat.history) == 4
    with pytest.raises(PersonaError):
        chat.switch("nobody")
    with pytest.raises(PersonaError):
        chat.adjust({"charm": 0.5})


async def test_reset_forgets_the_conversation(library: PersonaLibrary) -> None:
    chat = session(library, Echo())
    await run(chat, "one")

    chat.reset()

    assert chat.history == []


def test_an_image_request_carries_the_picture(library: PersonaLibrary) -> None:
    picture = ImagePart(b"\x89PNG", "image/png")

    request = session(library, Echo()).request("what is it?", picture)

    assert request.has_images


def test_an_image_is_read_with_the_media_type_of_its_suffix(tmp_path: Path) -> None:
    path = tmp_path / "Cat.JPG"
    path.write_bytes(b"\xff\xd8\xff")

    image = load_image(path)

    assert (image.media_type, image.data) == ("image/jpeg", b"\xff\xd8\xff")


def test_images_that_cannot_be_sent_are_refused_before_any_request(
    tmp_path: Path,
) -> None:
    huge = tmp_path / "huge.png"
    with huge.open("wb") as file:
        file.truncate(MAX_IMAGE_BYTES + 1)

    with pytest.raises(ImageError, match="not a PNG, JPEG, WebP or GIF"):
        load_image(tmp_path / "notes.txt")
    with pytest.raises(ImageError, match="cannot read"):
        load_image(tmp_path / "absent.png")
    with pytest.raises(ImageError, match="the limit is 20 MB"):
        load_image(huge)


def test_an_image_that_grew_after_its_size_was_read_is_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grown = tmp_path / "grown.png"
    with grown.open("wb") as file:
        file.truncate(3 * MAX_IMAGE_BYTES)
    stat, fstat = Path.stat, os.fstat

    def small(result: os.stat_result) -> os.stat_result:
        fields = list(result)
        fields[6] = 1
        return os.stat_result(fields)

    def path_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        return small(stat(path, follow_symlinks=follow_symlinks))

    def handle_stat(fd: int) -> os.stat_result:
        return small(fstat(fd))

    monkeypatch.setattr(Path, "stat", path_stat)
    monkeypatch.setattr(os, "fstat", handle_stat)
    tracemalloc.start()
    try:
        with pytest.raises(ImageError, match="the limit is 20 MB"):
            load_image(grown)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 2 * MAX_IMAGE_BYTES


@pytest.mark.skipif(os.name != "nt", reason="network drives are a Windows spelling")
@pytest.mark.parametrize(
    "path",
    [
        r"\\192.0.2.1\share\cat.png",
        "//192.0.2.1/share/cat.png",
        r"\\.\pipe\cat.png",
        r"\??\UNC\192.0.2.1\share\cat.png",
    ],
)
def test_an_image_on_a_network_share_is_refused_without_contacting_it(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def contacted(*_args: object, **_kwargs: object) -> NoReturn:
        message = "the share was contacted"
        raise AssertionError(message)

    monkeypatch.setattr(Path, "stat", contacted)

    with pytest.raises(ImageError, match="on a network share or device"):
        load_image(Path(path))


RESUMED = (
    Remembered(
        1, 7, datetime(2026, 10, 3, 9, 0, tzinfo=UTC), "my cat is Miso", "Noted."
    ),
    Remembered(2, 7, datetime(2026, 10, 3, 9, 1, tzinfo=UTC), "and my dog?", "Rex."),
)


def test_a_resumed_session_holds_each_turn_whole_as_its_last_persona(
    library: PersonaLibrary,
) -> None:
    chat = session(library, Echo())

    chat.resume(RESUMED, library.get("neon").name)

    assert [(m.role, m.text) for m in chat.history] == [
        (Role.USER, "my cat is Miso"),
        (Role.ASSISTANT, "Noted."),
        (Role.USER, "and my dog?"),
        (Role.ASSISTANT, "Rex."),
    ]
    assert chat.persona.name == library.get("neon").name
    assert chat.drop_last()
    assert [m.text for m in chat.history] == ["my cat is Miso", "Noted."]


def test_a_resumed_session_whose_persona_is_gone_keeps_its_own(
    library: PersonaLibrary,
) -> None:
    chat = session(library, Echo())

    chat.resume(RESUMED, "a persona removed since")

    assert chat.persona.name == library.get("synthia").name


def test_a_resumed_session_keeps_only_the_newest_turns_that_fit(
    library: PersonaLibrary,
) -> None:
    chat = session(library, Echo())
    long = "x" * int(chat.window.limit * chat.window.chars_per_token)
    turns = [
        Remembered(n, 7, datetime(2026, 10, 3, 9, n, tzinfo=UTC), f"q{n}", long)
        for n in range(3)
    ] + [Remembered(3, 7, datetime(2026, 10, 3, 9, 3, tzinfo=UTC), "q3", "short")]

    kept = chat.resume(turns, "SYNTHIA")

    assert kept == 1
    assert [m.text for m in chat.history] == ["q3", "short"]
    assert chat.summary == ""
    assert chat.drop_last()
    assert chat.history == []
