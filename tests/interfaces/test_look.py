import json
from dataclasses import replace
from pathlib import Path

import httpx
import numpy as np
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from synthia.gateway.errors import GatewayError
from synthia.gateway.providers import OPENROUTER_FREE
from synthia.interfaces import cli
from synthia.interfaces.cli import app
from synthia.interfaces.daemon_client import Consenting, conversation, report_from
from synthia.interfaces.doctor import Status
from synthia.interfaces.look import (
    DEFAULT_QUESTION,
    STAYED_PRIVATE,
    look_through_daemon,
    screen_png,
    stayed_local,
)
from synthia.kernel.config import Settings
from synthia.kernel.consent import ConsentBook, Scope
from synthia.server.api import report_of
from synthia.server.conversation import Reply
from synthia.server.session import TurnReport
from synthia.vision.encode import MAX_SIDE_PX
from synthia.vision.screen import Region, Screenshot, ScreenUnavailableError
from tests.interfaces.daemons import private_daemon
from tests.interfaces.test_chat import KEY, answer
from tests.interfaces.test_daemon_client import refuse

SEEING = replace(OPENROUTER_FREE, model=replace(OPENROUTER_FREE.model, vision=True))
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _shot(width: int, height: int) -> Screenshot:
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    return Screenshot(pixels, Region(0, 0, width, height), captured_ns=0)


def test_the_whole_screen_is_shrunk_to_what_a_vision_model_reads() -> None:
    asked: list[Region | None] = []

    def capture(region: Region | None) -> Screenshot:
        asked.append(region)
        return _shot(3840, 1080)

    data = screen_png(capture)

    assert asked == [None]
    assert data.startswith(PNG_SIGNATURE)
    width, height = int.from_bytes(data[16:20]), int.from_bytes(data[20:24])
    assert max(width, height) <= MAX_SIDE_PX


def _home(tmp_path: Path, *scopes: Scope) -> Settings:
    book = ConsentBook(tmp_path)
    for scope in scopes:
        book.decide(SEEING.receiver, scope, granted=True, by="cli")
    return Settings(home=tmp_path, openrouter_api_key=SecretStr(KEY))


def _provider(sent: list[dict[str, object]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, json={"data": {}})
        sent.append(json.loads(request.content))
        return httpx.Response(200, content=answer("A code editor."))

    return httpx.MockTransport(handler)


async def _agree(_provider: str, _url: str) -> bool:
    return True


async def _look(
    home: Path, image: Path, *, consent: Consenting = _agree
) -> tuple[str, list[Reply]]:
    written: list[str] = []
    told: list[Reply] = []
    await look_through_daemon(
        home,
        "what is this?",
        image,
        use_remote=True,
        consent=consent,
        write=written.append,
        told=told.append,
    )
    return "".join(written), told


def _image(tmp_path: Path) -> Path:
    image = tmp_path / "screen.png"
    image.write_bytes(screen_png(lambda _: _shot(64, 32)))
    return image


async def test_a_look_goes_out_with_the_screen_yes_and_no_tools(
    tmp_path: Path,
) -> None:
    settings = _home(tmp_path, Scope.CHAT, Scope.SCREEN)
    sent: list[dict[str, object]] = []

    with private_daemon(settings, _provider(sent), remote=SEEING):
        said, _ = await _look(tmp_path, _image(tmp_path))

    assert said == "A code editor."
    assert len(sent) == 1
    assert "image_url" in json.dumps(sent[0])
    assert "tools" not in sent[0]


async def test_a_look_never_leaves_without_the_screen_yes(tmp_path: Path) -> None:
    settings = _home(tmp_path, Scope.CHAT)
    sent: list[dict[str, object]] = []

    with (
        private_daemon(settings, _provider(sent), remote=SEEING),
        pytest.raises(GatewayError, match=r"--screen"),
    ):
        await _look(tmp_path, _image(tmp_path))

    assert sent == []


async def test_a_look_asks_for_the_chat_yes_and_sends_nothing_after_a_no(
    tmp_path: Path,
) -> None:
    settings = _home(tmp_path)
    sent: list[dict[str, object]] = []
    asked: list[str] = []

    async def refuse_chat(provider: str, _url: str) -> bool:
        asked.append(provider)
        return False

    with (
        private_daemon(settings, _provider(sent), remote=SEEING),
        pytest.raises(GatewayError),
    ):
        await _look(tmp_path, _image(tmp_path), consent=refuse_chat)

    assert asked == ["openrouter"]
    assert sent == []


async def test_a_look_is_not_remembered_so_the_chat_before_it_resumes(
    tmp_path: Path,
) -> None:
    settings = _home(tmp_path, Scope.CHAT, Scope.SCREEN)
    sent: list[dict[str, object]] = []

    with private_daemon(settings, _provider(sent), remote=SEEING) as info:
        async with conversation(info, refuse) as talk:
            await talk.remote(on=True)
            async for _ in talk.turn("my cat is called miso"):
                pass
        await _look(tmp_path, _image(tmp_path))
        async with conversation(info, refuse) as talk:
            resumed = await talk.resume()

    assert len(sent) == 2
    assert resumed.errors == ()


@pytest.mark.parametrize("held", [True, False])
def test_the_daemon_tells_the_client_whether_the_screen_was_held(*, held: bool) -> None:
    report = TurnReport("local", "qwen", 9, 3, 0.5, no_screen_consent=held)

    sent = json.loads(json.dumps(report_of(report)))

    assert report_from(sent).no_screen_consent is held


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SYNTHIA_HOME", str(tmp_path))
    monkeypatch.setenv("SYNTHIA_OPENROUTER_API_KEY", KEY)
    monkeypatch.setenv("SYNTHIA_BRAIN", "local")
    return tmp_path


@pytest.mark.usefixtures("home")
def test_a_locked_screen_is_said_and_nothing_is_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def locked() -> bytes:
        message = "the session is locked"
        raise ScreenUnavailableError(message)

    async def never(*_: object, **__: object) -> None:
        raise AssertionError

    monkeypatch.setattr(cli, "screen_png", locked)
    monkeypatch.setattr(cli, "look_through_daemon", never)

    result = CliRunner().invoke(app, ["look"])

    assert result.exit_code == Status.FAIL
    assert "the screen cannot be read: the session is locked" in result.stderr


@pytest.mark.usefixtures("home")
def test_an_empty_question_is_refused_before_the_screen_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never() -> bytes:
        raise AssertionError

    monkeypatch.setattr(cli, "screen_png", never)

    result = CliRunner().invoke(app, ["look", "  "])

    assert result.exit_code == Status.FAIL
    assert "the question is empty" in result.stderr


HELD = {
    "screen": (
        TurnReport("local", "qwen", 9, 3, 0.5, no_screen_consent=True),
        stayed_local("openrouter"),
    ),
    "private": (
        TurnReport("local", "qwen", 9, 3, 0.5, held_private=True),
        STAYED_PRIVATE,
    ),
    "neither": (TurnReport("remote", "vendor/free", 9, 3, 0.5), None),
}


@pytest.mark.usefixtures("home")
@pytest.mark.parametrize("held", HELD)
def test_the_command_says_why_the_screen_stayed_on_this_machine(
    monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    report, line = HELD[held]
    asked: list[tuple[str, bytes]] = []

    async def daemon(
        _home: Path, question: str, image: Path, **kwargs: object
    ) -> TurnReport:
        asked.append((question, image.read_bytes()))
        write = kwargs["write"]
        assert callable(write)
        write("an editor\x1b[2J\nand a terminal")
        return report

    monkeypatch.setattr(cli, "screen_png", lambda: b"png")
    monkeypatch.setattr(cli, "look_through_daemon", daemon)

    result = CliRunner().invoke(app, ["look"])

    assert result.exit_code == 0
    assert asked == [(DEFAULT_QUESTION, b"png")]
    assert "an editor\\x1b[2J\nand a terminal\n" in result.stdout
    held_lines = [
        s for s in (stayed_local("openrouter"), STAYED_PRIVATE) if s in result.stdout
    ]
    assert held_lines == ([] if line is None else [line])


@pytest.mark.usefixtures("home")
def test_an_answer_cut_off_before_its_end_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def daemon(*_: object, **kwargs: object) -> None:
        write = kwargs["write"]
        assert callable(write)
        write("half")

    monkeypatch.setattr(cli, "screen_png", lambda: b"png")
    monkeypatch.setattr(cli, "look_through_daemon", daemon)

    result = CliRunner().invoke(app, ["look"])

    assert result.exit_code == Status.FAIL
    assert result.stdout == "half\n"
    assert "the answer was cut off before its end" in result.stderr
