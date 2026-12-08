import json
from collections.abc import AsyncGenerator, Callable
from dataclasses import replace
from pathlib import Path

import httpx
import numpy as np
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from synthia.gateway.providers import OPENROUTER_FREE
from synthia.interfaces import cli
from synthia.interfaces.cli import app
from synthia.interfaces.daemon_client import conversation
from synthia.interfaces.doctor import Status
from synthia.interfaces.look import STAYED_PRIVATE, stayed_local
from synthia.interfaces.watch import (
    CountedCapture,
    Verdict,
    paced,
    until_question,
    verdict,
    watch_through_daemon,
)
from synthia.kernel.config import Settings
from synthia.kernel.consent import ConsentBook, Scope
from synthia.server.session import TurnReport
from synthia.vision.change import Change
from synthia.vision.screen import Region, Screenshot
from synthia.vision.watch import Seen
from tests.interfaces.daemons import private_daemon
from tests.interfaces.test_chat import KEY, answer
from tests.interfaces.test_daemon_client import refuse

SEEING = replace(OPENROUTER_FREE, model=replace(OPENROUTER_FREE.model, vision=True))


def _seen(shade: int, changed: float = 1.0) -> Seen:
    pixels = np.full((32, 64, 3), shade, dtype=np.uint8)
    region = Region(0, 0, 64, 32)
    return Seen(Screenshot(pixels, region, captured_ns=0), Change(changed, region))


async def _frames(count: int | None = None) -> AsyncGenerator[Seen]:
    shade = 0
    while count is None or shade < count:
        yield _seen(shade)
        shade += 1


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


async def _take(
    clock: _Clock, *, every_s: float, max_asks: int, spend_s: float, count: int | None
) -> int:
    taken = 0
    frames = paced(
        _frames(count),
        every_s=every_s,
        max_asks=max_asks,
        clock=clock,
        sleep=clock.sleep,
    )
    async for _ in frames:
        taken += 1
        clock.now += spend_s
    return taken


async def test_paced_waits_out_what_is_left_of_each_interval_after_the_ask() -> None:
    clock = _Clock()

    taken = await _take(clock, every_s=60, max_asks=3, spend_s=15, count=None)

    assert taken == 3
    assert clock.slept == [45, 45]


async def test_paced_does_not_wait_after_an_ask_longer_than_the_interval() -> None:
    clock = _Clock()

    taken = await _take(clock, every_s=10, max_asks=5, spend_s=12, count=2)

    assert taken == 2
    assert clock.slept == []


async def test_paced_stops_the_watcher_when_it_reaches_the_cap() -> None:
    clock = _Clock()
    closed: list[bool] = []

    async def watcher() -> AsyncGenerator[Seen]:
        try:
            while True:
                yield _seen(0)
        finally:
            closed.append(True)

    async for _ in paced(
        watcher(), every_s=1, max_asks=2, clock=clock, sleep=clock.sleep
    ):
        pass

    assert closed == [True]


@pytest.mark.parametrize(("every_s", "max_asks"), [(0, 1), (-1, 1), (1, 0)])
async def test_paced_refuses_a_bound_that_is_not_positive(
    every_s: float, max_asks: int
) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        await _take(_Clock(), every_s=every_s, max_asks=max_asks, spend_s=0, count=1)


def test_counted_capture_counts_each_screenshot() -> None:
    counted = CountedCapture(lambda _: _seen(0).shot)

    counted(None)
    counted(Region(0, 0, 8, 8))

    assert counted.taken == 2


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


async def test_each_ask_carries_only_its_own_screen_and_no_tools(
    tmp_path: Path,
) -> None:
    settings = _home(tmp_path, Scope.CHAT, Scope.SCREEN)
    sent: list[dict[str, object]] = []
    events: list[str] = []
    reports: list[TurnReport | None] = []

    def write(text: str) -> None:
        if text:
            events.append(f"said {text}")

    def answered(report: TurnReport | None) -> bool:
        reports.append(report)
        return True

    with private_daemon(settings, _provider(sent), remote=SEEING):
        await watch_through_daemon(
            tmp_path,
            "what changed?",
            _frames(2),
            tmp_path,
            use_remote=True,
            consent=_agree,
            write=write,
            told=lambda _: None,
            seeing=lambda seen: events.append(f"saw {seen.change.changed}"),
            answered=answered,
        )

    assert len(sent) == 2
    assert [json.dumps(body).count('"type": "image_url"') for body in sent] == [1, 1]
    assert all("tools" not in body for body in sent)
    assert events == ["saw 1.0", "said A code editor."] * 2
    assert [report is not None for report in reports] == [True, True]


async def test_a_watch_is_not_remembered_so_the_chat_before_it_resumes(
    tmp_path: Path,
) -> None:
    settings = _home(tmp_path, Scope.CHAT, Scope.SCREEN)
    sent: list[dict[str, object]] = []

    with private_daemon(settings, _provider(sent), remote=SEEING) as info:
        async with conversation(info, refuse) as talk:
            await talk.remote(on=True)
            async for _ in talk.turn("my cat is called miso"):
                pass
        await watch_through_daemon(
            tmp_path,
            "what changed?",
            _frames(1),
            tmp_path,
            use_remote=True,
            consent=_agree,
            write=lambda _: None,
            told=lambda _: None,
            seeing=lambda _: None,
            answered=lambda _: True,
        )
        async with conversation(info, refuse) as talk:
            resumed = await talk.resume()

    assert len(sent) == 2
    assert resumed.errors == ()


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SYNTHIA_HOME", str(tmp_path))
    monkeypatch.setenv("SYNTHIA_OPENROUTER_API_KEY", KEY)
    monkeypatch.setenv("SYNTHIA_BRAIN", "local")
    return tmp_path


def _scripted_screen(monkeypatch: pytest.MonkeyPatch, shots: int) -> None:
    async def watch_screen(
        *, capture: Callable[[Region | None], Screenshot]
    ) -> AsyncGenerator[Seen]:
        for shade in range(shots):
            capture(None)
            capture(None)
            yield _seen(shade, changed=0.25)

    def capture(_: Region | None) -> Screenshot:
        return _seen(0).shot

    monkeypatch.setattr(cli, "screen_capture", capture)
    monkeypatch.setattr(cli, "watch_screen", watch_screen)


def _daemon(
    reports: list[TurnReport | None],
    answers: list[str] | None = None,
    asked: list[str] | None = None,
) -> Callable[..., object]:
    async def daemon(
        _home: Path,
        question: str,
        frames: AsyncGenerator[Seen],
        _folder: Path,
        **kwargs: object,
    ) -> None:
        seeing, write, answered = kwargs["seeing"], kwargs["write"], kwargs["answered"]
        assert callable(seeing)
        assert callable(write)
        assert callable(answered)
        async for seen in frames:
            if asked is not None:
                asked.append(question)
            seeing(seen)
            write("an editor" if answers is None else answers.pop(0))
            if not answered(reports.pop(0)):
                return

    return daemon


@pytest.mark.usefixtures("home")
def test_a_watch_stops_at_its_cap_and_says_why_the_screen_stayed_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held = TurnReport("local", "qwen", 9, 3, 0.5, no_screen_consent=True)
    _scripted_screen(monkeypatch, shots=5)
    monkeypatch.setattr(cli, "watch_through_daemon", _daemon([held, held]))

    result = CliRunner().invoke(app, ["watch", "--every", "1", "--max-asks", "2"])

    assert result.exit_code == 0, result.output
    assert result.stdout.count("25.0% of the screen changed") == 2
    assert result.stdout.count("an editor\n") == 2
    assert result.stdout.count(stayed_local("openrouter")) == 1
    assert "stopped after 2 asks (--max-asks 2)" in result.stdout
    assert "4 screenshots in " in result.stdout
    assert ", 2 asked about: " in result.stdout


@pytest.mark.usefixtures("home")
def test_each_reason_the_screen_stayed_is_said_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    screen = TurnReport("local", "qwen", 9, 3, 0.5, no_screen_consent=True)
    private = TurnReport("local", "qwen", 9, 3, 0.5, held_private=True)
    _scripted_screen(monkeypatch, shots=4)
    monkeypatch.setattr(
        cli, "watch_through_daemon", _daemon([screen, private, screen, private])
    )

    result = CliRunner().invoke(app, ["watch", "--every", "1", "--max-asks", "4"])

    assert result.exit_code == 0, result.output
    assert result.stdout.count(stayed_local("openrouter")) == 1
    assert result.stdout.count(STAYED_PRIVATE) == 1


@pytest.mark.usefixtures("home")
def test_an_answer_cut_off_is_said_and_the_watch_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    done = TurnReport("remote", "vendor/free", 9, 3, 0.5)
    _scripted_screen(monkeypatch, shots=2)
    monkeypatch.setattr(cli, "watch_through_daemon", _daemon([None, done]))

    result = CliRunner().invoke(app, ["watch", "--every", "1", "--max-asks", "2"])

    assert result.exit_code == 0, result.output
    assert result.stderr.count("the answer was cut off before its end") == 1
    assert "stopped after 2 asks" in result.stdout


@pytest.mark.usefixtures("home")
@pytest.mark.parametrize("arguments", [["  "], ["--every", "0"], ["--max-asks", "0"]])
def test_a_watch_with_nothing_to_ask_or_no_room_never_reads_the_screen(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    def never(_: Region | None) -> Screenshot:
        raise AssertionError

    monkeypatch.setattr(cli, "screen_capture", never)

    result = CliRunner().invoke(app, ["watch", *arguments])

    assert result.exit_code == Status.FAIL


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("YES", Verdict.YES),
        ("Yes.", Verdict.YES),
        ("**Yes**, the build finished.", Verdict.YES),
        ("  yes\nthe dialog is gone", Verdict.YES),
        ("No", Verdict.NO),
        ("NO.", Verdict.NO),
        ("No, it does not say yes.", Verdict.NO),
        ("", Verdict.UNCLEAR),
        ("   ", Verdict.UNCLEAR),
        ("Maybe", Verdict.UNCLEAR),
        ("The answer is yes.", Verdict.UNCLEAR),
        ("Yesterday's build is shown.", Verdict.UNCLEAR),
        ("Nothing has changed.", Verdict.UNCLEAR),
    ],
)
def test_a_verdict_is_read_from_the_first_word_only(
    answer: str, expected: Verdict
) -> None:
    assert verdict(answer) is expected


def test_the_until_question_carries_the_condition_and_asks_for_yes_or_no() -> None:
    asked = until_question("  the build finished \n")

    assert "the build finished?" in asked
    assert "YES or NO as your first word" in asked


async def test_a_watch_stops_as_soon_as_it_is_told_to(tmp_path: Path) -> None:
    settings = _home(tmp_path, Scope.CHAT, Scope.SCREEN)
    sent: list[dict[str, object]] = []

    with private_daemon(settings, _provider(sent), remote=SEEING):
        await watch_through_daemon(
            tmp_path,
            "is it done?",
            _frames(3),
            tmp_path,
            use_remote=True,
            consent=_agree,
            write=lambda _: None,
            told=lambda _: None,
            seeing=lambda _: None,
            answered=lambda _: False,
        )

    assert len(sent) == 1


DONE = TurnReport("remote", "vendor/free", 9, 3, 0.5)


@pytest.mark.usefixtures("home")
def test_until_says_not_yet_then_rings_and_stops_at_the_first_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []
    _scripted_screen(monkeypatch, shots=5)
    monkeypatch.setattr(
        cli,
        "watch_through_daemon",
        _daemon([DONE] * 3, ["No, still building.", "**Yes**, it says done."], asked),
    )

    result = CliRunner().invoke(
        app, ["watch", "--until", "the build finished", "--every", "1"]
    )

    assert result.exit_code == 0, result.output
    assert asked == [until_question("the build finished")] * 2
    assert result.stdout.count("25.0% changed: not yet") == 1
    assert "still building" not in result.stdout
    assert "25.0% changed: yes\n**Yes**, it says done.\n\a" in result.stdout
    assert "without a yes" not in result.stdout
    assert ", 2 asked about: " in result.stdout


@pytest.mark.usefixtures("home")
def test_until_shows_an_unclear_answer_and_exits_1_without_a_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _scripted_screen(monkeypatch, shots=5)
    monkeypatch.setattr(
        cli, "watch_through_daemon", _daemon([DONE] * 2, ["Hard to say.", "No."])
    )

    result = CliRunner().invoke(
        app, ["watch", "--until", "it is done", "--every", "1", "--max-asks", "2"]
    )

    assert result.exit_code == 1, result.output
    assert "no clear yes or no, so not yet\nHard to say.\n" in result.stdout
    assert "\a" not in result.stdout
    assert "stopped after 2 asks without a yes (--max-asks 2)" in result.stdout


@pytest.mark.usefixtures("home")
@pytest.mark.parametrize(
    "arguments", [["what is this?", "--until", "done"], ["--until", "  "]]
)
def test_until_with_a_question_or_nothing_to_wait_for_is_refused(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    def never(_: Region | None) -> Screenshot:
        raise AssertionError

    monkeypatch.setattr(cli, "screen_capture", never)

    result = CliRunner().invoke(app, ["watch", *arguments])

    assert result.exit_code == Status.FAIL
    assert "--until" in result.stderr
