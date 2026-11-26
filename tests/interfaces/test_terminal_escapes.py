from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from synthia.agent.loop import ToolFinished
from synthia.agent.trace import Record
from synthia.gateway.types import ToolCall
from synthia.interfaces import cli
from synthia.interfaces.chat import MAX_SHOWN, describe_call
from synthia.interfaces.cli import app
from synthia.interfaces.commands import parse
from synthia.interfaces.trace_view import build_tree
from synthia.memory.facts import Consolidated
from tests.interfaces.test_chat import app_for, event
from tests.interfaces.test_trace_view import ended, model, outline, started

ESC, BEL = chr(0x1B), chr(0x07)
CLIPBOARD = f"{ESC}]52;c;cm0gLXJm{BEL}"
CLIPBOARD_SHOWN = "\\x1b]52;c;cm0gLXJm\\x07"


@pytest.mark.parametrize(
    ("records", "line"),
    [
        (
            [
                started("c", "fetch_url", "{}"),
                ended("c", "fetch_url", f"a{CLIPBOARD}b", ok=True),
            ],
            f"a{CLIPBOARD_SHOWN}b",
        ),
        (
            [model(f"stop{ESC}[2J", tokens=None, thought=0)],
            (
                "model local qwen3.5-4b, thinking low | stop\\x1b[2J"
                " | tokens not reported | 3.1 s"
            ),
        ),
    ],
    ids=["tool-result", "model-finish"],
)
def test_terminal_controls_in_a_trace_are_shown_escaped(
    records: list[Record], line: str
) -> None:
    assert outline(build_tree("s", records))[-1].strip() == line


def test_a_failed_call_line_escapes_its_name_arguments_and_result() -> None:
    call = ToolCall("call_0", f"no{ESC}c", f'{{"u": "{ESC}c"}}')

    line = describe_call(ToolFinished(call, f"boom{ESC}c", ok=False, seconds=0.0))

    assert line == 'tool no\\x1bc {"u": "\\x1bc"} | boom\\x1bc | 0.0 s'


def _streamed(*parts: str) -> bytes:
    body = b"".join(
        event({"model": "vendor/free", "choices": [{"delta": {"content": p}}]})
        for p in parts
    )
    end = event({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    return body + end + b"data: [DONE]\n\n"


async def test_a_streamed_answer_escapes_controls_split_across_chunks(
    tmp_path: Path,
) -> None:
    streamed = _streamed("one ", ESC, "]52;c;cm0gLXJm", BEL, "\ntwo")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=streamed))
    ) as client:
        chat, out = await app_for(tmp_path, client)
        await chat.handle(parse("hello"))

    assert ESC not in out.getvalue()
    assert out.getvalue().startswith(f"one {CLIPBOARD_SHOWN}\ntwo\n")


def test_a_command_line_error_from_a_provider_is_shown_escaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def failed(_: Path) -> Consolidated:
        return Consolidated(
            asked=1,
            merged=0,
            seconds=0.1,
            scheduled=False,
            stopped=False,
            error=f"HTTP 500: oops{CLIPBOARD}",
        )

    monkeypatch.setenv("SYNTHIA_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "consolidate_memory", failed)

    result = CliRunner().invoke(app, ["memory", "consolidate"])

    assert ESC not in result.output
    assert result.stderr.splitlines()[-1] == f"error: HTTP 500: oops{CLIPBOARD_SHOWN}"


def test_a_trace_line_full_of_controls_stays_within_one_line() -> None:
    records: list[Record] = [
        started("c", "fetch_url", "{}"),
        ended("c", "fetch_url", chr(0x9B) * 200, ok=True),
    ]

    assert len(outline(build_tree("s", records))[-1].strip()) <= MAX_SHOWN


async def test_a_provider_error_is_shown_escaped(tmp_path: Path) -> None:
    refusing = httpx.MockTransport(
        lambda _: httpx.Response(401, json={"error": {"message": f"bad key{ESC}c"}})
    )
    async with httpx.AsyncClient(transport=refusing) as client:
        chat, out = await app_for(tmp_path, client)
        await chat.handle(parse("hello"))

    assert ESC not in out.getvalue()
    assert "bad key\\x1bc" in out.getvalue()
