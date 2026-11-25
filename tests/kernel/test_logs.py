import asyncio
import io
import json
import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NoReturn

import pytest
from hypothesis import given
from hypothesis import strategies as st

from synthia.kernel.config import LogFormat, LogLevel, Settings
from synthia.kernel.logs import (
    HANDLER_NAME,
    REDACTED,
    ConsoleFormatter,
    JsonFormatter,
    Redactor,
    configure_logging,
    correlation,
    current_correlation_id,
    logging_to,
    mask_secrets,
    secret_values,
)

PLANTED = "sk-or-v1-planted-0123456789abcdef"  # pragma: allowlist secret
TEST_LOGGER = "synthia.test"


def fail(error: type[Exception], message: str) -> NoReturn:
    raise error(message)


def make_settings(fmt: LogFormat, key: str | None = PLANTED) -> Settings:
    return Settings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        home=Path(),
        log_format=fmt,
        log_level=LogLevel.DEBUG,
        openrouter_api_key=key,  # pyright: ignore[reportArgumentType]
    )


@pytest.fixture
def captured() -> Iterator[tuple[io.StringIO, list[logging.Handler]]]:
    root = logging.getLogger()
    before, level = list(root.handlers), root.level
    stream = io.StringIO()
    yield stream, before
    root.handlers[:] = before
    root.setLevel(level)


def json_lines(stream: io.StringIO) -> list[dict[str, Any]]:
    """Return this test's records only; asyncio logs its own at DEBUG."""
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    return [line for line in lines if line["logger"] == TEST_LOGGER]


def test_json_record_carries_the_standard_fields(
    captured: tuple[io.StringIO, list[logging.Handler]],
) -> None:
    stream, _ = captured
    configure_logging(make_settings(LogFormat.JSON), stream)

    logging.getLogger("synthia.test").info("hello %s", "world", extra={"turn": 3})

    (line,) = json_lines(stream)
    assert line["level"] == "INFO"
    assert line["logger"] == "synthia.test"
    assert line["msg"] == "hello world"
    assert line["turn"] == 3
    assert line["correlation_id"] is None
    assert line["ts"].endswith("+00:00")


def test_correlation_id_is_scoped_to_the_block_and_its_tasks(
    captured: tuple[io.StringIO, list[logging.Handler]],
) -> None:
    stream, _ = captured
    configure_logging(make_settings(LogFormat.JSON), stream)
    log = logging.getLogger("synthia.test")

    async def child() -> None:
        log.info("inside a task")

    async def turn() -> None:
        with correlation("turn-42"):
            await asyncio.create_task(child())
        log.info("after")

    asyncio.run(turn())

    first, second = json_lines(stream)
    assert first["correlation_id"] == "turn-42"
    assert second["correlation_id"] is None
    assert current_correlation_id() is None


@pytest.mark.parametrize("fmt", list(LogFormat))
def test_a_secret_is_redacted_wherever_it_enters_the_record(
    captured: tuple[io.StringIO, list[logging.Handler]], fmt: LogFormat
) -> None:
    stream, _ = captured
    configure_logging(make_settings(fmt), stream)
    log = logging.getLogger("synthia.test")

    log.warning("key in message " + PLANTED)  # noqa: G003 - the template itself is under test
    log.warning("key in args %s", PLANTED)
    log.warning("key in extra", extra={"header": f"Bearer {PLANTED}"})
    try:
        fail(ValueError, PLANTED)
    except ValueError:
        log.exception("key in traceback")

    output = stream.getvalue()
    assert PLANTED not in output
    assert output.count(REDACTED) >= 4


@pytest.mark.parametrize("fmt", list(LogFormat))
def test_a_secret_json_escapes_is_redacted_too(
    captured: tuple[io.StringIO, list[logging.Handler]], fmt: LogFormat
) -> None:
    stream, _ = captured
    planted = 'sk-or-v1-quote"back\\slash\ttab'
    configure_logging(make_settings(fmt, key=planted), stream)

    logging.getLogger(TEST_LOGGER).warning("provider said %s", planted)

    output = stream.getvalue()
    assert planted not in output
    assert json.dumps(planted)[1:-1] not in output
    assert "quote" not in output
    assert f"provider said {REDACTED}" in output


def test_console_format_is_one_readable_line(
    captured: tuple[io.StringIO, list[logging.Handler]],
) -> None:
    stream, _ = captured
    configure_logging(make_settings(LogFormat.CONSOLE), stream)

    with correlation("c-1"):
        logging.getLogger("synthia.test").error("failed", extra={"code": 7})

    line = stream.getvalue().rstrip("\n")
    assert "\n" not in line
    assert "ERROR   synthia.test: failed [c-1] code=7" in line


def test_configuring_twice_leaves_one_handler(
    captured: tuple[io.StringIO, list[logging.Handler]],
) -> None:
    stream, before = captured
    configure_logging(make_settings(LogFormat.JSON), stream)
    configure_logging(make_settings(LogFormat.CONSOLE), stream)

    ours = [h for h in logging.getLogger().handlers if h.get_name() == HANDLER_NAME]
    assert len(ours) == 1
    assert len(logging.getLogger().handlers) == len(before) + 1


def test_logging_to_a_file_writes_there_then_restores_the_root_logger(
    tmp_path: Path, captured: tuple[io.StringIO, list[logging.Handler]]
) -> None:
    _, before = captured
    root = logging.getLogger()
    level = root.level
    path = tmp_path / "logs" / "synthia.log"
    with logging_to(make_settings(LogFormat.CONSOLE), path):
        logging.getLogger(TEST_LOGGER).warning("key %s", PLANTED)
        inside = list(root.handlers)
    logging.getLogger(TEST_LOGGER).warning("after")

    text = path.read_text(encoding="utf-8")
    assert f"key {REDACTED}" in text
    assert PLANTED not in text
    assert "after" not in text
    assert len(inside) == len(before) + 1
    assert (root.handlers, root.level) == (before, level)


def test_level_filters_records(
    captured: tuple[io.StringIO, list[logging.Handler]],
) -> None:
    stream, _ = captured
    settings = make_settings(LogFormat.JSON).model_copy(
        update={"log_level": LogLevel.WARNING}
    )
    configure_logging(settings, stream)

    logging.getLogger("synthia.test").info("dropped")
    logging.getLogger("synthia.test").warning("kept")

    assert [line["msg"] for line in json_lines(stream)] == ["kept"]


def test_unserialisable_extra_is_rendered_as_text() -> None:
    record = logging.LogRecord("x", logging.INFO, "", 0, "m", None, None)
    record.path = Path("a") / "b"

    assert json.loads(JsonFormatter(Redactor()).format(record))["path"] == str(
        Path("a") / "b"
    )


def test_secret_values_lists_only_secrets_that_are_set() -> None:
    assert secret_values(make_settings(LogFormat.JSON)) == [PLANTED]
    assert secret_values(make_settings(LogFormat.JSON, key=None)) == []


def test_every_provider_key_is_masked_in_the_log(
    captured: tuple[io.StringIO, list[logging.Handler]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream, _ = captured
    provider = "sk-vendor-planted-0123456789abcdef"  # pragma: allowlist secret
    monkeypatch.setenv("SYNTHIA_VENDOR_B_API_KEY", provider)
    settings = make_settings(LogFormat.JSON)
    configure_logging(settings, stream)

    logging.getLogger(TEST_LOGGER).info("sent %s", provider)

    assert secret_values(settings) == [PLANTED, provider]
    (line,) = json_lines(stream)
    assert line["msg"] == f"sent {REDACTED}"
    assert provider not in stream.getvalue()


def test_a_secret_containing_another_is_masked_whole() -> None:
    redactor = Redactor(["abc", "xxabcxx"])

    assert redactor.redact("see xxabcxx and abc") == f"see {REDACTED} and {REDACTED}"


def test_overlapping_occurrences_of_a_secret_are_masked_as_one() -> None:
    assert Redactor(["abab"]).redact("xababab y") == f"x{REDACTED} y"


def test_the_mask_is_one_repeated_character() -> None:
    # mask_secrets ends only because a run of masks spells nothing but runs of
    # one character, which maskable already refuses.
    assert len(set(REDACTED)) == 1


def test_secrets_that_overlap_each_other_are_masked_as_one() -> None:
    assert mask_secrets("x-abcd-y", ["abc", "bcd"]) == f"x-{REDACTED}-y"


def _covered_positions_masked(text: str, secret: str) -> str:
    covered = {
        position
        for start in range(len(text) - len(secret) + 1)
        if text.startswith(secret, start)
        for position in range(start, start + len(secret))
    }
    out: list[str] = []
    for position, char in enumerate(text):
        if position not in covered:
            out.append(char)
        elif position - 1 not in covered:
            out.append(REDACTED)
    return "".join(out)


@given(
    st.text(alphabet=st.sampled_from("ab"), min_size=1, max_size=4),
    st.text(alphabet=st.sampled_from("ab"), max_size=12),
)
def test_no_character_of_any_occurrence_survives(secret: str, text: str) -> None:
    assert mask_secrets(text, [secret]) == _covered_positions_masked(text, secret)


def test_values_inside_the_mask_are_ignored() -> None:
    assert Redactor(["", "*", "***"]).redact("text *") == "text *"


@pytest.mark.parametrize(
    ("secret", "text"), [("x*", "xx*"), ("*x", "*xx"), ("a*b", "aa*bb*b")]
)
def test_the_mask_cannot_rebuild_a_secret(secret: str, text: str) -> None:
    assert secret not in Redactor([secret]).redact(text)


@given(
    st.text(alphabet=st.sampled_from("ab*"), min_size=1),
    st.text(alphabet=st.sampled_from("ab*")),
    st.text(alphabet=st.sampled_from("ab*")),
)
def test_no_secret_survives_even_beside_mask_characters(
    secret: str, before: str, after: str
) -> None:
    redacted = Redactor([secret]).redact(before + secret + after)

    assert secret not in redacted or secret in REDACTED


@given(st.text(min_size=1), st.text(), st.text())
def test_no_registered_secret_survives_redaction(
    secret: str, before: str, after: str
) -> None:
    redacted = Redactor([secret]).redact(before + secret + after)

    assert secret not in redacted or secret in REDACTED


def test_console_formatter_appends_the_traceback() -> None:
    try:
        fail(RuntimeError, "boom")
    except RuntimeError:
        record = logging.LogRecord(
            "x", logging.ERROR, "", 0, "m", None, exc_info=sys.exc_info()
        )

    text = ConsoleFormatter(Redactor()).format(record)

    assert text.splitlines()[0].endswith("x: m")
    assert "RuntimeError: boom" in text
