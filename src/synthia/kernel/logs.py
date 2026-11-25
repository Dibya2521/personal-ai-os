"""Structured logging on the standard library, with secrets redacted.

Every library SYNTHIA uses already logs through :mod:`logging`, so one handler
on the root logger sees everything. Records are rendered as one JSON object per
line or as readable console lines, and carry the correlation id of the work
that produced them.

Redaction runs on the fully formatted text, after arguments, extra fields and
tracebacks have been rendered into it, because a secret can arrive through any
of them.
"""

from __future__ import annotations

import heapq
import json
import logging
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar, TextIO, override

from pydantic import SecretStr

from synthia.kernel.config import LogFormat, Settings

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Iterator
    from pathlib import Path

REDACTED = "**********"
HANDLER_NAME = "synthia"

_correlation_id: ContextVar[str | None] = ContextVar("correlation_id", default=None)

# Attributes every LogRecord has. Anything else on a record came from `extra=`.
_STANDARD_ATTRIBUTES = frozenset(
    vars(logging.LogRecord("", logging.INFO, "", 0, "", None, None))
) | {"message", "asctime", "taskName"}


def current_correlation_id() -> str | None:
    """Return the correlation id bound in the current context, if any."""
    return _correlation_id.get()


@contextmanager
def correlation(correlation_id: str) -> Generator[None]:
    """Tag every record logged inside the block, including in tasks it starts."""
    token = _correlation_id.set(correlation_id)
    try:
        yield
    finally:
        _correlation_id.reset(token)


def maskable(secret: str) -> bool:
    """Whether ``mask_secrets`` masks ``secret``.

    A value that is part of the mask itself, the empty string included, is not:
    the mask already shows it, and masking it could never finish.
    """
    return secret not in REDACTED


def mask_secrets(text: str, secrets: Iterable[str]) -> str:
    """Return ``text`` with every occurrence of every secret replaced by ``REDACTED``.

    Overlapping and touching occurrences become one masked span: replacing one
    occurrence at a time leaves the tail of an overlapping one ("abab" in
    "ababab" leaves "ab"). Values ``maskable`` refuses are skipped.
    """
    kept = [secret for secret in secrets if maskable(secret)]
    # The mask next to leftover text can rebuild a secret ("xx*" with secret
    # "x*"), so masking repeats. REDACTED is one repeated character, so a kept
    # secret no longer than it holds another character and each pass masks a
    # character of the original text; a longer one shortens the text.
    while spans := _merged(heapq.merge(*(_occurrences(text, s) for s in kept))):
        gaps: list[str] = []
        kept_from = 0
        for start, stop in spans:
            gaps.append(text[kept_from:start])
            kept_from = stop
        gaps.append(text[kept_from:])
        text = REDACTED.join(gaps)
    return text


def _occurrences(text: str, secret: str) -> Iterator[tuple[int, int]]:
    start = text.find(secret)
    while start != -1:
        yield start, start + len(secret)
        start = text.find(secret, start + 1)


def _merged(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Join sorted spans that overlap or touch."""
    merged: list[tuple[int, int]] = []
    for start, stop in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    return merged


class Redactor:
    """Replace every registered secret value in a text with a fixed mask."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        self._secrets: set[str] = set()
        self.add(secrets)

    def add(self, secrets: Iterable[str]) -> None:
        """Register more secret values, skipping those ``maskable`` refuses.

        Each value is also registered as JSON spells it inside a string, since
        JSON logs escape a quote, a backslash or a control character in it.
        """
        for secret in secrets:
            spellings = {secret, json.dumps(secret, ensure_ascii=False)[1:-1]}
            self._secrets.update(s for s in spellings if maskable(s))

    def redact(self, text: str) -> str:
        """Return ``text`` with every registered secret masked."""
        return mask_secrets(text, self._secrets)


def _extra_fields(record: logging.LogRecord) -> dict[str, Any]:
    return {k: v for k, v in vars(record).items() if k not in _STANDARD_ATTRIBUTES}


class _RedactingFormatter(logging.Formatter):
    def __init__(self, redactor: Redactor) -> None:
        super().__init__()
        self._redactor = redactor

    @override
    def format(self, record: logging.LogRecord) -> str:
        return self._redactor.redact(self.render(record))

    def render(self, record: logging.LogRecord) -> str:
        """Return the record as text, before redaction."""
        raise NotImplementedError


class JsonFormatter(_RedactingFormatter):
    """Render each record as a single-line JSON object."""

    @override
    def render(self, record: logging.LogRecord) -> str:
        document: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "correlation_id": current_correlation_id(),
            **_extra_fields(record),
        }
        if record.exc_info:
            document["exc"] = self.formatException(record.exc_info)
        return json.dumps(document, default=str, ensure_ascii=False)


class ConsoleFormatter(_RedactingFormatter):
    """Render each record as one readable line, with the traceback after it."""

    TIME_FORMAT: ClassVar[str] = "%H:%M:%S"

    @override
    def render(self, record: logging.LogRecord) -> str:
        when = datetime.fromtimestamp(record.created).astimezone()
        parts = [
            when.strftime(self.TIME_FORMAT),
            f"{record.levelname:<7}",
            f"{record.name}:",
            record.getMessage(),
        ]
        if (correlation_id := current_correlation_id()) is not None:
            parts.append(f"[{correlation_id}]")
        parts.extend(f"{k}={v}" for k, v in _extra_fields(record).items())
        line = " ".join(parts)
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        return line


def secret_values(settings: Settings) -> list[str]:
    """Return the value of every secret setting and every provider key that is set.

    A provider key is any ``SYNTHIA_*_API_KEY`` (see :meth:`Settings.api_keys`),
    masked whether or not its provider is the one in use.
    """
    secrets = [
        value
        for value in (*vars(settings).values(), *settings.api_keys().values())
        if isinstance(value, SecretStr)
    ]
    return list(dict.fromkeys(s.get_secret_value() for s in secrets))


def configure_logging(settings: Settings, stream: TextIO | None = None) -> Redactor:
    """Install SYNTHIA's handler on the root logger, replacing an earlier one.

    Returns the redactor, so secrets obtained later (a token issued at run
    time) can be registered with it.
    """
    redactor = Redactor(secret_values(settings))
    formatter = (
        JsonFormatter(redactor)
        if settings.log_format is LogFormat.JSON
        else ConsoleFormatter(redactor)
    )
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.set_name(HANDLER_NAME)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    _remove_handler(root)
    root.addHandler(handler)
    root.setLevel(settings.log_level.value)
    return redactor


@contextmanager
def logging_to(settings: Settings, path: Path) -> Generator[Redactor]:
    """Send every record to the file at ``path`` while inside, then restore logging.

    For an interactive command, where a record written to the terminal would
    land in the middle of what the user is typing.
    """
    root = logging.getLogger()
    level = root.level
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as stream:
        try:
            yield configure_logging(settings, stream)
        finally:
            _remove_handler(root)
            root.setLevel(level)


def _remove_handler(root: logging.Logger) -> None:
    for existing in [h for h in root.handlers if h.get_name() == HANDLER_NAME]:
        root.removeHandler(existing)
