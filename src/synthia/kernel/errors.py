"""The error hierarchy, and how a file's validation problems may be shown.

Every error SYNTHIA raises on purpose derives from :class:`SynthiaError`, so a
caller can separate a known failure, whose message is safe to show a user, from a
defect, which is logged with its traceback and shown only as a generic message.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    import tomllib
    from collections.abc import Callable

    from pydantic import ValidationError

SHOWN_NAME: Final = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
HIDDEN_NAME: Final = "<a name longer than 32 characters or with other characters>"
_PYDANTIC_VALUE_ERROR: Final = "Value error, "
_TOML_POSITION: Final = re.compile(
    r"\((?P<where>at line \d+, column \d+|at end of document)\)$"
)

type Location = tuple[int | str, ...]


class SynthiaError(Exception):
    """Base class for every error SYNTHIA raises on purpose."""


class ConfigError(SynthiaError):
    """The configuration could not be loaded or is invalid."""


def shown(name: int | str) -> str:
    """Return a name from a file as it may be shown, a key pasted there never."""
    text = str(name)
    return text if SHOWN_NAME.fullmatch(text) else HIDDEN_NAME


def toml_problem(error: tomllib.TOMLDecodeError) -> str:
    """Return ``not valid TOML at line 3, column 5``: where, never what is there.

    tomllib's own text can quote a table name, such as a key declared twice.
    """
    found = _TOML_POSITION.search(str(error))
    return "not valid TOML" if found is None else f"not valid TOML {found['where']}"


def plain_problem(loc: Location, message: str) -> str:
    """Return ``servers.notes.command: message``, each name through :func:`shown`."""
    return f"{'.'.join(map(shown, loc)) or 'file'}: {message}"


def file_problems(
    error: ValidationError, describe: Callable[[Location, str], str] = plain_problem
) -> str:
    """Return every problem in ``error`` as ``where: what``, joined by ``; ``.

    A value from the file is never part of it: the person may have pasted a
    key into any field, or into a table name.
    """
    return "; ".join(
        describe(e["loc"], e["msg"].removeprefix(_PYDANTIC_VALUE_ERROR))
        for e in error.errors(include_input=False, include_url=False)
    )
