"""Writing a file so a reader sees the old content or the new, never half of it.

A file that more than one process reads and rewrites is also guarded by a
lock (:func:`held_lock`), so one process's rewrite never drops another's. A
settings file the person writes is read with a size cap
(:func:`read_config_text`).
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from stat import S_ISREG
from typing import TYPE_CHECKING, Final

from synthia.kernel.errors import ConfigError

if TYPE_CHECKING:
    from collections.abc import Generator

if sys.platform == "win32":
    READ_FLAGS: Final = os.O_RDONLY | os.O_BINARY
else:
    # A path swapped for a FIFO would block a plain open until a writer came.
    READ_FLAGS: Final = os.O_RDONLY | os.O_NONBLOCK

MAX_CONFIG_BYTES: Final = 64 * 1024
"""The most a settings file may hold: hundreds of tables of a few lines each."""
NETWORK_DRIVE_PREFIX: Final = "\\\\"
NT_PREFIX: Final = "\\??\\"


def on_network_drive(path: Path) -> bool:
    """Return whether ``path`` names a network share or a device, by spelling alone.

    Such a path starts with two backslashes or slashes: a share on another
    host, or a device. On Windows, opening or even stat-ing it first connects
    and signs in to that host, sending the user's credentials, and can stall
    for tens of seconds, so it is recognised without touching the file system.
    The NT form that starts with a backslash, two question marks and a
    backslash reaches shares too. A drive letter mapped to a share, or a link
    to one, is not seen by spelling.
    """
    return path.drive.startswith(NETWORK_DRIVE_PREFIX) or str(path).startswith(
        NT_PREFIX
    )


def read_config_text(path: Path, max_bytes: int = MAX_CONFIG_BYTES) -> str | None:
    """Return the text of a settings file the person writes; None if there is none.

    At most ``max_bytes`` + 1 bytes are read, so a huge file costs nothing to
    refuse. The byte order mark Windows Notepad writes is dropped, as TOML
    would reject it at line 1, column 1.

    Raises:
        ConfigError: If the file cannot be read, is larger than ``max_bytes``,
            or is not UTF-8 text.
    """
    try:
        with os.fdopen(os.open(path, READ_FLAGS), "rb") as file:
            # A device such as CON or a FIFO would block the read forever.
            if not S_ISREG(os.fstat(file.fileno()).st_mode):
                message = f"{path} is not a regular file"
                raise ConfigError(message)
            data = file.read(max_bytes + 1)
    except FileNotFoundError:
        return None
    except OSError as error:
        message = f"{path} could not be read: {error.strerror}"
        raise ConfigError(message) from None
    if len(data) > max_bytes:
        message = f"{path} is larger than {max_bytes:,} bytes, the most it may be"
        raise ConfigError(message)
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        message = f"{path} is not UTF-8 text; save it as UTF-8"
        raise ConfigError(message) from None


class LockError(OSError):
    """A lock could not be taken."""


@contextmanager
def held_lock(path: Path, *, timeout_s: float) -> Generator[None]:
    """Hold the lock ``path`` until the block ends, waiting up to ``timeout_s``.

    The lock is SQLite's write lock on the file ``path``: it shuts out every
    other holder, in this process or another, on Windows, Linux and macOS
    alike, and the operating system lets it go when its holder exits, even by
    a crash, so no stale lock is left. ``path`` and missing parent directories
    are made.

    Raises:
        LockError: If ``path`` cannot be made or opened as a lock, or another
            holder kept the lock for ``timeout_s``.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # SQLite opens a read-only file read-only, and its lock then shuts out
        # nobody; refusing such a file keeps the lock real.
        with path.open("ab"):
            pass
        connection = sqlite3.connect(path, timeout=timeout_s, isolation_level=None)
    except (OSError, sqlite3.Error) as error:
        message = f"cannot open the lock {path}: {error}"
        raise LockError(message) from None
    try:
        try:
            connection.execute("BEGIN IMMEDIATE")
        except sqlite3.Error as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                message = f"{path} stayed locked by another process for {timeout_s} s"
            else:
                message = f"cannot take the lock {path}: {error}"
            raise LockError(message) from None
        yield
    finally:
        connection.close()


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` as UTF-8 with the line endings given.

    The text goes to a temporary file in the same directory, which then
    replaces ``path`` in one step; a crash or a full disk leaves the old file
    whole. Missing parent directories are made.

    Raises:
        OSError: If the directory, the temporary file or the replace fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=path.name,
        suffix=".part",
        delete_on_close=False,
    ) as part:
        part.write(text)
        part.close()
        Path(part.name).replace(path)
