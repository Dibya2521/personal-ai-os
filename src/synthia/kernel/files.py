"""Writing a file so a reader sees the old content or the new, never half of it.

A file that more than one process reads and rewrites is also guarded by a
lock (:func:`held_lock`), so one process's rewrite never drops another's.
"""

from __future__ import annotations

import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Generator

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
