import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from synthia.kernel.errors import ConfigError
from synthia.kernel.files import (
    LockError,
    held_lock,
    read_config_text,
    write_text_atomic,
)

SHORT_WAIT_S = 0.05
CHILD_START_S = 60.0
HOLD_IN_CHILD = """
import sys, time
from pathlib import Path
from synthia.kernel.files import held_lock
with held_lock(Path(sys.argv[1]), timeout_s=5):
    print("held", flush=True)
    time.sleep(600)
"""


def test_a_held_lock_shuts_out_a_second_holder_until_let_go(tmp_path: Path) -> None:
    lock = tmp_path / "a" / "file.lock"

    with (
        held_lock(lock, timeout_s=SHORT_WAIT_S),
        pytest.raises(LockError, match="stayed locked by another process"),
        held_lock(lock, timeout_s=SHORT_WAIT_S),
    ):
        pass
    with held_lock(lock, timeout_s=SHORT_WAIT_S):
        pass


def test_a_lock_held_by_another_process_is_let_go_when_it_is_killed(
    tmp_path: Path,
) -> None:
    lock = tmp_path / "file.lock"
    child = subprocess.Popen(  # noqa: S603 - this interpreter, fixed code
        [sys.executable, "-c", HOLD_IN_CHILD, str(lock)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline() == "held\n"
        with (
            pytest.raises(LockError, match="stayed locked"),
            held_lock(lock, timeout_s=SHORT_WAIT_S),
        ):
            pass
    finally:
        child.kill()
        child.communicate(timeout=CHILD_START_S)

    with held_lock(lock, timeout_s=SHORT_WAIT_S):
        pass


def test_a_lock_that_cannot_be_made_is_refused(tmp_path: Path) -> None:
    (tmp_path / "a").write_text("a file, not a folder", encoding="utf-8")

    with (
        pytest.raises(LockError, match="cannot open the lock"),
        held_lock(tmp_path / "a" / "file.lock", timeout_s=SHORT_WAIT_S),
    ):
        pass


@pytest.mark.skipif(
    os.name != "nt" and os.geteuid() == 0, reason="root writes read-only files"
)
def test_a_read_only_lock_file_is_refused(tmp_path: Path) -> None:
    lock = tmp_path / "file.lock"
    with held_lock(lock, timeout_s=SHORT_WAIT_S):
        pass
    lock.chmod(stat.S_IREAD)
    try:
        with (
            pytest.raises(LockError, match="cannot open the lock"),
            held_lock(lock, timeout_s=SHORT_WAIT_S),
        ):
            pass
    finally:
        lock.chmod(stat.S_IREAD | stat.S_IWRITE)


def test_a_lock_file_holding_other_data_is_refused(tmp_path: Path) -> None:
    lock = tmp_path / "file.lock"
    lock.write_bytes(b"not a lock " * 100)

    with (
        pytest.raises(LockError, match="cannot take the lock"),
        held_lock(lock, timeout_s=SHORT_WAIT_S),
    ):
        pass


def test_a_new_file_and_its_directories_are_made(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "file.json"

    write_text_atomic(target, "one\ntwo\n")

    assert target.read_bytes() == b"one\ntwo\n"
    assert [p.name for p in target.parent.iterdir()] == ["file.json"]


def test_a_failed_replace_leaves_the_old_file_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "file.json"
    target.write_text("old", encoding="utf-8")

    def refuse(_self: Path, _target: Path) -> Path:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "replace", refuse)

    with pytest.raises(PermissionError):
        write_text_atomic(target, "new")

    assert target.read_text(encoding="utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["file.json"]


def test_a_device_in_place_of_a_settings_file_is_refused_unread() -> None:
    # CON or a FIFO would block the read for good; the null device answers at
    # once, so a reader that skipped the check would return "" instead.
    device = Path("NUL" if sys.platform == "win32" else "/dev/null")

    with pytest.raises(ConfigError, match="is not a regular file"):
        read_config_text(device)
