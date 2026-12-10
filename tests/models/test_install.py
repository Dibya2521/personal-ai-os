import re
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from synthia.models.catalogue import Download, Item
from synthia.models.download import part_path, stamp_path
from synthia.models.install import (
    BYTES_PER_GB,
    COMPLETE_MARKER,
    DiskBudgetError,
    Installer,
    free_bytes,
    size_text,
)
from tests.models.fakes import (
    BOMB,
    CPU,
    CUDA,
    EMBEDDER,
    MODEL,
    NETWORK,
    PROJECTOR,
    VOCABULARY,
    WEIGHTS,
    Files,
)

PLENTY = 100 * BYTES_PER_GB


class Bound:
    """An installer with the client it fetches through."""

    def __init__(self, installer: Installer, files: Files) -> None:
        self.of = installer
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(files))

    async def install(
        self,
        item: Item,
        on_progress: Callable[[Download, int], None] | None = None,
    ) -> Path:
        if on_progress is None:
            return await self.of.install(self.client, item)
        return await self.of.install(self.client, item, on_progress)


def installer(
    home: Path, files: Files, budget: int = PLENTY, free: int = PLENTY
) -> Bound:
    return Bound(Installer(home, budget, lambda _: free), files)


def stamps(path: Path, files: Iterable[Download]) -> int:
    return sum(stamp_path(f, path).stat().st_size for f in files)


async def test_a_model_installs_every_file_and_reports_progress(
    tmp_path: Path,
) -> None:
    files = Files()
    seen: dict[str, int] = {}
    models = installer(tmp_path, files)

    path = await models.install(
        MODEL, lambda f, n: seen.__setitem__(f.name, seen.get(f.name, 0) + n)
    )

    assert path == tmp_path / "models" / "tiny"
    assert (path / "m.gguf").read_bytes() == WEIGHTS
    assert models.of.installed(MODEL)
    assert models.of.to_download(MODEL) == 0
    assert seen == {"m.gguf": len(WEIGHTS), "mmproj.gguf": len(PROJECTOR)}


async def test_an_embedding_model_installs_beside_the_chat_models(
    tmp_path: Path,
) -> None:
    models = installer(tmp_path, Files())

    path = await models.install(EMBEDDER)

    assert path == tmp_path / "models" / "tiny-embedder"
    assert (path / "e.onnx").read_bytes() == NETWORK
    assert (path / "tokenizer.json").read_bytes() == VOCABULARY
    assert models.of.installed(EMBEDDER)
    stamped = stamps(path, EMBEDDER.files)
    assert models.of.remove(EMBEDDER) == len(NETWORK) + len(VOCABULARY) + stamped
    assert not models.of.installed(EMBEDDER)


async def test_a_runtime_is_unpacked_marked_and_its_archives_removed(
    tmp_path: Path,
) -> None:
    models = installer(tmp_path, Files())

    path = await models.install(CUDA)

    assert sorted(p.name for p in path.iterdir()) == [
        COMPLETE_MARKER,
        "cudart64_12.dll",
        "llama-server.exe",
    ]
    assert (path / COMPLETE_MARKER).read_text(encoding="utf-8") == f"{CUDA.build}\n"
    assert not (tmp_path / "downloads" / CUDA.id).exists()
    assert models.of.installed(CUDA)
    assert not models.of.installed(CPU)


async def test_installing_again_fetches_nothing(tmp_path: Path) -> None:
    files = Files()
    models = installer(tmp_path, files)
    await models.install(CPU)
    await models.install(MODEL)
    fetched = len(files.requests)

    await models.install(CPU)
    await models.install(MODEL)

    assert len(files.requests) == fetched == 3


async def test_over_the_budget_is_refused_before_any_byte(tmp_path: Path) -> None:
    files = Files()
    models = installer(tmp_path, files, budget=len(WEIGHTS))

    with pytest.raises(DiskBudgetError, match="raise SYNTHIA_DISK_BUDGET_GB"):
        await models.install(MODEL)
    assert files.requests == []
    assert models.of.used_bytes() == 0


async def test_a_nearly_full_disk_is_refused(tmp_path: Path) -> None:
    models = installer(tmp_path, Files(), free=BYTES_PER_GB + len(WEIGHTS))

    with pytest.raises(DiskBudgetError, match=r"under 1\.00 GB free"):
        await models.install(MODEL)


async def test_an_archive_too_big_once_unpacked_is_kept_but_not_unpacked(
    tmp_path: Path,
) -> None:
    models = installer(tmp_path, Files(), budget=512 * 1024)

    with pytest.raises(DiskBudgetError, match=rf"installing {re.escape(BOMB.id)}"):
        await models.install(BOMB)
    assert not models.of.path_of(BOMB).exists()
    assert (tmp_path / "downloads" / BOMB.id / "bomb.zip").is_file()
    assert models.of.to_download(BOMB) == 0


async def test_a_part_file_counts_as_fetched_and_as_used(tmp_path: Path) -> None:
    directory = tmp_path / "models" / "tiny"
    directory.mkdir(parents=True)
    part_path(MODEL.weights, directory).write_bytes(WEIGHTS[:1000])
    models = installer(tmp_path, Files())

    assert models.of.to_download(MODEL) == MODEL.size - 1000
    assert models.of.used_bytes() == 1000
    assert not models.of.installed(MODEL)


async def test_a_wrong_file_of_the_right_size_is_not_installed(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "models" / "tiny"
    directory.mkdir(parents=True)
    for file in MODEL.files:
        (directory / file.name).write_bytes(b"X" * file.size)
    files = Files()
    models = installer(tmp_path, files)

    assert not models.of.installed(MODEL)
    assert models.of.to_download(MODEL) == MODEL.size
    await models.install(MODEL)

    assert len(files.requests) == len(MODEL.files)
    assert (directory / MODEL.weights.name).read_bytes() == WEIGHTS
    assert models.of.installed(MODEL)


async def test_remove_deletes_everything_and_reports_the_bytes(
    tmp_path: Path,
) -> None:
    models = installer(tmp_path, Files())
    await models.install(MODEL)
    await models.install(CPU)
    (tmp_path / "downloads" / CPU.id).mkdir(parents=True)
    (tmp_path / "downloads" / CPU.id / "cpu.zip.part").write_bytes(b"12345")

    stamped = stamps(models.of.path_of(MODEL), MODEL.files)
    assert models.of.remove(MODEL) == MODEL.size + stamped
    left = models.of.used_bytes()

    assert left > 5
    assert models.of.remove(CPU) == left
    assert models.of.used_bytes() == 0
    assert models.of.remove(MODEL) == 0


def test_free_bytes_measures_the_nearest_existing_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    measured: list[Path] = []

    def disk_usage(path: Path) -> SimpleNamespace:
        measured.append(path)
        return SimpleNamespace(free=42)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)

    assert free_bytes(tmp_path / "not" / "yet") == 42
    assert free_bytes(tmp_path) == 42
    assert measured == [tmp_path, tmp_path]


def test_sizes_are_binary_like_the_doctor_and_small_ones_in_megabytes() -> None:
    assert size_text(3 * BYTES_PER_GB // 2) == "1.50 GB"
    assert size_text(BYTES_PER_GB) == "1.00 GB"
    assert size_text(18_558_075) == "17.7 MB"
