import pytest

from synthia.kernel.config import DEFAULT_LOCAL_MODEL
from synthia.models.catalogue import (
    DEFAULT_EMBEDDER,
    EMBEDDERS,
    ITEMS,
    LEXICONS,
    LLAMA_CPP_BUILD,
    MODELS,
    RERANKERS,
    RUNTIMES,
    SPEECH_MODELS,
    Backend,
    Download,
    Embedder,
    Model,
    Pooling,
    Reranker,
    Runtime,
    Target,
    find,
    recommended,
    target_of,
)

DIGEST = "0" * 64
ASSET_TARGET = {
    Target.WINDOWS_X64: "-bin-win-",
    Target.LINUX_X64: "-bin-ubuntu-",
    Target.MACOS_ARM64: "-bin-macos-arm64",
    Target.MACOS_X64: "-bin-macos-x64",
}


def test_every_name_in_the_catalogue_is_unique() -> None:
    ids = [item.id for item in ITEMS]
    # Each item downloads into a folder of its own, so a name is unique per item.
    per_item = [[d.name for d in r.archives] for r in RUNTIMES] + [
        [f.name for f in m.files] for m in (*MODELS, *EMBEDDERS, *RERANKERS)
    ]

    assert len(ids) == len(set(ids))
    assert all(len(names) == len(set(names)) for names in per_item)


@pytest.mark.parametrize("runtime", RUNTIMES, ids=lambda r: r.id)
def test_each_runtime_archive_is_the_build_it_claims(runtime: Runtime) -> None:
    main = runtime.archives[0]

    assert main.name.startswith(f"llama-{LLAMA_CPP_BUILD}-")
    assert ASSET_TARGET[runtime.target] in main.name
    for archive in runtime.archives:
        assert archive.url.endswith(
            f"/releases/download/{LLAMA_CPP_BUILD}/{archive.name}"
        )
    if runtime.backend in {Backend.VULKAN, Backend.CUDA}:
        assert f"-{runtime.backend}-" in main.name
    if runtime.backend == Backend.CUDA:
        assert runtime.archives[1].name.startswith("cudart-")


def test_model_files_come_from_the_pinned_revision() -> None:
    for model in (*MODELS, *EMBEDDERS, *RERANKERS):
        for file in model.files:
            assert file.url.startswith(
                f"https://huggingface.co/{model.repo}/resolve/{model.revision}/"
            )
    assert [e.model.url.rsplit("/", 2)[-2:] for e in EMBEDDERS] == [
        ["onnx", "model.onnx"],
        ["onnx", "model_qint8_avx512.onnx"],
    ]
    assert all(e.tokenizer.url.endswith("/tokenizer.json") for e in EMBEDDERS)


def test_speech_models_come_from_the_pinned_commit_and_install_by_name() -> None:
    for model in SPEECH_MODELS:
        assert model.model.url.startswith(
            f"https://raw.githubusercontent.com/{model.repo}/{model.revision}/"
        )
        assert find(model.id) is model
        assert model.files == (model.model,)
        assert model.size == model.model.size


def test_lexicons_come_from_the_pinned_commit_and_install_by_name() -> None:
    for lexicon in LEXICONS:
        assert lexicon.dictionary.url.startswith(
            f"https://raw.githubusercontent.com/{lexicon.repo}/{lexicon.revision}/"
        )
        assert find(lexicon.id) is lexicon
        assert lexicon.files == (lexicon.dictionary,)
        assert lexicon.size == lexicon.dictionary.size


def test_an_embedder_is_its_network_and_its_tokenizer() -> None:
    embedder = find("bge-small-en-v1.5")

    assert isinstance(embedder, Embedder)
    assert embedder.files == (embedder.model, embedder.tokenizer)
    assert embedder.size == 133_093_490 + 711_396
    assert (embedder.pooling, embedder.dimensions, embedder.max_tokens) == (
        Pooling.CLS,
        384,
        512,
    )
    assert find("all-minilm-l6-v2-int8").size == 23_026_053 + 466_247
    assert DEFAULT_EMBEDDER.id == "all-minilm-l6-v2-int8"


def test_the_rerankers_are_the_int8_and_fp32_files_of_one_model() -> None:
    int8, fp32 = (
        find(name) for name in ("ms-marco-minilm-l6-int8", "ms-marco-minilm-l6")
    )

    assert isinstance(int8, Reranker)
    assert isinstance(fp32, Reranker)
    assert int8.files == (int8.model, int8.tokenizer)
    assert (int8.size, fp32.size) == (23_200_716 + 711_396, 91_011_230 + 711_396)
    assert [r.model.url.rsplit("/", 2)[-2:] for r in RERANKERS] == [
        ["onnx", "model_qint8_avx512.onnx"],
        ["onnx", "model.onnx"],
    ]
    assert int8.tokenizer == fp32.tokenizer
    assert int8.tokenizer.sha256 == EMBEDDERS[0].tokenizer.sha256
    assert (int8.max_tokens, int8.licence) == (512, "apache-2.0")
    assert (int8.batch, fp32.batch) == (1, 16)


def test_this_laptops_download_is_the_recorded_total() -> None:
    builds = recommended(Target.WINDOWS_X64, nvidia=False)
    model = find(DEFAULT_LOCAL_MODEL)

    assert sum(b.size for b in builds) + model.size == 3_477_764_862


def test_the_default_stays_qwen_and_lfm3_is_the_smaller_choice() -> None:
    qwen, lfm3 = find(DEFAULT_LOCAL_MODEL), find("lfm3-omni-2b")

    assert isinstance(lfm3, Model)
    assert DEFAULT_LOCAL_MODEL == "qwen3.5-4b"
    assert lfm3.vision
    assert lfm3.size == 1_099_630_080 + 506_842_528 < qwen.size
    assert lfm3.licence == "lfm1.0"


@pytest.mark.parametrize(
    ("system", "machine", "target"),
    [
        ("Windows", "AMD64", Target.WINDOWS_X64),
        ("Linux", "x86_64", Target.LINUX_X64),
        ("Darwin", "arm64", Target.MACOS_ARM64),
        ("Darwin", "x86_64", Target.MACOS_X64),
        ("Linux", "aarch64", None),
        ("Windows", "ARM64", None),
        ("FreeBSD", "amd64", None),
        ("Linux", "riscv64", None),
    ],
)
def test_target_of_maps_the_platform_names(
    system: str, machine: str, target: Target | None
) -> None:
    assert target_of(system, machine) == target


@pytest.mark.parametrize(
    ("target", "nvidia", "backends"),
    [
        (Target.WINDOWS_X64, False, (Backend.VULKAN, Backend.CPU)),
        (Target.WINDOWS_X64, True, (Backend.CUDA, Backend.CPU)),
        (Target.LINUX_X64, False, (Backend.VULKAN, Backend.CPU)),
        (Target.LINUX_X64, True, (Backend.CUDA, Backend.CPU)),
        (Target.MACOS_ARM64, False, (Backend.METAL,)),
        (Target.MACOS_X64, True, (Backend.CPU,)),
    ],
)
def test_recommended_puts_the_accelerator_first_and_keeps_the_cpu_floor(
    target: Target, nvidia: bool, backends: tuple[Backend, ...]
) -> None:
    builds = recommended(target, nvidia=nvidia)

    assert tuple(b.backend for b in builds) == backends
    assert all(b.target == target for b in builds)


def test_find_returns_runtimes_and_models_and_refuses_unknown_names() -> None:
    assert find(DEFAULT_LOCAL_MODEL).id == DEFAULT_LOCAL_MODEL
    assert find(RUNTIMES[0].id) is RUNTIMES[0]
    assert find(RERANKERS[0].id) is RERANKERS[0]
    with pytest.raises(KeyError, match="gpt-5"):
        find("gpt-5")


def test_a_model_without_a_projector_cannot_see() -> None:
    weights = Download("w.gguf", "https://example.test/w.gguf", 10, DIGEST)
    model = Model("m", "r", "abc", "mit", weights)

    assert model.files == (weights,)
    assert model.size == 10
    assert not model.vision
    assert MODELS[0].vision


@pytest.mark.parametrize(
    ("name", "size", "digest", "problem"),
    [
        ("../evil", 1, DIGEST, "not a plain file name"),
        ("dir/file", 1, DIGEST, "not a plain file name"),
        ("dir\\file", 1, DIGEST, "not a plain file name"),
        ("", 1, DIGEST, "not a plain file name"),
        ("f", 0, DIGEST, "size must be positive"),
        ("f", 1, "A" * 64, "not a SHA-256 digest"),
        ("f", 1, "0" * 63, "not a SHA-256 digest"),
    ],
)
def test_a_download_refuses_what_could_not_be_safe(
    name: str, size: int, digest: str, problem: str
) -> None:
    with pytest.raises(ValueError, match=problem):
        Download(name, "https://example.test/f", size, digest)
