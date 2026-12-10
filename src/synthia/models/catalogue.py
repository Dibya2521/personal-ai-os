"""Every file SYNTHIA can install, pinned to an exact size and SHA-256.

A download is trusted only if it matches the digest recorded here, so the digest
must come from somewhere other than the download itself: the GitHub release API
for llama.cpp, the Hugging Face tree API for the model, and for a file kept in a
GitHub repository, its git blob id in the repository's tree, matched by the
bytes before they were hashed. Model files are fetched
from a pinned revision, because a branch such as ``main`` can move under a
recorded hash.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

LLAMA_CPP_BUILD: Final = "b13132"
_RELEASES: Final = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_BUILD}"
)
_SHA256 = re.compile(r"[0-9a-f]{64}")


class Target(StrEnum):
    """An operating system and processor a llama.cpp build is made for."""

    WINDOWS_X64 = "windows-x64"
    LINUX_X64 = "linux-x64"
    MACOS_ARM64 = "macos-arm64"
    MACOS_X64 = "macos-x64"


class Backend(StrEnum):
    """What a llama.cpp build runs the model on."""

    CPU = "cpu"
    VULKAN = "vulkan"
    CUDA = "cuda"
    METAL = "metal"


@dataclass(frozen=True, slots=True)
class Download:
    """One file to fetch, and what it must be once fetched.

    Raises:
        ValueError: If the name is not a plain file name, the size is not
            positive or the digest is not 64 lower-case hex digits.
    """

    name: str
    url: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        if not self.name or "/" in self.name or "\\" in self.name or ".." in self.name:
            message = f"not a plain file name: {self.name!r}"
            raise ValueError(message)
        if self.size <= 0:
            message = f"{self.name}: size must be positive"
            raise ValueError(message)
        if not _SHA256.fullmatch(self.sha256):
            message = f"{self.name}: not a SHA-256 digest: {self.sha256!r}"
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class Runtime:
    """A llama.cpp build: its archive, plus the CUDA runtime a CUDA build needs."""

    target: Target
    backend: Backend
    archives: tuple[Download, ...]
    build: str = LLAMA_CPP_BUILD

    @property
    def id(self) -> str:
        """Name used on the command line and as the install directory."""
        return f"llama.cpp-{self.build}-{self.target}-{self.backend}"

    @property
    def size(self) -> int:
        """Bytes to download."""
        return sum(archive.size for archive in self.archives)


@dataclass(frozen=True, slots=True)
class Model:
    """A model's weights, and the projector that lets it see images, if any."""

    id: str
    repo: str
    revision: str
    licence: str
    weights: Download
    projector: Download | None = None

    @property
    def files(self) -> tuple[Download, ...]:
        """Every file of the model, weights first."""
        return (
            (self.weights,)
            if self.projector is None
            else (self.weights, self.projector)
        )

    @property
    def size(self) -> int:
        """Bytes to download."""
        return sum(file.size for file in self.files)

    @property
    def vision(self) -> bool:
        """Whether the model can take images."""
        return self.projector is not None


class Pooling(StrEnum):
    """How an embedding model's per-token outputs become one vector."""

    CLS = "cls"
    MEAN = "mean"


@dataclass(frozen=True, slots=True)
class Embedder:
    """A sentence embedding model: an ONNX file and its WordPiece tokenizer.

    ``batch`` is how many texts may run through the network together. A model
    quantised to int8 as it runs takes each layer's scale from the whole
    batch, padding included, so its vector for a text changes with the texts
    beside it; such a model runs one text at a time.
    """

    id: str
    repo: str
    revision: str
    licence: str
    model: Download
    tokenizer: Download
    pooling: Pooling
    dimensions: int
    max_tokens: int
    batch: int

    @property
    def files(self) -> tuple[Download, ...]:
        """Every file of the model, the network first."""
        return (self.model, self.tokenizer)

    @property
    def size(self) -> int:
        """Bytes to download."""
        return sum(file.size for file in self.files)


@dataclass(frozen=True, slots=True)
class Reranker:
    """A cross-encoder: an ONNX file that scores a question and a passage read together.

    It reads ``[CLS] question [SEP] passage [SEP]`` through its WordPiece
    tokenizer and returns one number per pair, higher for a passage that
    answers the question better. ``batch`` is how many pairs run through the
    network together, 1 where the score of a pair changes with its batch.
    """

    id: str
    repo: str
    revision: str
    licence: str
    model: Download
    tokenizer: Download
    max_tokens: int
    batch: int

    @property
    def files(self) -> tuple[Download, ...]:
        """Every file of the model, the network first."""
        return (self.model, self.tokenizer)

    @property
    def size(self) -> int:
        """Bytes to download."""
        return sum(file.size for file in self.files)


@dataclass(frozen=True, slots=True)
class SpeechModel:
    """An ONNX network of SYNTHIA's voice: one file, run by ``synthia.voice``."""

    id: str
    repo: str
    revision: str
    licence: str
    model: Download

    @property
    def files(self) -> tuple[Download, ...]:
        """Every file of the model."""
        return (self.model,)

    @property
    def size(self) -> int:
        """Bytes to download."""
        return self.model.size


@dataclass(frozen=True, slots=True)
class Lexicon:
    """A pronouncing dictionary of SYNTHIA's voice, read by ``synthia.voice``."""

    id: str
    repo: str
    revision: str
    licence: str
    dictionary: Download

    @property
    def files(self) -> tuple[Download, ...]:
        """Every file of the dictionary."""
        return (self.dictionary,)

    @property
    def size(self) -> int:
        """Bytes to download."""
        return self.dictionary.size


type Item = Runtime | Model | Embedder | Reranker | SpeechModel | Lexicon
"""Anything ``synthia models`` can install."""


def _release(name: str, size: int, sha256: str) -> Download:
    return Download(name, f"{_RELEASES}/{name}", size, sha256)


def _hugging_face(  # noqa: PLR0913
    repo: str,
    revision: str,
    name: str,
    size: int,
    sha256: str,
    *,
    path: str | None = None,
) -> Download:
    """Return a file of ``repo`` at ``revision``, saved as ``name``.

    ``path`` is where it sits in the repository, when not at the top as ``name``.
    """
    where = path or name
    return Download(
        name, f"https://huggingface.co/{repo}/resolve/{revision}/{where}", size, sha256
    )


# From GET https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13132.
RUNTIMES: Final = (
    Runtime(
        Target.WINDOWS_X64,
        Backend.CPU,
        (
            _release(
                "llama-b13132-bin-win-cpu-x64.zip",
                25_646_806,
                # pragma: allowlist nextline secret
                "a6e7c6fc3473e09dd2af53cb6a1ee5db97278afa27e8e423d88098e698819938",
            ),
        ),
    ),
    Runtime(
        Target.WINDOWS_X64,
        Backend.VULKAN,
        (
            _release(
                "llama-b13132-bin-win-vulkan-x64.zip",
                38_756_552,
                # pragma: allowlist nextline secret
                "19059082b3e4d7bc300a0283c15238fb0e3050d366195a4d1248df429b3c33fa",
            ),
        ),
    ),
    Runtime(
        Target.WINDOWS_X64,
        Backend.CUDA,
        (
            _release(
                "llama-b13132-bin-win-cuda-12.4-x64.zip",
                377_353_485,
                # pragma: allowlist nextline secret
                "5f65acd7c7f9c00be902b79d7fc40d405203c2bd3447672f331f5b237d99aeb9",
            ),
            _release(
                "cudart-llama-bin-win-cuda-12.4-x64.zip",
                391_443_627,
                # pragma: allowlist nextline secret
                "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
            ),
        ),
    ),
    Runtime(
        Target.LINUX_X64,
        Backend.CPU,
        (
            _release(
                "llama-b13132-bin-ubuntu-x64.tar.gz",
                23_861_853,
                # pragma: allowlist nextline secret
                "881768c96a88784bfd9e90e68855612ab3929a03c2e58c80b5492fa396588529",
            ),
        ),
    ),
    Runtime(
        Target.LINUX_X64,
        Backend.VULKAN,
        (
            _release(
                "llama-b13132-bin-ubuntu-vulkan-x64.tar.gz",
                36_699_547,
                # pragma: allowlist nextline secret
                "96e875d4870a1d0607132b4447a19ef01ea1551f51c25515e97ff4fbf6ad5b2f",
            ),
        ),
    ),
    Runtime(
        Target.LINUX_X64,
        Backend.CUDA,
        (
            _release(
                "llama-b13132-bin-ubuntu-cuda-12.8-x64.tar.gz",
                230_758_890,
                # pragma: allowlist nextline secret
                "bacf304de36f0c606f18c9d68a211365c3c9f238f2ff157c1c8adaf57e27a330",
            ),
            _release(
                "cudart-llama-b13132-bin-ubuntu-cuda-12.8-x64.tar.gz",
                594_379_619,
                # pragma: allowlist nextline secret
                "1bc9525a3df676369a8ab0dfd1e5978002f27b2da272af70e2fc0259f19f90cc",
            ),
        ),
    ),
    Runtime(
        Target.MACOS_ARM64,
        Backend.METAL,
        (
            _release(
                "llama-b13132-bin-macos-arm64.tar.gz",
                17_266_103,
                # pragma: allowlist nextline secret
                "32af61fb235f2cced4a291977c425926884e6f2dc59bdd72017fa8285cabe7db",
            ),
        ),
    ),
    Runtime(
        Target.MACOS_X64,
        Backend.CPU,
        (
            _release(
                "llama-b13132-bin-macos-x64.tar.gz",
                12_840_545,
                # pragma: allowlist nextline secret
                "74bfdbd08e8443ed6773c5027c9b2b9b71a5c557da68e95fffae665fa7d7cc34",
            ),
        ),
    ),
)

_QWEN_REPO: Final = "unsloth/Qwen3.5-4B-GGUF"
_QWEN_REVISION: Final = (
    # pragma: allowlist nextline secret
    "e87f176479d0855a907a41277aca2f8ee7a09523"
)
_LFM3_REPO: Final = "LiquidAI/LFM3-Omni-2B-GGUF"
_LFM3_REVISION: Final = (
    # pragma: allowlist nextline secret
    "d508b88f08a5b4286f2d2805a6a8d69a0ff44c72"
)

# From GET https://huggingface.co/api/models/<repo> and its tree.
MODELS: Final = (
    Model(
        "qwen3.5-4b",
        _QWEN_REPO,
        _QWEN_REVISION,
        "apache-2.0",
        _hugging_face(
            _QWEN_REPO,
            _QWEN_REVISION,
            "Qwen3.5-4B-Q4_K_M.gguf",
            2_740_937_888,
            # pragma: allowlist nextline secret
            "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
        ),
        _hugging_face(
            _QWEN_REPO,
            _QWEN_REVISION,
            "mmproj-F16.gguf",
            672_423_616,
            # pragma: allowlist nextline secret
            "cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864",
        ),
    ),
    # Opt-in: 2.3 to 2.9 times Qwen's tokens per second in 2 GB less memory,
    # but 3 of 8 arithmetic questions right to Qwen's 7. Its licence is not OSI.
    Model(
        "lfm3-omni-2b",
        _LFM3_REPO,
        _LFM3_REVISION,
        "lfm1.0",
        _hugging_face(
            _LFM3_REPO,
            _LFM3_REVISION,
            "LFM3-Omni-2B-Q4_K_M.gguf",
            1_099_630_080,
            # pragma: allowlist nextline secret
            "9f8d30e9d4fd7a9349d586e077988229b3ca0a0e4ad730897563d1eccc9893e2",
        ),
        _hugging_face(
            _LFM3_REPO,
            _LFM3_REVISION,
            "mmproj-LFM3-Omni-2B-Q8_0.gguf",
            506_842_528,
            # pragma: allowlist nextline secret
            "8a25f9d1931244429de404fccacfb7fb933970a36aa5688d2f5069f29c6b27b1",
        ),
    ),
)

_BGE_REPO: Final = "BAAI/bge-small-en-v1.5"
_BGE_REVISION: Final = (
    # pragma: allowlist nextline secret
    "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
)
_MINILM_REPO: Final = "sentence-transformers/all-MiniLM-L6-v2"
_MINILM_REVISION: Final = (
    # pragma: allowlist nextline secret
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)

# From GET https://huggingface.co/api/models/<repo>/tree/<revision>. The ONNX
# files are in Git LFS, whose id is their SHA-256; tokenizer.json is a plain git
# file, so its SHA-256 was taken from a copy whose git blob id matched the tree.
EMBEDDERS: Final = (
    Embedder(
        "bge-small-en-v1.5",
        _BGE_REPO,
        _BGE_REVISION,
        "mit",
        _hugging_face(
            _BGE_REPO,
            _BGE_REVISION,
            "model.onnx",
            133_093_490,
            # pragma: allowlist nextline secret
            "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
            path="onnx/model.onnx",
        ),
        _hugging_face(
            _BGE_REPO,
            _BGE_REVISION,
            "tokenizer.json",
            711_396,
            # pragma: allowlist nextline secret
            "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        ),
        Pooling.CLS,
        dimensions=384,
        max_tokens=512,
        batch=16,
    ),
    Embedder(
        "all-minilm-l6-v2-int8",
        _MINILM_REPO,
        _MINILM_REVISION,
        "apache-2.0",
        _hugging_face(
            _MINILM_REPO,
            _MINILM_REVISION,
            "model.onnx",
            23_026_053,
            # pragma: allowlist nextline secret
            "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474",
            path="onnx/model_qint8_avx512.onnx",
        ),
        _hugging_face(
            _MINILM_REPO,
            _MINILM_REVISION,
            "tokenizer.json",
            466_247,
            # pragma: allowlist nextline secret
            "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        ),
        Pooling.MEAN,
        dimensions=384,
        # sentence-transformers trains and runs it with at most 256 tokens.
        max_tokens=256,
        # Batched, a text's vector moved by up to 0.028 with its neighbours.
        batch=1,
    ),
)
# Measured on benchmarks/data/recall_set.json: bge-small's recall at 1 (0.625),
# more at 5 (0.925 against 0.875), about half its time to embed a turn even one
# text at a time against bge's sixteen, a sixth of its size.
DEFAULT_EMBEDDER: Final = EMBEDDERS[1]

_MS_MARCO_REPO: Final = "cross-encoder/ms-marco-MiniLM-L6-v2"
_MS_MARCO_REVISION: Final = (
    # pragma: allowlist nextline secret
    "233902d25c440f23af6f7d6e94d2946bac0bee0a"
)
# The same file, byte for byte, as bge-small's: BERT's uncased vocabulary of
# 30,522 pieces. Its git blob id matched the tree before it was hashed.
_MS_MARCO_TOKENIZER: Final = _hugging_face(
    _MS_MARCO_REPO,
    _MS_MARCO_REVISION,
    "tokenizer.json",
    711_396,
    # pragma: allowlist nextline secret
    "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
)
# Trained on MS MARCO passage ranking (questions from Bing, web passages),
# BERT with 6 layers and 512 positions; one output, the pair's relevance.
RERANKERS: Final = (
    Reranker(
        "ms-marco-minilm-l6-int8",
        _MS_MARCO_REPO,
        _MS_MARCO_REVISION,
        "apache-2.0",
        _hugging_face(
            _MS_MARCO_REPO,
            _MS_MARCO_REVISION,
            "model.onnx",
            23_200_716,
            # pragma: allowlist nextline secret
            "3573b6b9593cb2f75987a31815d409ca3dd8808629118fd20451bb1a5d90cec7",
            path="onnx/model_qint8_avx512.onnx",
        ),
        _MS_MARCO_TOKENIZER,
        max_tokens=512,
        # Batched, a pair's score moved by up to 0.24 and the order changed.
        batch=1,
    ),
    Reranker(
        "ms-marco-minilm-l6",
        _MS_MARCO_REPO,
        _MS_MARCO_REVISION,
        "apache-2.0",
        _hugging_face(
            _MS_MARCO_REPO,
            _MS_MARCO_REVISION,
            "model.onnx",
            91_011_230,
            # pragma: allowlist nextline secret
            "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
            path="onnx/model.onnx",
        ),
        _MS_MARCO_TOKENIZER,
        max_tokens=512,
        batch=16,
    ),
)
_SILERO_REPO: Final = "snakers4/silero-vad"
_SILERO_REVISION: Final = (
    # pragma: allowlist nextline secret
    "5cd7945676eb32225748052e2e6a0580e4686a08"
)
# Silero VAD at its v6.2.3 tag: speech probability per 32 ms frame at 16 kHz.
# Hashed after its bytes matched the git blob id GitHub's tree gives.
SILERO_VAD: Final = SpeechModel(
    "silero-vad",
    _SILERO_REPO,
    _SILERO_REVISION,
    "mit",
    Download(
        "silero_vad.onnx",
        f"https://raw.githubusercontent.com/{_SILERO_REPO}/{_SILERO_REVISION}"
        "/src/silero_vad/data/silero_vad.onnx",
        2_327_524,
        # pragma: allowlist nextline secret
        "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
    ),
)
SPEECH_MODELS: Final = (SILERO_VAD,)
_CMUDICT_REPO: Final = "cmusphinx/cmudict"
_CMUDICT_REVISION: Final = (
    # pragma: allowlist nextline secret
    "74790861f652b15e4ac49015a90074ad62a27690"
)
# The CMU Pronouncing Dictionary: English words in ARPAbet, a stress digit on
# every vowel. Hashed after its bytes matched the git blob id GitHub's tree gives.
CMUDICT: Final = Lexicon(
    "cmudict",
    _CMUDICT_REPO,
    _CMUDICT_REVISION,
    "bsd-2-clause",
    Download(
        "cmudict.dict",
        f"https://raw.githubusercontent.com/{_CMUDICT_REPO}/{_CMUDICT_REVISION}"
        "/cmudict.dict",
        3_618_488,
        # pragma: allowlist nextline secret
        "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22",
    ),
)
LEXICONS: Final = (CMUDICT,)
ITEMS: Final[tuple[Item, ...]] = (
    *RUNTIMES,
    *MODELS,
    *EMBEDDERS,
    *RERANKERS,
    *SPEECH_MODELS,
    *LEXICONS,
)
"""Everything the catalogue holds, in the order ``synthia models list`` shows it."""
_SYSTEMS: Final = {"windows": "windows", "linux": "linux", "darwin": "macos"}
_MACHINES: Final = {
    "amd64": "x64",
    "x86_64": "x64",
    "arm64": "arm64",
    "aarch64": "arm64",
}


def target_of(system: str, machine: str) -> Target | None:
    """Return the build target for ``platform.system()`` and ``platform.machine()``.

    ``None`` means no build is catalogued for this machine, so SYNTHIA cannot
    answer offline there.
    """
    os_name = _SYSTEMS.get(system.lower())
    cpu = _MACHINES.get(machine.lower())
    if os_name is None or cpu is None:
        return None
    try:
        return Target(f"{os_name}-{cpu}")
    except ValueError:
        return None


def recommended(target: Target, *, nvidia: bool) -> tuple[Runtime, ...]:
    """Return the builds to install on ``target``: the fastest likely, then the floor.

    The CPU build is always included as the floor to fall back to. On an Apple
    Silicon Mac the one build runs on Metal or the CPU.
    """
    builds = {r.backend: r for r in RUNTIMES if r.target == target}
    accelerator = Backend.CUDA if nvidia else Backend.VULKAN
    order = (Backend.METAL, accelerator, Backend.CPU)
    return tuple(builds[b] for b in order if b in builds)


def find(name: str) -> Item:
    """Return the catalogued item called ``name``.

    Raises:
        KeyError: If nothing in the catalogue has that name.
    """
    for item in ITEMS:
        if item.id == name:
            return item
    raise KeyError(name)
