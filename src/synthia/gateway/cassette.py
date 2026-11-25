"""Record HTTP exchanges once, replay them forever.

Tests and evaluations must not spend the remote request budget or depend on the
network, yet they should exercise real provider responses. A cassette is an
``httpx`` transport that, when recording, forwards each request to a real
transport and writes the exchange to a JSON file, and, when replaying, answers
from that file and never touches the network.

What a cassette stores is deliberately narrow, because cassettes are committed:

- **no request headers**, so an ``Authorization`` header can never be written;
- the request body as a hash of its canonical JSON (plus a short summary), so
  key order does not affect matching;
- response headers from an allowlist only, so cookies and tracking ids are
  dropped;
- response bodies with every known secret replaced.
"""

from __future__ import annotations

import base64
import hashlib
import json
from collections import defaultdict, deque
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, cast, override
from urllib.parse import quote

import httpx

from synthia.gateway.errors import GatewayError
from synthia.kernel.logs import mask_secrets

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

FORMAT_VERSION = 1
BYTE_TEXT = "latin-1"
SUMMARY_LENGTH = 120
KEPT_RESPONSE_HEADERS = frozenset({"content-type", "retry-after"})
_EVENT = b"data: "
KEPT_RESPONSE_HEADER_PREFIXES = ("x-ratelimit-",)

type JSON = dict[str, Any]


class CassetteError(GatewayError):
    """A cassette file is unreadable or has no recording for a request."""


class Mode(StrEnum):
    """Whether a cassette answers from its file or from the network."""

    REPLAY = "replay"
    RECORD = "record"


@dataclass(frozen=True, slots=True)
class _Key:
    """What a request is matched by: not its origin, which is configuration.

    A local server gets a new port at every launch, so a cassette recorded
    against one launch must replay against the next.
    """

    method: str
    target: str
    body_sha256: str


def _canonical_body(content: bytes) -> bytes:
    """Return a JSON body in a canonical form, or any other body unchanged."""
    try:
        return json.dumps(
            json.loads(content), sort_keys=True, separators=(",", ":")
        ).encode()
    except (ValueError, UnicodeDecodeError):
        return content


def _address_spellings(secret: str) -> set[str]:
    """Return the ways ``secret`` can appear in a request address.

    httpx percent-encodes what a query or a path cannot hold as is, so a key
    with ``+``, ``&`` or a non-ASCII letter is not in the address as given.
    """
    spellings = {
        secret,
        quote(secret, safe=""),
        str(httpx.QueryParams({"k": secret}))[2:],
    }
    with suppress(httpx.InvalidURL):
        spellings.add(httpx.URL(path="/" + secret).raw_path.decode("ascii")[1:])
    return spellings


def _target(url: httpx.URL) -> str:
    """Return the path and query of ``url``."""
    return url.raw_path.decode("ascii")


def _first_text(content: object) -> str:
    """Return a message's text: a string, or the first text block of a list.

    OpenAI-compatible APIs send a plain string; Anthropic's Messages API sends
    a list of blocks.
    """
    if isinstance(content, str):
        return content
    for block in cast("list[JSON]", content) if isinstance(content, list) else []:
        if block.get("type") == "text":
            return str(block.get("text"))
    return "(structured content)"


def _summary(content: bytes) -> str:
    """Return a short, human-readable hint of what was asked, for reviewing diffs."""
    try:
        body = cast("JSON", json.loads(content))
        messages = cast("list[JSON]", body.get("messages") or [])
        last = messages[-1].get("content") if messages else None
        hint = f"{body.get('model', '?')}: {_first_text(last)}"
    except (ValueError, UnicodeDecodeError, AttributeError, IndexError, TypeError):
        hint = f"{len(content)} bytes"
    return hint[:SUMMARY_LENGTH]


def _kept_headers(headers: httpx.Headers) -> dict[str, str]:
    return {
        name: value
        for name, value in sorted((n.lower(), v) for n, v in headers.items())
        if name in KEPT_RESPONSE_HEADERS
        or name.startswith(KEPT_RESPONSE_HEADER_PREFIXES)
    }


def _encode_body(body: bytes) -> JSON:
    try:
        return {"text": body.decode("utf-8")}
    except UnicodeDecodeError:
        return {"base64": base64.b64encode(body).decode("ascii")}


def _decode_body(stored: JSON) -> bytes:
    if "text" in stored:
        return str(stored["text"]).encode("utf-8")
    return base64.b64decode(str(stored["base64"]))


class CassetteTransport(httpx.AsyncBaseTransport):
    """An ``httpx`` transport backed by a cassette file.

    Use :meth:`replaying` in tests. Use :meth:`recording` once, against the real
    service, to create or refresh the file, then commit it.
    """

    def __init__(
        self,
        path: Path,
        mode: Mode,
        inner: httpx.AsyncBaseTransport | None = None,
        secrets: Iterable[str] = (),
        dropped: Iterable[str] = (),
    ) -> None:
        self.path = path
        self.mode = mode
        self._inner = inner
        # A body is masked as latin-1 text, which maps each byte to one
        # character and back, so each secret is held as its UTF-8 bytes read
        # the same way.
        secrets = tuple(secrets)
        self._secrets = tuple(s.encode().decode(BYTE_TEXT) for s in secrets)
        self._address_secrets = tuple(
            {spelling for s in secrets for spelling in _address_spellings(s)}
        )
        self._dropped = frozenset(dropped)
        self._recorded: list[JSON] = []
        self._queues: dict[_Key, deque[JSON]] = defaultdict(deque)
        if mode is Mode.REPLAY:
            self._load()

    @classmethod
    def replaying(cls, path: Path, secrets: Iterable[str] = ()) -> CassetteTransport:
        """Answer every request from ``path``, never from the network.

        ``secrets`` are the values masked when recording, needed only when one
        of them is part of a request's address.

        Raises:
            CassetteError: If the file is missing, unreadable or of another version.
        """
        return cls(path, Mode.REPLAY, secrets=secrets)

    @classmethod
    def recording(
        cls,
        path: Path,
        inner: httpx.AsyncBaseTransport | None = None,
        secrets: Iterable[str] = (),
        dropped: Iterable[str] = (),
    ) -> CassetteTransport:
        """Send requests through ``inner`` and write the exchanges to ``path`` on close.

        ``secrets`` are replaced in every recorded address and body. ``dropped`` names
        top-level keys removed from a JSON body and from every JSON event of a
        stream, such as a local server's speed measurements.
        """
        return cls(
            path, Mode.RECORD, inner or httpx.AsyncHTTPTransport(), secrets, dropped
        )

    @property
    def unplayed(self) -> int:
        """Return how many recorded exchanges have not been replayed yet."""
        return sum(len(queue) for queue in self._queues.values())

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        if self._inner is None:
            return self._replay(request)
        return await self._record(request, self._inner)

    @override
    async def aclose(self) -> None:
        if self._inner is None:
            return
        await self._inner.aclose()
        document = {"version": FORMAT_VERSION, "interactions": self._recorded}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(document, file, indent=2, sort_keys=True, ensure_ascii=False)
            file.write("\n")

    def _key(self, request: httpx.Request) -> _Key:
        """Return what ``request`` is matched by, with the secrets masked.

        A recording stores its address masked, so a live request is matched by
        its masked address too.
        """
        digest = hashlib.sha256(_canonical_body(request.content)).hexdigest()
        target = mask_secrets(_target(request.url), self._address_secrets)
        return _Key(request.method, target, digest)

    def _replay(self, request: httpx.Request) -> httpx.Response:
        key = self._key(request)
        queue = self._queues.get(key)
        if not queue:
            message = (
                f"no recording in {self.path.name} for {key.method} {key.target} "
                f"(body sha256 {key.body_sha256[:12]}); re-record this cassette"
            )
            raise CassetteError(message)
        response = queue.popleft()
        return httpx.Response(
            int(response["status"]),
            headers=cast("dict[str, str]", response["headers"]),
            content=_decode_body(cast("JSON", response["body"])),
            request=request,
        )

    async def _record(
        self, request: httpx.Request, inner: httpx.AsyncBaseTransport
    ) -> httpx.Response:
        live = await inner.handle_async_request(request)
        # aread() undoes any content-encoding, and the encoding header is not
        # kept, so replay never tries to decompress an already plain body.
        body = self._scrub(await live.aread())
        await live.aclose()
        key = self._key(request)
        # The whole address is kept for the reader; matching uses the path.
        response: JSON = {
            "status": live.status_code,
            "headers": _kept_headers(live.headers),
            "body": _encode_body(body),
        }
        self._recorded.append(
            {
                "request": {
                    "method": key.method,
                    "url": mask_secrets(str(request.url), self._address_secrets),
                    "body_sha256": key.body_sha256,
                    "summary": self._scrub(_summary(request.content).encode()).decode(),
                },
                "response": response,
            }
        )
        return httpx.Response(
            live.status_code, headers=response["headers"], content=body, request=request
        )

    def _scrub(self, body: bytes) -> bytes:
        body = mask_secrets(body.decode(BYTE_TEXT), self._secrets).encode(BYTE_TEXT)
        return self._drop(body) if self._dropped else body

    def _drop(self, body: bytes) -> bytes:
        """Remove the dropped keys from a JSON body or from each ``data:`` line."""
        whole = self._without(body)
        if whole is not None:
            return whole
        lines = body.split(b"\n")
        for n, line in enumerate(lines):
            if line.startswith(_EVENT):
                event = self._without(line.removeprefix(_EVENT))
                if event is not None:
                    lines[n] = _EVENT + event
        return b"\n".join(lines)

    def _without(self, text: bytes) -> bytes | None:
        """Return the JSON object ``text`` without the dropped keys, or None."""
        try:
            value: object = json.loads(text)
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(value, dict):
            return None
        kept = {
            k: v
            for k, v in cast("dict[str, object]", value).items()
            if k not in self._dropped
        }
        return json.dumps(kept, separators=(",", ":"), ensure_ascii=False).encode()

    def _load(self) -> None:
        try:
            document = cast("JSON", json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as error:
            message = f"cannot read cassette {self.path.name}: {type(error).__name__}"
            raise CassetteError(message) from error
        if document.get("version") != FORMAT_VERSION:
            message = (
                f"cassette {self.path.name} is not format version {FORMAT_VERSION}"
            )
            raise CassetteError(message)
        for interaction in cast("list[JSON]", document.get("interactions", [])):
            recorded = cast("JSON", interaction["request"])
            key = _Key(
                str(recorded["method"]),
                _target(httpx.URL(str(recorded["url"]))),
                str(recorded["body_sha256"]),
            )
            self._queues[key].append(cast("JSON", interaction["response"]))
