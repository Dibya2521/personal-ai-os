"""Fetch a web page as text, on command: OUTSIDE, so every call asks first.

Each call uses a new HTTP client, so no cookie or connection is kept between
calls or shared with model traffic, and it carries no key. Only http and
https are fetched, only text comes back (HTML is reduced to its visible
text), and both the bytes read and the time taken are capped.

The person approves the address they see. An IP address or a localhost name
goes where it says, so it is fetched as approved, local or not. Any other
name, and a redirect to another origin (scheme, host and port), is fetched
only when every address its host resolves to is public: a name chosen by
someone else cannot send the call to this machine, the local network or a
cloud metadata service such as 169.254.169.254 while the approval shows
only the name.
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from html import unescape
from types import MappingProxyType
from typing import Annotated, Final

import httpx
from pydantic import Field

from synthia import __version__
from synthia.agent.tools import Effect, FunctionTool, Reach, ToolError
from synthia.tools.encodings import WEB_ENCODINGS

FETCH_TIMEOUT_S: Final = 20.0
MAX_FETCH_BYTES: Final = 2_000_000
MAX_TEXT_CHARS: Final = 20_000
MAX_ERROR_CHARS: Final = 2000
MAX_URL_CHARS: Final = 2000
MAX_REDIRECTS: Final = 5
LOCALHOST: Final = "localhost"
UTF_8: Final = "utf-8"
SCHEMES: Final = frozenset({"http", "https"})
_TEXT_TYPES: Final = frozenset(
    {"application/json", "application/xml", "application/javascript"}
)
_HIDDEN: Final = frozenset({"script", "style", "noscript", "template", "svg"})

# Azure's wireserver serves VM metadata and keys from a public-range address.
_GLOBAL_METADATA: Final = frozenset({ipaddress.ip_address("168.63.129.16")})

type Resolver = Callable[[str], Awaitable[Sequence[str]]]
_BLOCKS: Final = frozenset(
    {
        "p",
        "div",
        "br",
        "li",
        "tr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "section",
        "article",
        "header",
        "footer",
        "pre",
        "blockquote",
        "table",
        "ul",
        "ol",
        "title",
    }
)
# Where markup can start; any other "<" is text and is skipped by the search itself.
_MARKUP: Final = re.compile(r"<[/!?A-Za-z]")
_TAG_OPEN: Final = re.compile(r"<(?P<slash>/?)(?P<name>[A-Za-z][^\s/>]*)")
# A quote right after "=" starts a value that may hold ">"; anywhere else a
# quote is an ordinary character (alt=it's). The tag ends at the first ">"
# outside a value.
_TAG_STOP: Final = re.compile(r"=\s*(?P<quote>[\"'])|>")
# Script and style content is not HTML: it runs to its own end tag. ASCII, so
# a look-alike letter (U+017F in "</script>") cannot end it early.
_RAW_TEXT: Final = MappingProxyType(
    {
        name: re.compile(rf"</{name}(?=[\s/>]|\Z)", re.IGNORECASE | re.ASCII)
        for name in ("script", "style")
    }
)
# Title and textarea content is text with references, never markup, up to the
# element's own end tag: "<title><br></title>" shows "<br>" (HTML standard,
# RCDATA; Python's parser reads it so from 3.14).
_RCDATA: Final = MappingProxyType(
    {
        name: re.compile(rf"</{name}(?=[\s/>]|\Z)", re.IGNORECASE | re.ASCII)
        for name in ("title", "textarea")
    }
)


@dataclass(frozen=True, slots=True)
class _Tag:
    name: str
    closing: bool
    self_closing: bool
    after: int


def visible_text(html: str) -> str:
    """Return the visible text of an HTML page, without scripts or styles.

    One forward pass: every search starts where the last one ended, so the time
    grows with the page's length however its markup is broken. The standard
    library's parser rescans unfinished markup and can take minutes on a few
    kilobytes of it.
    """
    parts: list[str] = []
    hidden = 0
    at = 0
    while (markup := _MARKUP.search(html, at)) is not None:
        if not hidden:
            parts.append(_unescaped(html[at : markup.start()]))
        tag = _tag_at(html, markup.start())
        if tag is None:
            at = _after_other_markup(html, markup.start())
        else:
            hidden, at = _after_tag(html, tag, hidden, parts)
    if not hidden:
        parts.append(_unescaped(html[at:]))
    lines = (" ".join(line.split()) for line in "".join(parts).splitlines())
    return "\n".join(line for line in lines if line)


def _unescaped(text: str) -> str:
    try:
        return unescape(text)
    except ValueError:
        # A numeric reference longer than int() reads (4,300 digits) is left
        # as written instead of failing the whole fetch.
        return text


def _tag_at(html: str, lt: int) -> _Tag | None:
    """The start or end tag that begins at ``lt``, or None for other markup."""
    opened = _TAG_OPEN.match(html, lt)
    if opened is None:
        return None
    name, closing = opened["name"].lower(), bool(opened["slash"])
    at = opened.end()
    while (stop := _TAG_STOP.search(html, at)) is not None:
        if stop["quote"] is None:
            self_closing = html[stop.start() - 1] == "/"
            return _Tag(
                name, closing=closing, self_closing=self_closing, after=stop.end()
            )
        quote_end = html.find(stop["quote"], stop.end())
        if quote_end == -1:
            # A value that is never closed ends at the tag's next ">".
            tag_end = html.find(">", stop.end())
            if tag_end == -1:
                break
            return _Tag(name, closing=closing, self_closing=False, after=tag_end + 1)
        at = quote_end + 1
    return _Tag(name, closing=closing, self_closing=False, after=len(html))


def _after_tag(html: str, tag: _Tag, hidden: int, parts: list[str]) -> tuple[int, int]:
    """Return the hidden depth after ``tag`` and where the scan goes on."""
    if tag.name not in _HIDDEN:
        if tag.name in _BLOCKS:
            parts.append("\n\n" if tag.self_closing else "\n")
        rcdata = None if tag.closing else _RCDATA.get(tag.name)
        if rcdata is None:
            return hidden, tag.after
        end = rcdata.search(html, tag.after)
        stop = len(html) if end is None else end.start()
        if not hidden:
            parts.append(_unescaped(html[tag.after : stop]))
        return hidden, stop
    if tag.closing:
        return max(0, hidden - 1), tag.after
    if tag.self_closing:
        return hidden, tag.after
    raw = _RAW_TEXT.get(tag.name)
    raw_end = raw.search(html, tag.after) if raw is not None else None
    if raw is not None and raw_end is None:
        return hidden + 1, len(html)
    return hidden + 1, tag.after if raw_end is None else raw_end.start()


def _after_other_markup(html: str, lt: int) -> int:
    """Where a comment, declaration or processing instruction at ``lt`` ends."""
    if html.startswith("<!--", lt):
        end = html.find("-->", lt + 4)
        return len(html) if end == -1 else end + 3
    end = html.find(">", lt)
    return len(html) if end == -1 else end + 1


def is_text(content_type: str) -> bool:
    """Return whether a Content-Type names text a model can read."""
    media = content_type.split(";", 1)[0].strip().lower()
    return (
        media.startswith("text/")
        or media in _TEXT_TYPES
        or media.endswith(("+json", "+xml"))
    )


async def host_addresses(host: str) -> list[str]:
    """Return every IP address ``host`` resolves to."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, None)
    return [str(info[4][0]) for info in infos]


def fetch_tool(
    transport: httpx.AsyncBaseTransport | None = None,
    *,
    timeout_s: float = FETCH_TIMEOUT_S,
    resolve: Resolver = host_addresses,
) -> FunctionTool:
    """Return the tool that fetches a page; ``transport`` and ``resolve`` are fakes."""

    async def fetch_url(
        url: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_URL_CHARS,
                description="an http or https address",
            ),
        ],
    ) -> str:
        """Fetch a web page and return its text, HTML reduced to what a reader sees."""
        address = _checked(url)
        async with httpx.AsyncClient(
            transport=transport,
            timeout=timeout_s,
            headers={"User-Agent": f"SYNTHIA/{__version__}"},
        ) as client:
            try:
                async with asyncio.timeout(timeout_s):
                    body, response = await _read(client, address, resolve)
                    # Reducing 2 MB of HTML is CPU work: off the loop, and
                    # inside the same time limit as the fetch.
                    return await asyncio.to_thread(_describe, response, body)
            except TimeoutError as error:
                message = f"no complete answer within {timeout_s:g} s"
                raise ToolError(message) from error
            except httpx.HTTPError as error:
                message = f"could not fetch {address}: {type(error).__name__}: {error}"
                raise ToolError(message) from error

    return FunctionTool.of(fetch_url, reach=Reach.OUTSIDE, effect=Effect.READ)


def _checked(url: str) -> httpx.URL:
    try:
        address = httpx.URL(url.strip())
    except httpx.InvalidURL as error:
        message = f"not a web address: {error}"
        raise ToolError(message) from error
    if address.scheme not in SCHEMES or not address.host:
        message = "only http and https addresses with a host can be fetched"
        raise ToolError(message)
    return address


async def _read(
    client: httpx.AsyncClient, address: httpx.URL, resolve: Resolver
) -> tuple[bytes, httpx.Response]:
    if not _shows_its_address(address.host):
        await _refuse_inner(address, resolve, redirect=False)
    request = client.build_request("GET", address)
    for _ in range(MAX_REDIRECTS + 1):
        response = await client.send(request, stream=True)
        try:
            follow = response.next_request
            if follow is None:
                return await _body(response), response
        finally:
            await response.aclose()
        hop = _checked(str(follow.url))
        if _origin(hop) != _origin(address):
            await _refuse_inner(hop, resolve, redirect=True)
        request = follow
    message = f"more than {MAX_REDIRECTS} redirects from {address}"
    raise ToolError(message)


def _origin(url: httpx.URL) -> tuple[str, str, int | None]:
    return url.scheme, url.host, url.port


def _is_inner(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    return not ip.is_global or ip in _GLOBAL_METADATA


def _shows_its_address(host: str) -> bool:
    """Return whether ``host`` is an IP address or a localhost name, as typed.

    The person approving such a URL sees where it goes; a name of any other
    kind can lead anywhere its DNS says.
    """
    try:
        ipaddress.ip_address(host)
    except ValueError:
        name = host.lower()
        return name == LOCALHOST or name.endswith(f".{LOCALHOST}")
    return True


async def _refuse_inner(url: httpx.URL, resolve: Resolver, *, redirect: bool) -> None:
    try:
        found = await resolve(url.host)
    except OSError as error:
        purpose = "to follow a redirect" if redirect else "to fetch it"
        message = f"could not resolve {url.host} {purpose}: {error}"
        raise ToolError(message) from error
    inner = sorted({a for a in found if _is_inner(a)})
    if not inner:
        return
    addresses = ", ".join(inner)
    if redirect:
        message = (
            f"refused a redirect to {url}: {url.host} is a local or private "
            f"address ({addresses})"
        )
    else:
        message = (
            f"refused {url}: the name {url.host} leads to a local or private "
            f"address ({addresses}); to fetch a page on this machine or the "
            "local network, ask for its address itself"
        )
    raise ToolError(message)


async def _body(response: httpx.Response) -> bytes:
    content_type = response.headers.get("content-type", "")
    if response.is_success and not is_text(content_type):
        message = f"{response.url} is {content_type or 'of no stated type'}, not text"
        raise ToolError(message)
    body = bytearray()
    async for chunk in response.aiter_bytes():
        body.extend(chunk)
        # Read past the limit, so a page of exactly the limit counts as whole.
        if len(body) > MAX_FETCH_BYTES:
            break
    return bytes(body)


def _describe(response: httpx.Response, body: bytes) -> str:
    url, status = response.url, response.status_code
    content_type = response.headers.get("content-type", "")
    whole = len(body) <= MAX_FETCH_BYTES
    text = _decoded(body[:MAX_FETCH_BYTES], response.charset_encoding)
    if "html" in content_type.lower():
        text = visible_text(text)
    if status >= httpx.codes.BAD_REQUEST:
        message = f"HTTP {status} from {url}:\n{text[:MAX_ERROR_CHARS]}"
        raise ToolError(message)
    head = f"{url} ({status}, {content_type or 'no type'})\n\n"
    if whole and len(text) <= MAX_TEXT_CHARS:
        return head + text
    if whole:
        note = f"{len(text):,} characters in all"
    else:
        note = (
            f"{len(text):,} characters in the first {MAX_FETCH_BYTES:,} bytes, "
            "and the page is longer"
        )
    return f"{head}{text[:MAX_TEXT_CHARS]}\n[cut: {note}]"


def _decoded(body: bytes, charset: str | None) -> str:
    # Only the labels the web defines: Python also knows rot13, zlib, punycode,
    # utf-7 and unicode_escape, which raise, or decode differently by version,
    # or turn plain text into invisible characters.
    label = "" if charset is None else charset.strip().lower()
    return body.decode(WEB_ENCODINGS.get(label, UTF_8), "replace")
