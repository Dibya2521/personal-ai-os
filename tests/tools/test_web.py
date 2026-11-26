import asyncio
import ipaddress
import json
import socket
import time
from html import escape
from html.parser import HTMLParser
from typing import override

import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st

from synthia import __version__
from synthia.agent.tools import Effect, Reach, ToolError
from synthia.tools.web import (
    MAX_FETCH_BYTES,
    MAX_REDIRECTS,
    MAX_TEXT_CHARS,
    Resolver,
    fetch_tool,
    is_text,
    visible_text,
)

BROKEN_PAGE_SECONDS = 5.0
SLOW_REDUCTION_SECONDS = 2.0
MIN_TICKS = 5
PAGE = (
    "<html><head><title>Kettles</title><style>p {color: red}</style></head>"
    "<body><h1>Best   kettle</h1><script>alert('x')</script>"
    "<p>Boils in <b>90 s</b> &amp; stays quiet.</p><ul><li>one</li><li>two</li></ul>"
    "</body></html>"
)


PUBLIC = "93.184.215.14"


def resolving(table: dict[str, list[str]]) -> Resolver:
    """Resolve each host by ``table``, an IP address to itself, any other to PUBLIC."""

    async def resolve(host: str) -> list[str]:
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return table.get(host, [PUBLIC])
        return [host]

    return resolve


def resolving_to(*addresses: str) -> Resolver:
    async def resolve(host: str) -> list[str]:
        del host
        return list(addresses)

    return resolve


async def fetched(
    handler: object,
    url: str = "https://example.org/kettle",
    resolve: Resolver | None = None,
    **options: float,
) -> str:
    tool = fetch_tool(
        httpx.MockTransport(handler),  # type: ignore[arg-type]
        resolve=resolving({}) if resolve is None else resolve,
        **options,
    )
    return await tool.run(json.dumps({"url": url}))


def redirecting_to(location: str, sent: list[str]) -> object:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(str(request.url))
        if request.url.host == "example.org":
            return httpx.Response(302, headers={"location": location})
        return httpx.Response(200, text="inner secret")

    return handler


def test_visible_text_keeps_what_a_reader_sees() -> None:
    assert (
        visible_text(PAGE)
        == "Kettles\nBest kettle\nBoils in 90 s & stays quiet.\none\ntwo"
    )


class _ReferenceText(HTMLParser):
    """The standard library's reading of the same rules, as the oracle."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hidden = 0
        self.parts: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in HIDDEN:
            self.hidden += 1
        elif tag in BLOCKS:
            self.parts.append("\n")

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag in HIDDEN:
            self.hidden = max(0, self.hidden - 1)
        elif tag in BLOCKS:
            self.parts.append("\n")

    @override
    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def reference_text(page: str) -> str:
    parser = _ReferenceText()
    parser.feed(page)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)


HIDDEN = frozenset({"script", "style", "noscript", "template", "svg"})
BLOCKS = frozenset({"p", "div", "br", "li", "title", "h1", "pre"})
# No title: its content is text, not markup, which Python's parser reads only
# from 3.14; test_title_and_textarea_hold_text_not_markup covers it instead.
ELEMENTS = ("p", "div", "span", "b", "li", "h1", "svg", "noscript")
words = st.text(alphabet="ab \n&<>\"'", max_size=8).map(escape)
attributes = st.lists(
    st.tuples(
        st.sampled_from(("id", "class", "data-x")),
        st.text(alphabet="x >'\"/", max_size=5).map(escape),
    ),
    max_size=2,
).map(lambda pairs: "".join(f' {name}="{value}"' for name, value in pairs))
raw_text = st.text(alphabet="ab >&;{}()'\"", max_size=10)
leaves = st.one_of(
    words,
    st.just("<br>"),
    st.just("<br/>"),
    st.just("<svg/>"),
    st.text(alphabet="ab ", max_size=5).map(lambda note: f"<!--{note}-->"),
    st.tuples(st.sampled_from(("script", "style")), attributes, raw_text).map(
        lambda parts: f"<{parts[0]}{parts[1]}>{parts[2]}</{parts[0]}>"
    ),
)
pages = st.recursive(
    leaves,
    lambda inner: st.tuples(
        st.sampled_from(ELEMENTS), attributes, st.lists(inner, max_size=3)
    ).map(lambda parts: f"<{parts[0]}{parts[1]}>{''.join(parts[2])}</{parts[0]}>"),
    max_leaves=12,
)


@pytest.mark.parametrize(
    ("page", "text"),
    [
        ("<title><br></title><p>a</p>", "<br>\na"),
        ("<title>a <b>x</b> &amp; y</title>", "a <b>x</b> & y"),
        ("<TEXTAREA>1 < 2</textarea >after", "1 < 2after"),
        ("<title>never closed <p>x", "never closed <p>x"),
        ("<script><title>hidden</title></script>shown", "shown"),
    ],
)
def test_title_and_textarea_hold_text_not_markup(page: str, text: str) -> None:
    assert visible_text(page) == text


@given(st.lists(pages, max_size=4).map("".join))
def test_well_formed_html_reads_as_the_standard_parser_reads_it(page: str) -> None:
    assert visible_text(page) == reference_text(page)


@pytest.mark.parametrize(
    "unit", ["<a b=", '<a b="', "<!--", "<", "</", "<![", "<a ", "<script>"]
)
def test_broken_markup_takes_time_in_proportion_to_its_length(unit: str) -> None:
    # The standard parser took 14.6 s on 8,000 characters of "<a b=".
    page = unit * (200_000 // len(unit))
    started = time.perf_counter()

    visible_text(page)

    assert time.perf_counter() - started < BROKEN_PAGE_SECONDS


@pytest.mark.parametrize(
    ("page", "seen"),
    [
        ('<p title="1 > 0">x</p>', "x"),
        ("<p title='a>b'>x</p>", "x"),
        ('<script>if (a<b) s = "<p>hi</p>"</script>ok', "ok"),
        ("<style>p > a {}</style>ok", "ok"),
        ("<!-- a > b -->ok", "ok"),
        ("<img alt=it's><p>Visible</p><p>more</p>", "Visible\nmore"),
        ("<input value=5'11\">ok</p><p>two</p>", "ok\ntwo"),
        ("<img alt=it's><script>a=1'>HIDDEN</script><p>end</p>", "end"),
    ],
)
def test_markup_characters_inside_values_scripts_and_comments_are_not_tags(
    page: str, seen: str
) -> None:
    assert visible_text(page) == seen == reference_text(page)


def test_a_value_never_closed_ends_at_the_tag_end() -> None:
    assert visible_text('<p class="open>rest</p><p>more</p>') == "rest\nmore"


def test_a_look_alike_letter_does_not_end_a_script() -> None:
    long_s = chr(0x017F)
    page = f"<script>a</{long_s}cript></svg>hidden</script>tail"

    assert visible_text(page) == "tail"


def test_a_numeric_reference_too_long_to_read_is_kept_as_written() -> None:
    reference = "&#" + "1" * 5000 + ";"

    assert visible_text(f"<p>a{reference}b</p>") == f"a{reference}b"


def test_a_cdata_section_is_skipped_not_an_error() -> None:
    assert visible_text("<p>a<![CDATA[x]]>b</p>") == "ab"


async def test_reducing_a_page_neither_blocks_the_loop_nor_outlives_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def slow(page: str) -> str:
        time.sleep(SLOW_REDUCTION_SECONDS)
        return page

    monkeypatch.setattr("synthia.tools.web.visible_text", slow)

    def page(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=PAGE, headers={"content-type": "text/html"})

    ticks = 0

    async def tick() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticker = asyncio.create_task(tick())
    with pytest.raises(ToolError, match="no complete answer"):
        await fetched(page, timeout_s=SLOW_REDUCTION_SECONDS / 2)
    ticker.cancel()

    assert ticks >= MIN_TICKS


@pytest.mark.parametrize(
    ("content_type", "text"),
    [
        ("text/html; charset=utf-8", True),
        ("TEXT/PLAIN", True),
        ("application/json", True),
        ("application/ld+json", True),
        ("application/atom+xml", True),
        ("image/png", False),
        ("application/octet-stream", False),
        ("", False),
    ],
)
def test_only_text_types_are_read(content_type: str, text: bool) -> None:
    assert is_text(content_type) is text


async def test_a_page_comes_back_as_its_visible_text() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, headers={"content-type": "text/html"}, text=PAGE)

    assert await fetched(handler) == (
        "https://example.org/kettle (200, text/html)\n\n"
        "Kettles\nBest kettle\nBoils in 90 s & stays quiet.\none\ntwo"
    )
    (request,) = sent
    assert request.headers["user-agent"] == f"SYNTHIA/{__version__}"
    assert "authorization" not in request.headers


async def test_json_is_returned_as_it_came() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"a": 1})

    assert await fetched(handler) == (
        'https://example.org/kettle (200, application/json)\n\n{"a":1}'
    )


def page_in(charset: str, body: bytes) -> object:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": f"text/html; charset={charset}"}, content=body
        )

    return handler


@pytest.mark.parametrize(
    "charset",
    ["rot13", "zlib", "idna", "punycode", "undefined", "utf-7", "unicode_escape"],
)
async def test_a_charset_the_web_does_not_define_is_read_as_utf_8(charset: str) -> None:
    page = page_in(charset, "<p>café +ADw- \\u200b</p>".encode())

    assert (await fetched(page)).endswith("\n\ncafé +ADw- \\u200b")


@pytest.mark.parametrize(
    ("charset", "body", "text"),
    [
        ("latin1", b"\x93quoted\x94", "\u201cquoted\u201d"),
        ("ASCII", b"\x80", "\u20ac"),
        ("gb2312", "\u9f98".encode("gbk"), "\u9f98"),
        (" Shift_JIS ", "\u65e5\u672c".encode("shift_jis"), "\u65e5\u672c"),
    ],
    ids=["latin1-is-windows-1252", "ascii-is-windows-1252", "gb2312-is-gbk", "spaces"],
)
async def test_a_charset_is_read_as_the_web_defines_its_label(
    charset: str, body: bytes, text: str
) -> None:
    assert (await fetched(page_in(charset, body))).endswith(f"\n\n{text}")


async def test_redirects_are_followed_and_the_final_address_named() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/old":
            return httpx.Response(302, headers={"location": "https://example.org/new"})
        return httpx.Response(200, text="moved here")

    assert (await fetched(handler, "https://example.org/old")).startswith(
        "https://example.org/new (200, text/plain; charset=utf-8)\n\nmoved here"
    )


@pytest.mark.parametrize(
    "location",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:11434/api/tags",
        "http://[::1]/",
        "http://10.0.0.5/admin",
        "http://192.168.1.1/",
        "http://[::ffff:127.0.0.1]/",
        "http://168.63.129.16/metadata/",
    ],
)
async def test_a_redirect_to_a_local_or_private_address_is_refused(
    location: str,
) -> None:
    sent: list[str] = []

    with pytest.raises(ToolError, match=r"^refused a redirect to .+ local or private"):
        await fetched(redirecting_to(location, sent))

    assert sent == ["https://example.org/kettle"]


async def test_a_redirect_to_a_name_that_resolves_locally_is_refused() -> None:
    sent: list[str] = []

    with pytest.raises(ToolError, match=r"localtest\.me is a local .+\(127\.0\.0\.1\)"):
        await fetched(
            redirecting_to("http://localtest.me/", sent),
            resolve=resolving({"localtest.me": [PUBLIC, "127.0.0.1"]}),
        )

    assert sent == ["https://example.org/kettle"]


@pytest.mark.parametrize(
    "addresses",
    [["127.0.0.1"], [PUBLIC, "10.0.0.5"], ["169.254.169.254"], ["::1"]],
    ids=["loopback", "one-private", "metadata", "ipv6-loopback"],
)
async def test_a_name_that_leads_inside_is_refused_before_any_request(
    addresses: list[str],
) -> None:
    sent: list[str] = []

    with pytest.raises(
        ToolError, match=r"^refused http://intranet\.example/: the name"
    ):
        await fetched(
            redirecting_to("unused", sent),
            "http://intranet.example/",
            resolving({"intranet.example": addresses}),
        )

    assert sent == []


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/",
        "http://[::1]:8000/",
        "http://localhost:8000/",
        "http://app.localhost:8000/",
        "http://192.168.1.1/",
    ],
)
async def test_an_address_typed_as_itself_is_fetched_as_approved(url: str) -> None:
    sent: list[str] = []

    async def unused(host: str) -> list[str]:
        message = f"resolved {host}"
        raise AssertionError(message)

    def page(request: httpx.Request) -> httpx.Response:
        sent.append(str(request.url))
        return httpx.Response(200, text="local", headers={"content-type": "text/plain"})

    result = await fetched(page, url, unused)

    assert result.endswith("local")
    assert sent == [url]


async def test_a_name_that_cannot_be_resolved_is_a_tool_error() -> None:
    async def fail(host: str) -> list[str]:
        raise socket.gaierror(socket.EAI_NONAME, f"{host} not known")

    with pytest.raises(
        ToolError, match=r"^could not resolve nowhere\.test to fetch it"
    ):
        await fetched(redirecting_to("unused", []), "http://nowhere.test/", fail)


async def test_a_redirect_to_a_public_host_is_followed() -> None:
    sent: list[str] = []

    result = await fetched(
        redirecting_to("https://www.example.com/", sent),
        resolve=resolving_to("93.184.215.14"),
    )

    assert result.startswith("https://www.example.com/ (200")
    assert sent == ["https://example.org/kettle", "https://www.example.com/"]


async def test_a_redirect_within_an_approved_local_host_is_followed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            return httpx.Response(302, headers={"location": "/login"})
        return httpx.Response(200, text="dev server")

    result = await fetched(handler, "http://127.0.0.1:8000/")

    assert result.startswith("http://127.0.0.1:8000/login (200")


async def test_a_redirect_to_another_port_of_an_approved_local_host_is_refused() -> (
    None
):
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(str(request.url))
        return httpx.Response(302, headers={"location": "http://127.0.0.1:11434/"})

    with pytest.raises(
        ToolError, match=r"^refused a redirect to http://127\.0\.0\.1:11434"
    ):
        await fetched(handler, "http://127.0.0.1:8000/")

    assert sent == ["http://127.0.0.1:8000/"]


async def test_a_redirect_host_that_cannot_be_resolved_is_a_tool_error() -> None:
    async def fail(host: str) -> list[str]:
        if host == "nowhere.test":
            raise OSError(host)
        return [PUBLIC]

    with pytest.raises(
        ToolError, match=r"^could not resolve nowhere\.test to follow a redirect"
    ):
        await fetched(redirecting_to("http://nowhere.test/", []), resolve=fail)


async def test_a_redirect_to_another_scheme_is_refused() -> None:
    with pytest.raises(ToolError, match=r"^only http and https"):
        await fetched(redirecting_to("ftp://example.com/file", []))


async def test_too_many_redirects_is_a_tool_error() -> None:
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(str(request.url))
        return httpx.Response(302, headers={"location": f"/{len(sent)}"})

    with pytest.raises(ToolError, match=rf"^more than {MAX_REDIRECTS} redirects"):
        await fetched(handler)

    assert len(sent) == MAX_REDIRECTS + 1


async def test_a_binary_answer_is_refused() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "image/png"}, content=b"\x89PNG"
        )

    with pytest.raises(
        ToolError, match=r"^https://example.org/kettle is image/png, not text$"
    ):
        await fetched(handler)


async def test_an_error_status_is_a_tool_error_with_the_page() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="no such kettle")

    with pytest.raises(
        ToolError, match=r"^HTTP 404 from https://example.org/kettle:\nno such kettle$"
    ):
        await fetched(handler)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.org/x",
        "example.org",
        "https://",
        "http://[::1",
    ],
)
async def test_only_http_and_https_addresses_are_fetched(url: str) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        pytest.fail("nothing may be sent")

    with pytest.raises(ToolError, match=r"only http and https|not a web address"):
        await fetched(handler, url)


@pytest.mark.parametrize(
    ("size", "note"),
    [
        (MAX_TEXT_CHARS, None),
        (MAX_TEXT_CHARS + 1, "20,001 characters in all"),
        (MAX_FETCH_BYTES, "2,000,000 characters in all"),
        (
            MAX_FETCH_BYTES + 1,
            "2,000,000 characters in the first 2,000,000 bytes, and the page is longer",
        ),
        (
            MAX_FETCH_BYTES * 2,
            "2,000,000 characters in the first 2,000,000 bytes, and the page is longer",
        ),
    ],
    ids=["text-limit", "text-limit+1", "byte-limit", "byte-limit+1", "twice"],
)
async def test_a_long_answer_is_cut_and_says_how_much_was_read(
    size: int, note: str | None
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/plain"}, content=b"a" * size
        )

    result = await fetched(handler)

    head, text = result.split("\n\n", 1)
    assert head == "https://example.org/kettle (200, text/plain)"
    if note is None:
        assert text == "a" * size
    else:
        assert text == "a" * MAX_TEXT_CHARS + f"\n[cut: {note}]"


async def test_a_long_page_with_little_visible_text_still_says_it_was_cut() -> None:
    page = b"<p>kettle</p><script>" + b"x" * MAX_FETCH_BYTES + b"</script>"

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, content=page)

    assert await fetched(handler) == (
        "https://example.org/kettle (200, text/html)\n\n"
        "kettle\n[cut: 6 characters in the first 2,000,000 bytes, "
        "and the page is longer]"
    )


async def test_a_slow_server_is_given_up_on() -> None:
    async def handler(_: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        return httpx.Response(200)

    with pytest.raises(ToolError, match=r"^no complete answer within 0.05 s$"):
        await fetched(handler, timeout_s=0.05)


async def test_a_failed_connection_is_a_tool_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        reason = "refused"
        raise httpx.ConnectError(reason, request=request)

    with pytest.raises(
        ToolError,
        match=r"^could not fetch https://example.org/kettle: ConnectError: refused$",
    ):
        await fetched(handler)


async def test_no_cookie_is_kept_from_one_call_to_the_next() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("cookie"))
        return httpx.Response(200, headers={"set-cookie": "id=1; Path=/"}, text="hi")

    tool = fetch_tool(httpx.MockTransport(handler), resolve=resolving({}))
    for _ in range(2):
        await tool.run('{"url": "https://example.org/"}')

    assert seen == [None, None]


def test_fetching_reaches_outside_and_changes_nothing() -> None:
    tool = fetch_tool()

    assert (tool.spec.name, tool.reach, tool.effect) == (
        "fetch_url",
        Reach.OUTSIDE,
        Effect.READ,
    )
