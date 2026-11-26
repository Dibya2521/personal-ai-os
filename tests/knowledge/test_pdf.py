from pathlib import Path, PurePosixPath

import pytest

from synthia.knowledge.chunk import Chunking, chunked
from synthia.knowledge.model import DocumentKind
from synthia.knowledge.pdf import MAX_PDF_CHARS, extract, pdf_text, read_pdf
from synthia.knowledge.retrieve import Side, Variant
from synthia.knowledge.text import Format, Outline, Text, UnreadableError, format_of
from tests.knowledge.checks import WORDS
from tests.knowledge.corpus import citations, opened
from tests.knowledge.pdfs import encrypted, inflating_pdf, pdf_of, slow_pdf
from tests.knowledge.test_index import indexed

PATH = PurePosixPath("papers/report.pdf")
SCANNED = "(scanned or images only)"
# About 10 s of pypdf CPU here: 5x the 2 s limit, and done well inside 2 minutes.
SLOW_DRAWS = 20
# One 70 MB stream, under pypdf's 75 MB cap on an inflated stream: past a
# 64 MiB limit as soon as it is inflated (22.8 s here under load, start-up
# included), far from the 90 s time limit.
INFLATED_BYTES = 70_000_000
LOW_MEMORY_LIMIT = 64 * 2**20
HEAVY_TIME_LIMIT_S = 90.0


def pdf_format() -> Format:
    form = format_of(PATH)
    assert form is not None
    return form


def read(data: bytes) -> tuple[Text, Outline]:
    form = pdf_format()
    text = form.decode(data)
    return text, form.read(text, PATH)


def drafts(data: bytes) -> list[tuple[int | None, int, int, str]]:
    text, outline = read(data)
    drafted = chunked(text, outline, WORDS, Chunking(40, header=False))
    return [(d.page, d.start_line, d.end_line, d.body) for d in drafted.drafts]


def test_a_pdf_reads_as_its_lines_page_by_page() -> None:
    text, outline = read(pdf_of([["alpha one", "alpha (two)"], ["beta"]]))

    assert pdf_format().kind is DocumentKind.PDF
    assert text.pages == (("alpha one", "alpha (two)"), ("beta",))
    assert outline.title == "report.pdf"
    assert outline.note == ""


def test_a_section_broken_by_a_page_keeps_each_page_s_lines_on_it() -> None:
    data = pdf_of([["Methods", "we measured it"], ["and then again", "twice"]])

    assert drafts(data) == [
        (1, 1, 2, "Methods\nwe measured it"),
        (2, 1, 2, "and then again\ntwice"),
    ]


def test_a_one_page_pdf_still_numbers_its_page() -> None:
    assert drafts(pdf_of([["only page"]])) == [(1, 1, 1, "only page")]


@pytest.mark.parametrize(
    ("pages", "note"),
    [
        ([["a"], [], ["c"], [" "]], f"pages 2, 4 hold no text {SCANNED}"),
        ([["a"], []], f"page 2 holds no text {SCANNED}"),
        ([list[str]()], f"page 1 holds no text {SCANNED}"),
    ],
    ids=["two", "one", "all"],
)
def test_a_page_with_no_text_is_noted_and_cut_into_nothing(
    pages: list[list[str]], note: str
) -> None:
    written = [n for n, lines in enumerate(pages, start=1) if "".join(lines).strip()]

    assert read(pdf_of(pages))[1].note == note
    assert [page for page, *_ in drafts(pdf_of(pages))] == written


@pytest.mark.parametrize("password", ["", "secret"], ids=["empty", "set"])
def test_an_encrypted_pdf_is_not_read_even_when_no_password_opens_it(
    password: str,
) -> None:
    data = encrypted(pdf_of([["hidden"]]), password)

    with pytest.raises(UnreadableError, match=r"^encrypted: not read$"):
        pdf_format().decode(data)


@pytest.mark.parametrize(
    "data",
    [b"not a pdf at all", b"", pdf_of([["cut short"]])[:200]],
    ids=["garbage", "empty", "truncated"],
)
def test_bytes_pypdf_cannot_parse_are_unreadable(data: bytes) -> None:
    with pytest.raises(UnreadableError, match=r"^not a PDF pypdf can read: \w"):
        pdf_format().decode(data)


def test_a_pdf_that_takes_too_long_is_not_read() -> None:
    with pytest.raises(
        UnreadableError, match=r"^not read: text extraction ran over 2 s$"
    ):
        pdf_text(slow_pdf(SLOW_DRAWS), time_limit_s=2)


def test_a_pdf_that_needs_more_memory_than_the_limit_is_not_read() -> None:
    with pytest.raises(
        UnreadableError,
        match=r"^not read: text extraction needed over 64 MiB$",
    ):
        pdf_text(
            inflating_pdf(INFLATED_BYTES),
            memory_limit_bytes=LOW_MEMORY_LIMIT,
            time_limit_s=HEAVY_TIME_LIMIT_S,
        )


def test_a_small_pdf_reads_under_the_same_low_memory_limit() -> None:
    text = pdf_text(pdf_of([["fine"]]), memory_limit_bytes=LOW_MEMORY_LIMIT)

    assert text.pages == (("fine",),)


def test_text_beyond_ascii_crosses_from_the_child_unchanged() -> None:
    data = pdf_of([["café crème"]])
    in_process = extract(data, MAX_PDF_CHARS).pages

    assert any(not char.isascii() for char in in_process[0])
    assert pdf_text(data).pages == ((in_process[0],),)


def test_text_past_the_limit_is_left_unread_and_says_so() -> None:
    pages = [["x" * 30], ["y" * 30], ["z" * 30]]

    text = pdf_text(pdf_of(pages), max_chars=45)

    assert text.pages == (("x" * 30,), ("y" * 15,))
    assert (
        read_pdf(text, PATH).note == "read the first 2 of 3 pages: over 45 characters"
    )


async def test_an_indexed_pdf_is_found_by_its_words_and_cited_by_page(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "report.pdf").write_bytes(
        pdf_of([["summary of findings"], ["the kestrel nests", "on the roof"]])
    )
    (root / "memo.pdf").write_bytes(pdf_of([["a heron waits"]]))
    (root / "scan.pdf").write_bytes(pdf_of([[]]))
    db = tmp_path / "knowledge.db"
    knowledge = await opened(db)
    await knowledge.add(root)
    await knowledge.index()

    words = Variant(Side.WORDS)
    kestrel = await knowledge.search("kestrel", variant=words)
    heron = await knowledge.search("heron", variant=words)

    assert citations(kestrel) == ["notes/report.pdf:p.2:1-2"]
    assert citations(heron) == ["notes/memo.pdf:p.1:1"]
    assert indexed(db)["scan.pdf"] == (f"page 1 holds no text {SCANNED}", ())
