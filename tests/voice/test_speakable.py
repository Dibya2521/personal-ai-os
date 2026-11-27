import time
from collections.abc import AsyncIterator, Sequence
from unittest.mock import patch

import pytest
from hypothesis import given
from hypothesis import strategies as st

from synthia.voice import speakable
from synthia.voice.speakable import MAX_SENTENCE_CHARS, Speakable, sentences


def spoken(text: str) -> list[str]:
    speakable = Speakable()
    return [*speakable.feed(text), *speakable.finish()]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It is late. Go home!", ["It is late.", "Go home!"]),
        ("Is it? Yes... maybe.", ["Is it?", "Yes...", "maybe."]),
        ('He said "stop." Then left.', ['He said "stop."', "Then left."]),
        ("Ask Dr. Rao, e.g. on Monday.", ["Ask Dr. Rao, e.g. on Monday."]),
        ("Read J. R. R. Tolkien.", ["Read J. R. R. Tolkien."]),
        ("Pi is 3.14 and v2.0 shipped.", ["Pi is 3.14 and v2.0 shipped."]),
        ("No. I said no.", ["No.", "I said no."]),
        ("no end mark", ["no end mark"]),
        ("# Steps\n1. Open it\n2. Save it", ["Steps", "Open it", "Save it"]),
        ("- one\n* two\n+ three", ["one", "two", "three"]),
        ("> quoted line", ["quoted line"]),
        ("Run:\n```bash\nrm -rf x. y\n```\nDone.", ["Run:", "Done."]),
        ("~~~\ncode\n~~~\nafter", ["after"]),
        ("Before.\n```\nnever closed. text", ["Before."]),
        ("See [the docs](https://x.org/a.b) now.", ["See the docs now."]),
        ("Look ![a chart](c.png) here.", ["Look here."]),
        ("Go to https://example.com/a.html.", ["Go to."]),
        ("Visit www.example.com today.", ["Visit today."]),
        ("It rose 4% [1][2] last year [3, 4].", ["It rose 4% last year."]),
        ("A note[^1] here.", ["A note here."]),
        ("This is **very** _important_ ~~not~~.", ["This is very important not."]),
        ("Run `synthia doctor` first.", ["Run synthia doctor first."]),
        ("Keep snake_case and 2 * 3.", ["Keep snake_case and 2 * 3."]),
        ("---\n\n```\n```\n", []),
        ("", []),
    ],
    ids=[
        "two",
        "question-ellipsis",
        "closing-quote",
        "abbreviations",
        "initials",
        "decimals",
        "no-is-a-word",
        "unterminated",
        "heading-numbered",
        "bullets",
        "quote",
        "fenced-code",
        "tilde-fence",
        "unclosed-fence",
        "link",
        "image",
        "address",
        "www",
        "citations",
        "footnote",
        "emphasis",
        "inline-code",
        "not-emphasis",
        "nothing-to-say",
        "empty",
    ],
)
def test_speakable_literal_cases(text: str, expected: list[str]) -> None:
    assert spoken(text) == expected


def test_a_sentence_comes_out_once_the_next_one_starts() -> None:
    speakable = Speakable()

    assert speakable.feed("Hello there.") == []
    assert speakable.feed(" How") == ["Hello there."]
    assert speakable.feed(" are you?") == []
    assert speakable.finish() == ["How are you?"]


def test_an_end_mark_at_the_end_of_a_piece_is_found_with_the_next_piece() -> None:
    speakable = Speakable()

    assert speakable.feed("A first sentence, long enough.") == []
    assert speakable.feed(" Then") == ["A first sentence, long enough."]
    assert speakable.feed(' more."') == []
    assert speakable.feed("\n") == ['Then more."']


def test_finish_starts_over_outside_a_code_block() -> None:
    speakable = Speakable()
    speakable.feed("```\ninside")
    speakable.finish()

    assert spoken("after") == ["after"]
    assert [*speakable.feed("after"), *speakable.finish()] == ["after"]


ANSWER_PARTS = st.lists(
    st.sampled_from(
        [
            "Dr. ",
            "Rao ",
            "said",
            ". ",
            "e.g. ",
            "3.14",
            "?",
            "!",
            " ",
            "\n",
            "# ",
            "- ",
            "12. ",
            "```",
            "~~~",
            "[1]",
            "[docs](https://x.org/a.b)",
            "https://x.org",
            "**",
            "_",
            "`",
            "word",
        ]
    ),
    max_size=40,
)


def split_and_whole(text: str, cuts: list[int]) -> tuple[list[str], list[str]]:
    pieces = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True)]
    speakable = Speakable()
    split = [sentence for piece in pieces for sentence in speakable.feed(piece)]
    return [*split, *speakable.finish()], spoken(text)


@given(parts=ANSWER_PARTS, data=st.data())
def test_the_sentences_do_not_depend_on_how_the_text_is_split(
    parts: list[str], data: st.DataObject
) -> None:
    text = "".join(parts)
    cuts = sorted(data.draw(st.sets(st.integers(0, len(text)), max_size=12)))

    split, whole = split_and_whole(text, cuts)

    assert split == whole


@given(parts=ANSWER_PARTS, data=st.data())
def test_long_sentences_are_cut_alike_however_the_text_is_split(
    parts: list[str], data: st.DataObject
) -> None:
    text = "".join(parts)
    cuts = sorted(data.draw(st.sets(st.integers(0, len(text)), max_size=12)))

    with patch.object(speakable, "MAX_SENTENCE_CHARS", 12):
        split, whole = split_and_whole(text, cuts)

    assert split == whole
    assert all(len(sentence) <= 12 for sentence in whole)


def test_a_long_run_of_end_marks_costs_time_in_proportion_to_its_length() -> None:
    # A search that may start at every mark of the run took 6.0 s of CPU for
    # 60,000 marks; starting only at the run's first mark, under 16 ms.
    start = time.process_time()

    spoken("?" * 60_000 + "x")

    assert time.process_time() - start < 0.3


def test_a_sentence_past_the_limit_is_given_out_in_parts_at_spaces() -> None:
    words = [f"word{n}" for n in range(500)]

    parts = spoken(" ".join(words) + ".")

    assert all(len(part) <= MAX_SENTENCE_CHARS for part in parts)
    assert len(parts) > 1
    assert " ".join(parts).removesuffix(".").split() == words


async def stream(pieces: Sequence[str]) -> AsyncIterator[str]:
    for piece in pieces:
        yield piece


async def test_sentences_yields_each_as_the_stream_completes_it() -> None:
    pieces = ["The first", " one. The", " second\nthe third"]

    assert [s async for s in sentences(stream(pieces))] == [
        "The first one.",
        "The second",
        "the third",
    ]
