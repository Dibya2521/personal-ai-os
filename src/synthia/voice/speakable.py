"""Turn an answer that streams in as text into sentences worth speaking.

An answer is written to be read: it holds markdown marks, code blocks, links,
bare web addresses and citation marks like ``[2]``. Read aloud, each of those
is noise, so a code block is left out whole, a link keeps only its words, and
the marks, addresses and citations are dropped.

A sentence is given out as soon as the text after it shows that it ended, so
the first sentence can be spoken while the rest of the answer still streams.
It ends at ``.``, ``!`` or ``?`` followed by a space, unless the ``.`` closes
an abbreviation (``Dr.``, ``e.g.``) or an initial (``J.``), and at every line
end, so a heading, a list item or a table row is a unit of its own (a paragraph
wrapped over several lines is cut at each wrap). A sentence longer than
``MAX_SENTENCE_CHARS`` is given out in parts, each cut at its last space, so
the work for each piece of text stays bounded however the answer is written.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import AsyncIterable, AsyncIterator

LINE_LOOKAHEAD: Final = 16
"""Characters a line start needs before its mark is known: up to three spaces of
indent, then a heading's ``###### ``, a list number like ``123456789. `` or a
fence."""
MAX_SENTENCE_CHARS: Final = 1000
"""About 170 English words, over a minute of speech: longer than a written
sentence runs, and short enough that each piece costs little to search."""
END_MARKS: Final = ".!?\"')]"
"""What a sentence end is made of: the marks, then closing quotes and brackets."""
ABBREVIATIONS: Final = frozenset(
    {
        "approx",
        "cf",
        "dr",
        "e.g",
        "etc",
        "fig",
        "i.e",
        "inc",
        "jr",
        "ltd",
        "mr",
        "mrs",
        "ms",
        "prof",
        "sr",
        "st",
        "vs",
    }
)

FENCE: Final = re.compile(r"^ {0,3}(?:```|~~~)")
LINE_MARK: Final = re.compile(
    r"^ {0,3}(?:#{1,6}[ \t]|>[ \t]?|[-*+][ \t]|\d{1,9}[.)][ \t])"
)
SENTENCE_END: Final = re.compile(r"(?<![.!?])[.!?]++[\"')\]]*+(?=\s)")
IMAGE: Final = re.compile(r"!\[[^\[\]]*\]\([^()\s]*\)")
LINK: Final = re.compile(r"\[([^\[\]]*)\]\([^()\s]*\)")
CITATION: Final = re.compile(r"\[\^?\d+(?:\s*[,-]\s*\d+)*\]")
ADDRESS: Final = re.compile(r"(?:https?://|www\.)\S*")
ADDRESS_TRAIL: Final = ".,;:!?)]\"'"
"""Marks after an address that end the sentence around it, not the address."""
EMPHASIS: Final = re.compile(r"(?:\*+|~~|(?<!\w)_+)(?=\S)|(?<=\S)(?:\*+|~~|_+(?!\w))")
SPACE_BEFORE_MARK: Final = re.compile(r"\s+([.,;:!?])")


class Speakable:
    """Split text given piece by piece into sentences to speak."""

    def __init__(self) -> None:
        """Start before any text, at the start of a line, outside a code block."""
        self._reset()

    def _reset(self) -> None:
        self._pending = ""
        self._sentence = ""
        self._scanned = 0
        self._line_start = True
        self._in_code = False
        self._skip_line = False

    def feed(self, piece: str) -> list[str]:
        """Return the sentences ``piece`` completes, in order."""
        self._pending += piece
        done: list[str] = []
        while self._pending:
            if self._line_start:
                if "\n" not in self._pending and len(self._pending) < LINE_LOOKAHEAD:
                    break
                self._begin_line()
            end = self._pending.find("\n")
            text = self._pending if end < 0 else self._pending[:end]
            self._pending = "" if end < 0 else self._pending[end + 1 :]
            if not self._skip_line:
                self._sentence += text
                done += self._ended()
            if end < 0:
                break
            done += self._close()
            self._skip_line = False
            self._line_start = True
        return done

    def finish(self) -> list[str]:
        """Return what is left once the answer is complete, and start over.

        An unfinished code block is left out, as it would have been once closed.
        """
        done = self.feed("\n")
        self._reset()
        return done

    def _begin_line(self) -> None:
        if FENCE.match(self._pending):
            self._in_code = not self._in_code
            self._skip_line = True
        elif self._in_code:
            self._skip_line = True
        elif mark := LINE_MARK.match(self._pending):
            self._pending = self._pending[mark.end() :]
        self._line_start = False

    def _ended(self) -> list[str]:
        done: list[str] = []
        start = 0
        for end in SENTENCE_END.finditer(self._sentence, self._scanned):
            if _abbreviated(self._sentence[start : end.start()], end[0]):
                continue
            done += _parts(self._sentence[start : end.end()])
            start = end.end()
        self._sentence = self._sentence[start:]
        while len(self._sentence) > MAX_SENTENCE_CHARS:
            cut = _cut(self._sentence)
            done += _spoken(self._sentence[:cut])
            self._sentence = self._sentence[cut:]
        # Only a run of end marks at the very end can still become an end, once
        # the space after it arrives; the text before it never needs a new look.
        self._scanned = len(self._sentence.rstrip(END_MARKS))
        return done

    def _close(self) -> list[str]:
        done = _spoken(self._sentence)
        self._sentence = ""
        self._scanned = 0
        return done


async def sentences(pieces: AsyncIterable[str]) -> AsyncIterator[str]:
    """Yield each sentence to speak from an answer streamed as ``pieces``."""
    speakable = Speakable()
    async for piece in pieces:
        for sentence in speakable.feed(piece):
            yield sentence
    for sentence in speakable.finish():
        yield sentence


def _abbreviated(before: str, mark: str) -> bool:
    if not mark.startswith(".") or mark.rstrip("\"')]") != ".":
        return False
    words = before.rsplit(maxsplit=1)
    if not words:
        return False
    text = words[-1].lstrip("(\"'[")
    return text.casefold() in ABBREVIATIONS or (len(text) == 1 and text.isupper())


def _cut(text: str) -> int:
    space = text.rfind(" ", 1, MAX_SENTENCE_CHARS)
    return MAX_SENTENCE_CHARS if space < 0 else space


def _parts(text: str) -> list[str]:
    done: list[str] = []
    while len(text) > MAX_SENTENCE_CHARS:
        cut = _cut(text)
        done += _spoken(text[:cut])
        text = text[cut:]
    return done + _spoken(text)


def _trail(address: re.Match[str]) -> str:
    text = address[0]
    return text[len(text.rstrip(ADDRESS_TRAIL)) :]


def _spoken(text: str) -> list[str]:
    text = IMAGE.sub("", text)
    text = LINK.sub(r"\1", text)
    text = CITATION.sub("", text)
    text = ADDRESS.sub(_trail, text)
    text = EMPHASIS.sub("", text.replace("`", ""))
    text = SPACE_BEFORE_MARK.sub(r"\1", " ".join(text.split()))
    return [text] if any(c.isalnum() for c in text) else []
