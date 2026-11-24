"""PDF files as text: the lines pypdf extracts, one page of lines per PDF page.

pypdf runs in a child process with a time limit. A PDF of a few kilobytes can
hold work for minutes (a form drawn thousands of times, one huge compressed
content stream that is parsed before any text comes out), and nothing inside
pypdf can be interrupted; killing the child is the one bound that always holds.
The child also stops collecting text at :data:`MAX_PDF_CHARS`.
"""

from __future__ import annotations

import io
import subprocess
import sys
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, ValidationError

from synthia.knowledge.text import NEWLINE, Block, Outline, Text, UnreadableError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import PurePosixPath

# As much text as the largest text file the indexer reads (2 MiB).
MAX_PDF_CHARS: Final = 2_000_000
# A 300-page, 1.36 M character PDF took 11 s through the child on a loaded
# laptop, start-up included.
PDF_TIME_LIMIT_S: Final = 60.0
_NO_WINDOW: Final = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


class _Extracted(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    pages: tuple[str, ...] = ()
    total: int = 0
    unreadable: str | None = None


def pdf_text(
    data: bytes,
    *,
    time_limit_s: float = PDF_TIME_LIMIT_S,
    max_chars: int = MAX_PDF_CHARS,
) -> Text:
    """Decode a PDF into the text of each of its pages, in a time-limited child.

    Raises:
        UnreadableError: If the file is encrypted, even when an empty password
            opens it, pypdf cannot parse it, or extraction runs over
            ``time_limit_s``.
    """
    command = [sys.executable, "-I", "-m", __name__, str(max_chars)]
    try:
        done = subprocess.run(  # noqa: S603 - our own interpreter and module
            command,
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=time_limit_s,
            check=False,
            creationflags=_NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        message = f"not read: text extraction ran over {time_limit_s:g} s"
        raise UnreadableError(message) from None
    if done.returncode != 0:
        message = f"text extraction failed: exit code {done.returncode}"
        raise UnreadableError(message)
    try:
        extracted = _Extracted.model_validate_json(done.stdout)
    except ValidationError:
        message = "text extraction failed: its answer could not be read"
        raise UnreadableError(message) from None
    if extracted.unreadable is not None:
        raise UnreadableError(extracted.unreadable)
    pages = tuple(tuple(NEWLINE.split(page)) for page in extracted.pages)
    cut = ""
    if len(pages) < extracted.total:
        cut = (
            f"read the first {len(pages)} of {extracted.total} pages: "
            f"over {max_chars:,} characters"
        )
    return Text(pages, cut=cut)


def extract(data: bytes, max_chars: int) -> _Extracted:
    """Return the text of each page of ``data``, stopping at ``max_chars``."""
    # pypdf takes longer to import than the indexer, so only a PDF pays for it.
    from pypdf import PdfReader  # noqa: PLC0415
    from pypdf.errors import PyPdfError  # noqa: PLC0415

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            return _Extracted(unreadable="encrypted: not read")
        total = len(reader.pages)
        pages: list[str] = []
        left = max_chars
        for page in reader.pages:
            text = page.extract_text()
            pages.append(text[:left])
            left -= len(text)
            if left <= 0:
                break
        return _Extracted(pages=tuple(pages), total=total)
    except PyPdfError as error:
        return _Extracted(unreadable=f"not a PDF pypdf can read: {error}")


def read_pdf(text: Text, path: PurePosixPath) -> Outline:
    """Return each page holding text as one block, under the file name.

    Pages are numbered from 1 even in a one-page PDF, so every citation names
    its page. The note names the pages with no text: pypdf reads none from a
    scanned page, which is an image.
    """
    written: list[int] = []
    blank: list[int] = []
    for number in range(1, len(text.pages) + 1):
        holds_text = any(line.strip() for line in text.lines(number))
        (written if holds_text else blank).append(number)
    blocks = tuple(
        Block(page, 1, len(text.lines(page)), (), unit)
        for unit, page in enumerate(written)
    )
    note = "; ".join(part for part in (_blank_note(blank), text.cut) if part)
    return Outline(path.name, blocks, note=note)


def _blank_note(pages: Sequence[int]) -> str:
    if not pages:
        return ""
    if len(pages) == 1:
        return f"page {pages[0]} holds no text (scanned or images only)"
    numbers = ", ".join(map(str, pages))
    return f"pages {numbers} hold no text (scanned or images only)"


def main() -> int:
    """Read a PDF from stdin and write its pages as JSON to stdout."""
    max_chars = int(sys.argv[1])
    # Bytes: in isolated mode the pipe's text encoding is the locale's, not UTF-8.
    answer = extract(sys.stdin.buffer.read(), max_chars).model_dump_json()
    sys.stdout.buffer.write(answer.encode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
