"""Texts as vectors of their meaning, searched exactly.

Every vector is compared with the query in one matrix product. On a laptop
CPU that took about a millisecond at 10,000 vectors of 384 numbers and
about seven at 50,000, while embedding the query itself takes 3 to 12, so
until a store holds tens of thousands of texts an exact search costs less
than the question it answers, and it is exactly right. The HNSW index in
:mod:`synthia.retrieval.hnsw` is the way past that size.

Each vector keeps a time (a remembered turn's), so a search can be limited
to a range of days as the word search is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator
    from datetime import datetime

    from numpy.typing import NDArray

type Vectors = NDArray[np.float32]

_FIRST_CAPACITY: Final = 256
# Similarities computed at once while pairing: 4 MiB of float32.
_PAIR_BLOCK_COSINES: Final = 1 << 20
_MICROSECONDS: Final = 1_000_000
_EARLIEST: Final = np.iinfo(np.int64).min
_LATEST: Final = np.iinfo(np.int64).max


class VectorError(ValueError):
    """A vector that does not have the set's number of dimensions."""


def _microseconds(at: datetime) -> int:
    return round(at.timestamp() * _MICROSECONDS)


@dataclass(frozen=True, slots=True)
class Similarities:
    """The cosine similarity of a query to each vector in a range, by id."""

    ids: NDArray[np.int64]
    cosines: Vectors

    def nearest(self, count: int) -> dict[int, float]:
        """Return the ids of the ``count`` most similar vectors and their similarity.

        Every vector as similar as the ``count``-th is returned too, so a tie
        at the cut can return more than ``count``, and which vectors return
        never depends on the order they are held in. ``count`` 0 returns none.

        Raises:
            ValueError: If ``count`` is below 0.
        """
        if count < 0:
            message = f"count={count} is below 0"
            raise ValueError(message)
        if count == 0:
            return {}
        if count >= len(self.ids):
            return self._of(np.arange(len(self.ids)))
        cut = np.partition(self.cosines, -count)[-count]
        return self._of(np.flatnonzero(self.cosines >= cut))

    def of(self, ids: Collection[int]) -> dict[int, float]:
        """Return the similarity of each id in ``ids`` that is in the range."""
        wanted = np.fromiter(ids, np.int64, len(ids))
        return self._of(np.flatnonzero(np.isin(self.ids, wanted)))

    def _of(self, rows: NDArray[np.intp]) -> dict[int, float]:
        return dict(
            zip(self.ids[rows].tolist(), self.cosines[rows].tolist(), strict=True)
        )


class VectorSet:
    """Unit vectors known by id, each with a time."""

    def __init__(self, dimensions: int) -> None:
        """Start empty, for vectors of ``dimensions`` numbers."""
        self.dimensions = dimensions
        self._ids = np.zeros(_FIRST_CAPACITY, np.int64)
        self._ats = np.zeros(_FIRST_CAPACITY, np.int64)
        self._vectors: Vectors = np.zeros((_FIRST_CAPACITY, dimensions), np.float32)
        self._rows: dict[int, int] = {}

    def __len__(self) -> int:
        """Return how many vectors are held."""
        return len(self._rows)

    def __contains__(self, id_: object) -> bool:
        """Return whether a vector is held for ``id_``."""
        return id_ in self._rows

    def __iter__(self) -> Iterator[int]:
        """Iterate over the ids of the held vectors."""
        return iter(self._rows)

    def add(self, id_: int, at: datetime, vector: Vectors) -> None:
        """Hold ``vector`` for ``id_`` from ``at``, replacing any before.

        Raises:
            VectorError: If ``vector`` does not have :attr:`dimensions` numbers.
        """
        if vector.shape != (self.dimensions,):
            message = f"a vector of shape {vector.shape}, not ({self.dimensions},)"
            raise VectorError(message)
        row = self._rows.get(id_)
        if row is None:
            row = len(self._rows)
            if row == len(self._ids):
                self._grow()
            self._rows[id_] = row
        self._ids[row] = id_
        self._ats[row] = _microseconds(at)
        self._vectors[row] = vector

    def remove(self, id_: int) -> bool:
        """Let go of the vector for ``id_``; False if none was held."""
        row = self._rows.pop(id_, None)
        if row is None:
            return False
        last = len(self._rows)
        if row != last:
            moved = int(self._ids[last])
            self._ids[row] = moved
            self._ats[row] = self._ats[last]
            self._vectors[row] = self._vectors[last]
            self._rows[moved] = row
        return True

    def close_pairs(self, at_least: float) -> list[tuple[int, int]]:
        """Return each pair of held ids at least ``at_least`` similar, closest first.

        Pairs equally close come in the order their vectors are held. Time
        grows with the square of the vectors held; memory stays near one
        block of ``_PAIR_BLOCK_COSINES`` similarities plus the pairs found.
        """
        held = self._vectors[: len(self._rows)]
        count = len(held)
        step = max(1, _PAIR_BLOCK_COSINES // max(count, 1))
        firsts: list[NDArray[np.intp]] = []
        seconds: list[NDArray[np.intp]] = []
        cosines: list[Vectors] = []
        for start in range(0, count, step):
            block = held[start : start + step] @ held[start:].T
            rows, columns = np.nonzero(block >= at_least)
            after = columns > rows
            rows, columns = rows[after], columns[after]
            firsts.append(start + rows)
            seconds.append(start + columns)
            cosines.append(block[rows, columns])
        if not cosines:
            return []
        first, second = np.concatenate(firsts), np.concatenate(seconds)
        order = np.argsort(-np.concatenate(cosines), kind="stable")
        ids = self._ids
        return [(int(ids[first[i]]), int(ids[second[i]])) for i in order]

    def similarities(
        self,
        query: Vectors,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> Similarities:
        """Return each vector's similarity to ``query``, from ``since`` up to ``until``.

        Both are unit vectors, so their dot product is their cosine similarity.
        """
        count = len(self._rows)
        start = _EARLIEST if since is None else _microseconds(since)
        end = _LATEST if until is None else _microseconds(until)
        ats = self._ats[:count]
        rows = np.flatnonzero((ats >= start) & (ats < end))
        return Similarities(self._ids[rows], self._vectors[rows] @ query)

    def _grow(self) -> None:
        self._ids = np.concatenate([self._ids, np.zeros_like(self._ids)])
        self._ats = np.concatenate([self._ats, np.zeros_like(self._ats)])
        self._vectors = np.concatenate([self._vectors, np.zeros_like(self._vectors)])
