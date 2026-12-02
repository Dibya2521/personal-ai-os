"""Which screenshots are worth looking at: the ones where enough of the screen changed.

The screen is cut into square blocks. A block has changed when any of its
pixels differs from the reference, the last screenshot the gate let through.
Measuring against that, not against the previous screenshot, lets slow edits
such as typing add up until they count, while an animation confined to a
small area, such as a spinner, never does. GDI copies are lossless, so the
comparison is exact: there is no codec noise to absorb.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from synthia.vision.screen import Region

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from synthia.vision.screen import Screenshot

BLOCK_PX: Final = 16
DEFAULT_MIN_CHANGED: Final = 0.01
"""1 % of the blocks. Measured on a 3840x1080 desktop of two monitors: a
typed line 0.49 %, two lines 0.74 %, a dialog 6.25 %, while a strip that
animates nonstop never reached it in 8 offers. One monitor alone doubles
each share."""


@dataclass(frozen=True, slots=True)
class Change:
    """A screenshot the gate let through, and how much of it is new.

    ``changed`` is the share of blocks that differ from the reference, 1.0 for
    the first screenshot or one of another region. ``bounds`` encloses every
    changed block, in desktop pixels, clipped to the screenshot.
    """

    changed: float
    bounds: Region


def changed_blocks(
    before: NDArray[np.uint8], after: NDArray[np.uint8]
) -> NDArray[np.bool_]:
    """Which ``BLOCK_PX`` blocks of two equal-shape RGB images differ in any pixel.

    Edge blocks may be narrower or shorter than ``BLOCK_PX``.
    """
    if before.shape != after.shape:
        msg = f"images of different shapes: {before.shape=}, {after.shape=}"
        raise ValueError(msg)
    height, width, channels = after.shape
    differs: NDArray[np.bool_] = np.not_equal(before, after).reshape(
        height, width * channels
    )
    rows: NDArray[np.bool_] = np.logical_or.reduceat(
        differs, _starts(height, BLOCK_PX), axis=0
    )
    return np.logical_or.reduceat(
        rows, _starts(width * channels, BLOCK_PX * channels), axis=1
    )


def _starts(length: int, step: int) -> NDArray[np.intp]:
    return np.arange(0, length, step, dtype=np.intp)


def _bounds(blocks: NDArray[np.bool_], region: Region) -> Region:
    rows, columns = np.nonzero(blocks)
    top = int(rows.min()) * BLOCK_PX
    left = int(columns.min()) * BLOCK_PX
    bottom = min((int(rows.max()) + 1) * BLOCK_PX, region.height)
    right = min((int(columns.max()) + 1) * BLOCK_PX, region.width)
    return Region(
        left=region.left + left,
        top=region.top + top,
        width=right - left,
        height=bottom - top,
    )


class SceneGate:
    """Lets a screenshot through when enough changed since the last one let through."""

    def __init__(self, *, min_changed: float = DEFAULT_MIN_CHANGED) -> None:
        """Gate at ``min_changed``, the share of blocks in ``(0, 1]`` to change."""
        if not 0 < min_changed <= 1:
            msg = f"min_changed must be in (0, 1]: {min_changed=}"
            raise ValueError(msg)
        self._min_changed = min_changed
        self._reference: Screenshot | None = None

    def offer(self, shot: Screenshot) -> Change | None:
        """The change ``shot`` brings, or ``None`` when too little of it is new.

        A screenshot let through becomes the reference for the next ones.
        """
        reference = self._reference
        if reference is None or reference.region != shot.region:
            self._reference = shot
            return Change(changed=1.0, bounds=shot.region)
        blocks = changed_blocks(reference.pixels, shot.pixels)
        changed = float(blocks.mean())
        if changed < self._min_changed:
            return None
        self._reference = shot
        return Change(changed=changed, bounds=_bounds(blocks, shot.region))
