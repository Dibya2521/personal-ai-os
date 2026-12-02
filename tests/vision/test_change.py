from __future__ import annotations

import numpy as np
import pytest

from synthia.vision.change import BLOCK_PX, Change, SceneGate, changed_blocks
from synthia.vision.screen import Region, Screenshot

# 10 x 8 blocks, the last row and column 4 px short, at a desktop offset.
REGION = Region(left=-100, top=50, width=9 * BLOCK_PX + 4, height=7 * BLOCK_PX + 4)


def _shot(pixels: np.ndarray, region: Region = REGION) -> Screenshot:
    return Screenshot(pixels=pixels, region=region, captured_ns=0)


def _blank(region: Region = REGION) -> np.ndarray:
    return np.full((region.height, region.width, 3), 200, dtype=np.uint8)


def _naive_blocks(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    rows = -(-before.shape[0] // BLOCK_PX)
    columns = -(-before.shape[1] // BLOCK_PX)
    out = np.zeros((rows, columns), dtype=bool)
    for r in range(rows):
        for c in range(columns):
            window = np.s_[
                r * BLOCK_PX : (r + 1) * BLOCK_PX, c * BLOCK_PX : (c + 1) * BLOCK_PX
            ]
            out[r, c] = bool(np.any(before[window] != after[window]))
    return out


def test_changed_blocks_agrees_with_a_block_by_block_loop() -> None:
    rng = np.random.default_rng(7)
    before = _blank()
    for _ in range(20):
        after = before.copy()
        ys = rng.integers(0, REGION.height, size=5)
        xs = rng.integers(0, REGION.width, size=5)
        channel = rng.integers(0, 3, size=5)
        after[ys, xs, channel] ^= 1

        assert np.array_equal(
            changed_blocks(before, after), _naive_blocks(before, after)
        )


def test_changed_blocks_sees_one_channel_of_one_pixel_in_a_short_edge_block() -> None:
    after = _blank()
    after[REGION.height - 1, REGION.width - 1, 2] = 201

    blocks = changed_blocks(_blank(), after)

    assert blocks.shape == (8, 10)
    assert blocks.sum() == 1
    assert blocks[7, 9]


def test_changed_blocks_refuses_images_of_different_shapes() -> None:
    with pytest.raises(ValueError, match=r"different shapes"):
        changed_blocks(_blank(), _blank()[:-1])


def test_the_first_screenshot_and_a_new_region_always_pass() -> None:
    gate = SceneGate()
    other = Region(left=0, top=0, width=32, height=32)

    assert gate.offer(_shot(_blank())) == Change(changed=1.0, bounds=REGION)
    assert gate.offer(_shot(_blank(other), other)) == Change(changed=1.0, bounds=other)


def test_an_unchanged_screen_is_held_back() -> None:
    gate = SceneGate()
    gate.offer(_shot(_blank()))

    assert gate.offer(_shot(_blank())) is None


def test_small_edits_add_up_against_the_last_screenshot_let_through() -> None:
    gate = SceneGate(min_changed=0.05)  # 4 of the 80 blocks
    gate.offer(_shot(_blank()))
    edited = _blank()
    for block in range(3):
        edited[5, block * BLOCK_PX] = 0
        assert gate.offer(_shot(edited.copy())) is None

    edited[5, 3 * BLOCK_PX] = 0
    change = gate.offer(_shot(edited.copy()))

    assert change == Change(
        changed=4 / 80,
        bounds=Region(left=-100, top=50, width=4 * BLOCK_PX, height=BLOCK_PX),
    )
    assert gate.offer(_shot(edited.copy())) is None


def test_an_animation_in_a_small_area_never_passes() -> None:
    gate = SceneGate(min_changed=0.05)
    gate.offer(_shot(_blank()))
    frame = _blank()

    for step in range(50):
        # One block of 80, against a threshold of 4: a spinner however long it turns.
        frame[18:30, 18:24] = step
        frame[18:30, 24:30] = 255 - step
        assert gate.offer(_shot(frame.copy())) is None


def test_bounds_reach_a_short_edge_block_and_stop_at_the_screenshot() -> None:
    gate = SceneGate(min_changed=0.01)
    gate.offer(_shot(_blank()))
    after = _blank()
    after[0, 0] = 0
    after[-1, -1] = 0

    change = gate.offer(_shot(after))

    assert change is not None
    assert change.bounds == REGION


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.01])
def test_gate_refuses_a_share_outside_zero_to_one(bad: float) -> None:
    with pytest.raises(ValueError, match=r"min_changed must be in \(0, 1\]"):
        SceneGate(min_changed=bad)
