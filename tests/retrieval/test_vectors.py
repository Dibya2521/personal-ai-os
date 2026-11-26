import itertools
import math
import tracemalloc
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from synthia.retrieval.vectors import VectorError, VectorSet

MONDAY = datetime(2026, 9, 28, 9, 0, tzinfo=UTC)
DAY = timedelta(days=1)
HALF = 1 / math.sqrt(2)
PAIRING_PEAK_BYTES = 24 << 20


def unit(*numbers: float) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
    vector = np.array(numbers, np.float32)
    return vector / np.linalg.norm(vector)


@pytest.fixture
def three() -> VectorSet:
    vectors = VectorSet(3)
    vectors.add(1, MONDAY, unit(1, 0, 0))
    vectors.add(2, MONDAY + DAY, unit(0, 1, 0))
    vectors.add(3, MONDAY + 2 * DAY, unit(1, 1, 0))
    return vectors


def test_close_pairs_come_closest_first_and_stop_at_the_line() -> None:
    vectors = VectorSet(2)
    vectors.add(1, MONDAY, unit(1, 0))
    vectors.add(2, MONDAY, unit(0.8, 0.6))
    vectors.add(3, MONDAY, unit(0.6, 0.8))

    assert vectors.close_pairs(0.7) == [(2, 3), (1, 2)]
    assert vectors.close_pairs(0.0) == [(2, 3), (1, 2), (1, 3)]
    assert vectors.close_pairs(0.97) == []
    vectors.remove(2)
    assert vectors.close_pairs(0.0) == [(1, 3)]
    vectors.remove(3)
    assert vectors.close_pairs(0.0) == []


def random_set(
    count: int, dim: int, seed: int
) -> tuple[VectorSet, np.ndarray[tuple[int, int], np.dtype[np.float32]]]:
    rng = np.random.default_rng(seed)
    held = rng.standard_normal((count, dim)).astype(np.float32)
    held /= np.linalg.norm(held, axis=1, keepdims=True)
    held[count // 2] = held[0]
    held[count // 2 + 1] = held[0]
    vectors = VectorSet(dim)
    for id_, vector in enumerate(held):
        vectors.add(id_, MONDAY, vector)
    return vectors, held


def test_close_pairs_across_blocks_match_every_pair_compared_at_once() -> None:
    # 1,100 vectors pair in two blocks of rows; three identical vectors tie at 1.0.
    vectors, held = random_set(1100, 8, seed=1)
    rows, columns = np.triu_indices(len(held), k=1)
    cosines = (held @ held.T)[rows, columns]
    close = np.flatnonzero(cosines >= 0.8)
    close = close[np.argsort(-cosines[close], kind="stable")]

    pairs = vectors.close_pairs(0.8)

    assert pairs == [(int(rows[i]), int(columns[i])) for i in close]
    assert pairs[:3] == [(0, 550), (0, 551), (550, 551)]


def test_close_pairs_memory_stays_near_one_block() -> None:
    # Comparing all 4,000 at once peaked at 213.6 MiB of traced memory.
    vectors, _ = random_set(4000, 384, seed=2)
    tracemalloc.start()
    try:
        vectors.close_pairs(0.5)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < PAIRING_PEAK_BYTES


def test_a_pair_exactly_on_the_line_is_close() -> None:
    vectors = VectorSet(2)
    vectors.add(1, MONDAY, unit(1, 0))
    vectors.add(2, MONDAY, unit(0, 1))

    assert vectors.close_pairs(0.0) == [(1, 2)]


def test_the_nearest_come_with_their_cosine_similarity(three: VectorSet) -> None:
    found = three.similarities(unit(1, 0, 0)).nearest(2)

    assert found == pytest.approx({1: 1.0, 3: HALF})


def test_asking_for_more_than_are_held_returns_them_all(three: VectorSet) -> None:
    found = three.similarities(unit(0, 0, 1)).nearest(10)

    assert found == pytest.approx({1: 0.0, 2: 0.0, 3: 0.0})


def test_nearest_keeps_every_vector_tied_at_the_cut_in_any_held_order() -> None:
    # Against (1, 0) each cosine is the vector's first number, exactly: no sum
    # order or fused multiply can tell two equal vectors apart.
    rows = {1: unit(1, 0), 2: unit(1, 0), 6: unit(0, 1)}
    rows |= dict.fromkeys((3, 4, 5), unit(0.6, 0.8))
    chosen: set[frozenset[int]] = set()
    for order in itertools.permutations(rows):
        vectors = VectorSet(2)
        for id_ in order:
            vectors.add(id_, MONDAY, rows[id_])
        chosen.add(frozenset(vectors.similarities(unit(1, 0)).nearest(3)))

    assert chosen == {frozenset({1, 2, 3, 4, 5})}


def test_nearest_keeps_a_tie_after_removals_reorder_the_rows() -> None:
    vectors = VectorSet(2)
    for id_ in range(1, 101):
        vectors.add(id_, MONDAY, unit(1, 1))
    for id_ in range(1, 11):
        vectors.remove(id_)

    found = vectors.similarities(unit(1, 0)).nearest(50)

    assert sorted(found) == list(range(11, 101))


def test_nearest_of_none_is_empty_and_below_none_is_refused(
    three: VectorSet,
) -> None:
    near = three.similarities(unit(1, 0, 0))

    assert near.nearest(0) == {}
    assert VectorSet(3).similarities(unit(1, 0, 0)).nearest(0) == {}
    with pytest.raises(ValueError, match=r"^count=-1 is below 0$"):
        near.nearest(-1)


def test_only_turns_inside_the_dates_are_compared(three: VectorSet) -> None:
    middle = three.similarities(
        unit(1, 0, 0), since=MONDAY + DAY, until=MONDAY + 2 * DAY
    )
    from_tuesday = three.similarities(unit(1, 0, 0), since=MONDAY + DAY)

    assert middle.nearest(3) == pytest.approx({2: 0.0})
    assert from_tuesday.nearest(3) == pytest.approx({2: 0.0, 3: HALF})


def test_named_turns_are_scored_when_they_are_in_range(three: VectorSet) -> None:
    found = three.similarities(unit(0, 1, 0), until=MONDAY + 2 * DAY).of({2, 3, 99})

    assert found == pytest.approx({2: 1.0})


def test_a_removed_vector_is_never_found_and_the_rest_still_are(
    three: VectorSet,
) -> None:
    assert three.remove(1)
    assert not three.remove(1)

    found = three.similarities(unit(1, 0, 0)).nearest(3)

    assert found == pytest.approx({2: 0.0, 3: HALF})
    assert (len(three), 1 in three, 3 in three) == (2, False, True)
    assert sorted(three) == [2, 3]


def test_the_vector_moved_into_a_removed_place_can_be_removed_too(
    three: VectorSet,
) -> None:
    three.remove(1)
    three.remove(3)

    assert three.similarities(unit(0, 1, 0)).nearest(3) == pytest.approx({2: 1.0})


def test_the_newest_vector_can_be_removed_and_a_new_one_takes_its_place(
    three: VectorSet,
) -> None:
    three.remove(3)
    three.add(4, MONDAY, unit(0, 0, 1))

    found = three.similarities(unit(0, 0, 1)).nearest(3)

    assert found == pytest.approx({1: 0.0, 2: 0.0, 4: 1.0})


def test_adding_a_turn_again_replaces_its_vector_and_time(three: VectorSet) -> None:
    three.add(1, MONDAY + 5 * DAY, unit(0, 0, 1))

    found = three.similarities(unit(0, 0, 1), since=MONDAY + 3 * DAY).nearest(3)

    assert found == pytest.approx({1: 1.0})
    assert len(three) == 3


def test_many_vectors_match_a_plain_product_after_growing_and_removing() -> None:
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(600, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    held = VectorSet(8)
    for id_, vector in enumerate(vectors):
        held.add(id_, MONDAY, vector)
    for id_ in range(0, 600, 3):
        held.remove(id_)
    query = vectors[1]

    found = held.similarities(query).nearest(600)

    expected = {i: float(vectors[i] @ query) for i in range(600) if i % 3}
    # One matrix product sums float32 in another order than 600 dot products.
    assert found == pytest.approx(expected, abs=1e-6)


def test_a_vector_of_the_wrong_size_is_refused() -> None:
    with pytest.raises(VectorError, match=r"\(2,\), not \(3,\)"):
        VectorSet(3).add(1, MONDAY, unit(1, 0))
