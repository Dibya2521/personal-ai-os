import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from synthia.gateway.budget import BudgetBusyError, BudgetExhaustedError, BudgetLedger

IST = timezone(timedelta(hours=5, minutes=30))


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def ledger_at(path: Path, now: datetime, cap: int = 3) -> tuple[BudgetLedger, Clock]:
    clock = Clock(now)
    return BudgetLedger(path, {"openrouter": cap}, clock=clock), clock


async def test_claims_count_down_the_budget(tmp_path: Path) -> None:
    ledger, _ = ledger_at(
        tmp_path / "db" / "gateway.db", datetime(2026, 9, 23, 10, tzinfo=UTC)
    )

    first = await ledger.claim("openrouter")
    second = await ledger.claim("openrouter")
    status = await ledger.status("openrouter")

    assert (first.used, first.remaining) == (1, 2)
    assert (second.used, second.remaining) == (2, 1)
    assert (status.day, status.used, status.cap) == ("2026-09-23", 2, 3)


async def test_the_claim_past_the_cap_is_refused_and_takes_nothing(
    tmp_path: Path,
) -> None:
    ledger, _ = ledger_at(
        tmp_path / "gateway.db", datetime(2026, 9, 23, 22, 15, tzinfo=UTC)
    )
    for _ in range(3):
        await ledger.claim("openrouter")

    with pytest.raises(BudgetExhaustedError) as caught:
        await ledger.claim("openrouter")

    assert caught.value.resets_at == datetime(2026, 9, 24, tzinfo=UTC)
    assert "resets at 2026-09-24 00:00 UTC" in str(caught.value)
    assert not caught.value.retryable
    assert (await ledger.status("openrouter")).used == 3


async def test_request_fifty_one_is_refused_with_the_real_cap(tmp_path: Path) -> None:
    ledger, _ = ledger_at(
        tmp_path / "gateway.db", datetime(2026, 9, 23, tzinfo=UTC), cap=50
    )
    for _ in range(50):
        await ledger.claim("openrouter")

    with pytest.raises(BudgetExhaustedError, match="all 50 of today's"):
        await ledger.claim("openrouter")


async def test_a_zero_cap_refuses_everything(tmp_path: Path) -> None:
    ledger, _ = ledger_at(
        tmp_path / "gateway.db", datetime(2026, 9, 23, tzinfo=UTC), cap=0
    )

    with pytest.raises(BudgetExhaustedError):
        await ledger.claim("openrouter")
    assert (await ledger.status("openrouter")).remaining == 0


async def test_the_count_resets_at_utc_midnight_not_local_midnight(
    tmp_path: Path,
) -> None:
    before = datetime(2026, 9, 24, 5, 29, tzinfo=IST)  # 23:59 UTC on the 23rd
    ledger, clock = ledger_at(tmp_path / "gateway.db", before)
    for _ in range(3):
        await ledger.claim("openrouter")

    clock.now = datetime(
        2026, 9, 24, 0, 30, tzinfo=IST
    )  # local midnight passed, UTC day did not
    with pytest.raises(BudgetExhaustedError):
        await ledger.claim("openrouter")

    clock.now = datetime(2026, 9, 24, 5, 31, tzinfo=IST)  # 00:01 UTC on the 24th
    fresh = await ledger.claim("openrouter")
    assert (fresh.day, fresh.used) == ("2026-09-24", 1)


async def test_a_clock_that_jumps_back_does_not_restore_budget(tmp_path: Path) -> None:
    ledger, clock = ledger_at(
        tmp_path / "gateway.db", datetime(2026, 9, 23, 12, tzinfo=UTC)
    )
    for _ in range(3):
        await ledger.claim("openrouter")

    clock.now = datetime(2026, 9, 23, 1, tzinfo=UTC)

    with pytest.raises(BudgetExhaustedError):
        await ledger.claim("openrouter")


async def test_the_count_survives_a_restart(tmp_path: Path) -> None:
    now = datetime(2026, 9, 23, tzinfo=UTC)
    first, _ = ledger_at(tmp_path / "gateway.db", now)
    await first.claim("openrouter")
    await first.claim("openrouter")

    reopened, _ = ledger_at(tmp_path / "gateway.db", now)

    assert (await reopened.status("openrouter")).used == 2


async def test_providers_have_separate_budgets(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "gateway.db", {"openrouter": 1, "other": 5})
    await ledger.claim("openrouter")

    assert (await ledger.claim("other")).used == 1
    with pytest.raises(KeyError):
        await ledger.claim("unconfigured")


def test_a_negative_cap_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="negative"):
        BudgetLedger(tmp_path / "gateway.db", {"openrouter": -1})


async def test_a_reported_cap_replaces_the_given_one_and_survives_a_restart(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 10, 2, tzinfo=UTC)
    ledger, _ = ledger_at(tmp_path / "gateway.db", now, cap=50)

    await ledger.set_cap("openrouter", 1000)
    reopened, _ = ledger_at(tmp_path / "gateway.db", now, cap=50)

    assert (await ledger.status("openrouter")).cap == 1000
    assert (await reopened.claim("openrouter")).remaining == 999


async def test_a_cap_reported_to_one_ledger_holds_in_another_on_the_same_file(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 10, 2, tzinfo=UTC)
    chat, _ = ledger_at(tmp_path / "gateway.db", now, cap=2)
    report, _ = ledger_at(tmp_path / "gateway.db", now, cap=2)
    await chat.claim("openrouter")

    await report.set_cap("openrouter", 1)

    with pytest.raises(BudgetExhaustedError, match="all 1 of"):
        await chat.claim("openrouter")


async def test_a_reported_cap_must_be_valid_and_for_a_known_provider(
    tmp_path: Path,
) -> None:
    ledger, _ = ledger_at(tmp_path / "gateway.db", datetime(2026, 10, 2, tzinfo=UTC))

    with pytest.raises(ValueError, match="negative"):
        await ledger.set_cap("openrouter", -1)
    with pytest.raises(KeyError):
        await ledger.set_cap("unconfigured", 10)
    assert (await ledger.status("openrouter")).cap == 3


async def test_concurrent_claims_never_exceed_the_cap(tmp_path: Path) -> None:
    ledger, _ = ledger_at(
        tmp_path / "gateway.db", datetime(2026, 9, 23, tzinfo=UTC), cap=50
    )

    results = await asyncio.gather(
        *(ledger.claim("openrouter") for _ in range(100)), return_exceptions=True
    )

    granted = [r for r in results if not isinstance(r, BaseException)]
    refused = [r for r in results if isinstance(r, BudgetExhaustedError)]
    assert (len(granted), len(refused)) == (50, 50)
    assert sorted(g.used for g in granted) == list(range(1, 51))


async def test_one_ledgers_claims_wait_their_turn_however_slow_the_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no busy wait at all, a claim that met another at SQLite would fail."""
    monkeypatch.setattr("synthia.gateway.budget.BUSY_TIMEOUT_S", 0.0)
    ledger, _ = ledger_at(
        tmp_path / "gateway.db", datetime(2026, 9, 23, tzinfo=UTC), cap=50
    )

    results = await asyncio.gather(
        *(ledger.claim("openrouter") for _ in range(100)), return_exceptions=True
    )

    assert [r for r in results if isinstance(r, Exception)] == [
        r for r in results if isinstance(r, BudgetExhaustedError)
    ]
    assert sum(isinstance(r, BudgetExhaustedError) for r in results) == 50


def test_two_ledgers_on_one_file_share_the_cap_under_contention(
    tmp_path: Path,
) -> None:
    """Separate ledgers race as separate processes would: SQLite locks the file."""
    path = tmp_path / "gateway.db"
    now = datetime(2026, 9, 23, tzinfo=UTC)
    ledgers = [ledger_at(path, now, cap=120)[0] for _ in range(2)]

    def claim(index: int) -> str:
        try:
            asyncio.run(ledgers[index % 2].claim("openrouter"))
        except BudgetExhaustedError:
            return "exhausted"
        except BudgetBusyError:
            return "busy"
        return "granted"

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(claim, range(200)))

    # A claim that lost to the other ledger past the timeout took nothing, so
    # the cap is still reached as long as enough claims were left.
    granted = outcomes.count("granted")
    assert granted == min(120, 200 - outcomes.count("busy"))
    assert asyncio.run(ledgers[0].status("openrouter")).used == granted


def test_a_claim_another_process_keeps_locked_out_is_refused_and_takes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "gateway.db"
    ledger, _ = ledger_at(path, datetime(2026, 9, 23, tzinfo=UTC), cap=5)
    monkeypatch.setattr("synthia.gateway.budget.BUSY_TIMEOUT_S", 0.0)
    other = sqlite3.connect(path, isolation_level=None)
    try:
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(BudgetBusyError, match="openrouter budget stayed locked"):
            asyncio.run(ledger.claim("openrouter"))
    finally:
        other.close()

    assert asyncio.run(ledger.status("openrouter")).used == 0
