from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from src.risk.market_config import Exchange, load_market_config
from src.risk.sebi_guard import (
    Intent,
    LiveSession,
    OrderRequest,
    RejectReason,
    SebiGuard,
    Side,
    live_preflight,
)
from src.risk.session_calendar import IST, SessionPhase, is_us_dst, session_phase, square_off_due

D = Decimal
R = RejectReason
INST = load_market_config().instruments
GOLD = OrderRequest(INST["GOLDTEN"], Side.BUY, Intent.ENTRY, "LIMIT", 1, D(120000))
EQ = OrderRequest(INST["NSE_EQ_GENERIC"], Side.BUY, Intent.ENTRY, "LIMIT", 1, D("100.05"))
NOW = datetime(2026, 7, 1, 11, 0, tzinfo=IST)
SUMMER, WINTER = date(2026, 7, 1), date(2026, 12, 2)
NO_HOLIDAYS: dict[Exchange, frozenset[date]] = {e: frozenset() for e in Exchange}


def at(day: date, clock: str) -> datetime:
    return datetime.fromisoformat(f"{day}T{clock}").replace(tzinfo=IST)


def reason(order: OrderRequest, now: datetime = NOW) -> RejectReason | None:
    decision = SebiGuard().validate(order, now)
    assert decision.approved is (decision.reason is None)
    return decision.reason


@pytest.mark.parametrize("kind", ["MARKET", "IOC", "SL_MARKET", "limit", "", None])
def test_order_type_rejected(kind: Any) -> None:
    assert reason(replace(GOLD, order_type=kind)) is R.ORDER_TYPE_FORBIDDEN


@pytest.mark.parametrize("tif", ["IOC", "FOK", ""])
def test_time_in_force_rejected(tif: str) -> None:
    assert reason(replace(GOLD, time_in_force=tif)) is R.TIME_IN_FORCE_FORBIDDEN


def test_limit_and_sl_limit_accepted() -> None:
    assert reason(GOLD) is None
    assert reason(EQ) is None
    assert reason(replace(GOLD, order_type="SL_LIMIT", trigger_price=D(119990))) is None


@pytest.mark.parametrize("price", ["100.01", "100.051", "0.04"])
def test_tick_rejected(price: str) -> None:
    assert reason(replace(EQ, price=D(price))) is R.TICK_MISALIGNED
    sl = replace(EQ, order_type="SL_LIMIT", trigger_price=D(price))
    assert reason(sl) is R.TICK_MISALIGNED


@pytest.mark.parametrize("price", [100.05, 100, "100", D(0), D(-1), D("NaN"), D("Infinity")])
def test_price_rejected(price: Any) -> None:
    assert reason(replace(EQ, price=price)) is R.INVALID_PRICE


def test_unrepresentable_price_fails_closed() -> None:
    assert reason(replace(EQ, price=D("1e40"))) is R.INTERNAL_ERROR


@pytest.mark.parametrize("qty", [0, -1, True, 1.0, D(1)])
def test_quantity_rejected(qty: Any) -> None:
    assert reason(replace(GOLD, qty_lots=qty)) is R.INVALID_QUANTITY


def test_trigger_rules() -> None:
    sl = replace(GOLD, order_type="SL_LIMIT")
    assert reason(sl) is R.INVALID_TRIGGER
    assert reason(replace(GOLD, trigger_price=D(1))) is R.INVALID_TRIGGER
    assert reason(replace(sl, trigger_price=D(120001))) is R.INVALID_TRIGGER
    sell = replace(sl, side=Side.SELL)
    assert reason(replace(sell, trigger_price=D(119999))) is R.INVALID_TRIGGER
    assert reason(replace(sell, trigger_price=D(120001))) is None


def test_bad_inputs_fail_closed() -> None:
    bad: Any = None
    assert reason(bad) is R.INVALID_INPUT
    assert reason(replace(GOLD, side=bad)) is R.INVALID_INPUT
    assert reason(GOLD, NOW.replace(tzinfo=None)) is R.INVALID_INPUT
    assert reason(GOLD, bad) is R.INVALID_INPUT


def test_rate_limit_sliding_window() -> None:
    guard = SebiGuard()
    for i in range(5):
        assert guard.validate(GOLD, NOW + timedelta(milliseconds=100 * i)).approved
    for ms in (500, 999, 1000):
        assert guard.validate(GOLD, NOW + timedelta(milliseconds=ms)).reason is R.RATE_LIMIT
    assert guard.validate(EQ, NOW).approved  # per-exchange budget
    assert guard.validate(GOLD, NOW + timedelta(milliseconds=1001)).approved
    assert guard.validate(GOLD, NOW + timedelta(milliseconds=1002)).reason is R.RATE_LIMIT


def test_rate_limit_applies_to_exits_and_invalid_orders_use_no_slot() -> None:
    guard = SebiGuard()
    for _ in range(10):
        assert not guard.validate(replace(GOLD, order_type="MARKET"), NOW).approved
    for _ in range(5):
        assert guard.validate(replace(GOLD, intent=Intent.EXIT), NOW).approved
    assert guard.validate(replace(GOLD, intent=Intent.EXIT), NOW).reason is R.RATE_LIMIT


def test_clock_regression_rejected() -> None:
    guard = SebiGuard()
    guard.validate(GOLD, NOW)
    assert guard.validate(GOLD, NOW - timedelta(seconds=5)).reason is R.CLOCK_REGRESSION


@pytest.mark.parametrize("cap", [0, 6, 10, True])
def test_cap_cannot_be_loosened(cap: int) -> None:
    with pytest.raises(ValueError, match="max_orders_per_second"):
        SebiGuard(max_orders_per_second=cap)


SESSIONS = [
    (EQ, SUMMER, "09:14:59", R.MARKET_CLOSED, R.MARKET_CLOSED),
    (EQ, SUMMER, "09:15:00", None, None),
    (EQ, SUMMER, "15:00:00", None, None),
    (EQ, SUMMER, "15:00:01", R.ENTRY_CUTOFF, None),
    (EQ, SUMMER, "15:09:59", R.ENTRY_CUTOFF, None),
    (EQ, SUMMER, "15:10:00", R.FORCED_SQUARE_OFF, None),
    (EQ, SUMMER, "15:29:59", R.FORCED_SQUARE_OFF, None),
    (EQ, SUMMER, "15:30:00", R.MARKET_CLOSED, R.MARKET_CLOSED),
    (GOLD, SUMMER, "08:59:59", R.MARKET_CLOSED, R.MARKET_CLOSED),
    (GOLD, SUMMER, "23:00:00", None, None),
    (GOLD, SUMMER, "23:09:59", R.ENTRY_CUTOFF, None),
    (GOLD, SUMMER, "23:10:00", R.FORCED_SQUARE_OFF, None),
    (GOLD, SUMMER, "23:30:00", R.MARKET_CLOSED, R.MARKET_CLOSED),
    (GOLD, WINTER, "23:10:00", None, None),
    (GOLD, WINTER, "23:25:00", None, None),
    (GOLD, WINTER, "23:34:59", R.ENTRY_CUTOFF, None),
    (GOLD, WINTER, "23:35:00", R.FORCED_SQUARE_OFF, None),
    (GOLD, WINTER, "23:54:59", R.FORCED_SQUARE_OFF, None),
    (GOLD, WINTER, "23:55:00", R.MARKET_CLOSED, R.MARKET_CLOSED),
]


@pytest.mark.parametrize(("order", "day", "clock", "entry", "exit_"), SESSIONS)
def test_session_boundaries(
    order: OrderRequest,
    day: date,
    clock: str,
    entry: RejectReason | None,
    exit_: RejectReason | None,
) -> None:
    now = at(day, clock)
    assert reason(order, now) is entry
    assert reason(order, now.astimezone(UTC)) is entry
    assert reason(replace(order, intent=Intent.EXIT), now) is exit_
    due = entry in (R.FORCED_SQUARE_OFF, R.MARKET_CLOSED)
    assert square_off_due(order.spec.segment.exchange, now) is due


@pytest.mark.parametrize(
    ("day", "dst"),
    [
        (date(2026, 3, 6), False),  # US DST starts Sun 8 Mar 2026
        (date(2026, 3, 9), True),
        (date(2026, 10, 30), True),  # ends Sun 1 Nov 2026
        (date(2026, 11, 2), False),
        (date(2027, 3, 12), False),
        (date(2027, 3, 15), True),
    ],
)
def test_us_dst_transitions(day: date, dst: bool) -> None:
    assert is_us_dst(day) is dst
    expected = SessionPhase.FORCED_SQUARE_OFF if dst else SessionPhase.ENTRY_OPEN
    assert session_phase(Exchange.MCX, at(day, "23:10:00")) is expected


def test_weekend_and_holiday_closed() -> None:
    assert reason(EQ, at(date(2026, 7, 4), "11:00:00")) is R.MARKET_CLOSED
    guard = SebiGuard(holidays={Exchange.NSE: frozenset({SUMMER})})
    assert guard.validate(EQ, NOW).reason is R.MARKET_CLOSED
    assert guard.validate(GOLD, NOW).approved


LIVE = LiveSession("8.8.8.8", "token", NOW - timedelta(hours=2))


def live_reason(session: LiveSession | None) -> RejectReason | None:
    return SebiGuard(live=True, session=session, holidays=NO_HOLIDAYS).validate(GOLD, NOW).reason


@pytest.mark.parametrize(
    ("session", "expected"),
    [
        (LIVE, None),
        (None, R.STATIC_IP_MISSING),
        (replace(LIVE, static_ip=None), R.STATIC_IP_MISSING),
        (replace(LIVE, static_ip=""), R.STATIC_IP_MISSING),
        (replace(LIVE, static_ip="192.168.1.5"), R.STATIC_IP_MISSING),
        (replace(LIVE, static_ip="dynamic"), R.INVALID_INPUT),
        (replace(LIVE, session_token=None), R.SESSION_STALE),
        (replace(LIVE, session_token=" "), R.SESSION_STALE),
        (replace(LIVE, authenticated_at=None), R.SESSION_STALE),
        (replace(LIVE, authenticated_at=NOW - timedelta(days=1)), R.SESSION_STALE),
        (replace(LIVE, authenticated_at=NOW + timedelta(seconds=1)), R.SESSION_STALE),
        (replace(LIVE, authenticated_at=datetime(2026, 7, 1, 9, 0)), R.INVALID_INPUT),  # noqa: DTZ001
    ],
)
def test_live_preflight(session: LiveSession | None, expected: RejectReason | None) -> None:
    assert live_preflight(session, NOW) is expected
    assert live_reason(session) is expected


def test_session_freshness_uses_ist_date_not_utc() -> None:
    now = at(SUMMER, "09:30:00")
    auth = at(SUMMER, "00:30:00")  # previous UTC date, same IST date
    assert live_preflight(replace(LIVE, authenticated_at=auth.astimezone(UTC)), now) is None
    stale = at(SUMMER, "00:00:00") - timedelta(seconds=1)
    assert live_preflight(replace(LIVE, authenticated_at=stale), now) is R.SESSION_STALE


def test_live_needs_holiday_calendar_and_hides_token() -> None:
    guard = SebiGuard(live=True, session=LIVE)
    assert guard.validate(GOLD, NOW).reason is R.HOLIDAY_CALENDAR_MISSING
    assert "token'" not in repr(LIVE)


def test_no_float_in_decimal_order_path() -> None:
    assert isinstance(GOLD.price, Decimal)
    assert isinstance(GOLD.spec.tick_size, Decimal)
