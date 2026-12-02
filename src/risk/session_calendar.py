"""Pure NSE / MCX non-agri session phases in Asia/Kolkata; time is always injected."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum
from zoneinfo import ZoneInfo

from src.risk.market_config import Exchange, load_market_config

IST = ZoneInfo("Asia/Kolkata")
NEW_YORK = ZoneInfo("America/New_York")


class SessionPhase(StrEnum):
    CLOSED = "CLOSED"
    ENTRY_OPEN = "ENTRY_OPEN"
    EXIT_ONLY = "EXIT_ONLY"
    FORCED_SQUARE_OFF = "FORCED_SQUARE_OFF"


@dataclass(frozen=True, slots=True)
class SessionTimes:
    open: time
    entry_cutoff: time  # last instant at which an entry is allowed (inclusive)
    square_off: time
    close: time


_NSE = SessionTimes(time(9, 15), time(15, 0), time(15, 10), time(15, 30))


def to_ist(now: datetime) -> datetime:
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise ValueError("timestamp must be a timezone-aware datetime")
    return now.astimezone(IST)


def is_us_dst(session_date: date) -> bool:
    """US DST state during the MCX evening session (23:00 IST) of that date."""
    evening = datetime.combine(session_date, time(23, 0), IST).astimezone(NEW_YORK)
    return evening.dst() != timedelta(0)


def session_times(exchange: Exchange, session_date: date) -> SessionTimes:
    if exchange is Exchange.NSE:
        return _NSE
    square_off, close = (
        (time(23, 10), time(23, 30)) if is_us_dst(session_date) else (time(23, 35), time(23, 55))
    )
    lead = timedelta(minutes=load_market_config().mcx_entry_cutoff_minutes)
    cutoff = (datetime.combine(session_date, square_off, IST) - lead).time()
    return SessionTimes(time(9, 0), cutoff, square_off, close)


def is_trading_day(session_date: date, holidays: Collection[date] = ()) -> bool:
    return session_date.weekday() < 5 and session_date not in holidays


def session_phase(
    exchange: Exchange, now: datetime, holidays: Collection[date] = ()
) -> SessionPhase:
    local = to_ist(now)
    if not is_trading_day(local.date(), holidays):
        return SessionPhase.CLOSED
    times, t = session_times(exchange, local.date()), local.time()
    if t < times.open or t >= times.close:
        return SessionPhase.CLOSED
    if t >= times.square_off:
        return SessionPhase.FORCED_SQUARE_OFF
    return SessionPhase.EXIT_ONLY if t > times.entry_cutoff else SessionPhase.ENTRY_OPEN


def square_off_due(
    exchange: Exchange, now: datetime, holidays: Collection[date] = ()
) -> bool:
    """True whenever an intraday position must not exist (before open, after cutoff, shut)."""
    return session_phase(exchange, now, holidays) in (
        SessionPhase.CLOSED,
        SessionPhase.FORCED_SQUARE_OFF,
    )
