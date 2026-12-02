"""Deterministic, fail-closed SEBI retail-algo order validator.

Share ONE SebiGuard per account: the rate limit is only as global as the instance.
"""

from __future__ import annotations

import ipaddress
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from threading import Lock

from src.risk.market_config import ContractSpec, Exchange, exact_decimal
from src.risk.session_calendar import SessionPhase, is_trading_day, session_phase, to_ist

HARD_MAX_ORDERS_PER_SECOND = 5
_WINDOW = timedelta(seconds=1)


class RejectReason(StrEnum):
    INVALID_INPUT = "INVALID_INPUT"
    ORDER_TYPE_FORBIDDEN = "ORDER_TYPE_FORBIDDEN"
    TIME_IN_FORCE_FORBIDDEN = "TIME_IN_FORCE_FORBIDDEN"
    INVALID_QUANTITY = "INVALID_QUANTITY"
    INVALID_PRICE = "INVALID_PRICE"
    TICK_MISALIGNED = "TICK_MISALIGNED"
    INVALID_TRIGGER = "INVALID_TRIGGER"
    MARKET_CLOSED = "MARKET_CLOSED"
    ENTRY_CUTOFF = "ENTRY_CUTOFF"
    FORCED_SQUARE_OFF = "FORCED_SQUARE_OFF"
    RATE_LIMIT = "RATE_LIMIT"
    CLOCK_REGRESSION = "CLOCK_REGRESSION"
    STATIC_IP_MISSING = "STATIC_IP_MISSING"
    SESSION_STALE = "SESSION_STALE"
    HOLIDAY_CALENDAR_MISSING = "HOLIDAY_CALENDAR_MISSING"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class Intent(StrEnum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"


@dataclass(frozen=True, slots=True)
class OrderRequest:
    spec: ContractSpec
    side: Side
    intent: Intent
    order_type: str
    qty_lots: int
    price: Decimal
    trigger_price: Decimal | None = None
    time_in_force: str = "DAY"


@dataclass(frozen=True, slots=True)
class LiveSession:
    static_ip: str | None = None
    session_token: str | None = field(default=None, repr=False)
    authenticated_at: datetime | None = None  # time of the daily TOTP login


@dataclass(frozen=True, slots=True)
class GuardDecision:
    approved: bool
    reason: RejectReason | None = None


def live_preflight(session: LiveSession | None, now: datetime) -> RejectReason | None:
    """None when live trading may proceed; otherwise the reason it may not."""
    try:
        today = to_ist(now).date()
        if session is None or not session.static_ip:
            return RejectReason.STATIC_IP_MISSING
        if not ipaddress.ip_address(session.static_ip).is_global:
            return RejectReason.STATIC_IP_MISSING
        token, auth = session.session_token, session.authenticated_at
        if not isinstance(token, str) or not token.strip() or auth is None:
            return RejectReason.SESSION_STALE
        if to_ist(auth).date() != today or auth > now:
            return RejectReason.SESSION_STALE
        return None
    except ValueError:
        return RejectReason.INVALID_INPUT


class SebiGuard:
    def __init__(
        self,
        *,
        live: bool = False,
        session: LiveSession | None = None,
        holidays: Mapping[Exchange, frozenset[date]] | None = None,
        max_orders_per_second: int = HARD_MAX_ORDERS_PER_SECOND,
    ) -> None:
        if not isinstance(live, bool):
            raise TypeError("live must be bool")
        if type(max_orders_per_second) is not int or not (
            1 <= max_orders_per_second <= HARD_MAX_ORDERS_PER_SECOND
        ):
            raise ValueError(f"max_orders_per_second must be 1..{HARD_MAX_ORDERS_PER_SECOND}")
        self._live = live
        self._session = session
        self._holidays = holidays
        self._cap = max_orders_per_second
        self._sent: dict[Exchange, deque[datetime]] = {e: deque() for e in Exchange}
        self._lock = Lock()

    def validate(self, order: OrderRequest, now: datetime) -> GuardDecision:
        """Approve or reject; an approval consumes one rate-limit slot."""
        try:
            with self._lock:
                reason = self._check(order, now)
        except Exception:
            reason = RejectReason.INTERNAL_ERROR
        return GuardDecision(reason is None, reason)

    def _check(self, order: OrderRequest, now: datetime) -> RejectReason | None:
        if not isinstance(order, OrderRequest) or not isinstance(order.spec, ContractSpec):
            return RejectReason.INVALID_INPUT
        if not isinstance(order.side, Side) or not isinstance(order.intent, Intent):
            return RejectReason.INVALID_INPUT
        if not isinstance(now, datetime) or now.utcoffset() is None:
            return RejectReason.INVALID_INPUT
        exchange = order.spec.segment.exchange
        return (
            self._check_live(exchange, now)
            or _check_order(order)
            or self._check_session(order.intent, exchange, now)
            or self._take_slot(exchange, now.astimezone(UTC))
        )

    def _check_live(self, exchange: Exchange, now: datetime) -> RejectReason | None:
        if not self._live:
            return None
        reason = live_preflight(self._session, now)
        if reason is None and (self._holidays is None or exchange not in self._holidays):
            return RejectReason.HOLIDAY_CALENDAR_MISSING
        if reason is None and not is_trading_day(
            to_ist(now).date(), (self._holidays or {}).get(exchange, frozenset())
        ):
            return RejectReason.MARKET_CLOSED
        return reason

    def _check_session(
        self, intent: Intent, exchange: Exchange, now: datetime
    ) -> RejectReason | None:
        holidays = (self._holidays or {}).get(exchange, frozenset())
        phase = session_phase(exchange, now, holidays)
        if phase is SessionPhase.CLOSED:
            return RejectReason.MARKET_CLOSED
        if intent is Intent.ENTRY:
            if phase is SessionPhase.FORCED_SQUARE_OFF:
                return RejectReason.FORCED_SQUARE_OFF
            if phase is SessionPhase.EXIT_ONLY:
                return RejectReason.ENTRY_CUTOFF
        return None

    def _take_slot(self, exchange: Exchange, now: datetime) -> RejectReason | None:
        sent = self._sent[exchange]
        if sent and now < sent[-1]:
            return RejectReason.CLOCK_REGRESSION
        # An order exactly 1 s old still counts: closed window, the stricter reading.
        while sent and now - sent[0] > _WINDOW:
            sent.popleft()
        if len(sent) >= self._cap:
            return RejectReason.RATE_LIMIT
        sent.append(now)
        return None


def _check_price(price: object, tick: Decimal) -> RejectReason | None:
    if not isinstance(price, Decimal) or not price.is_finite() or price <= 0:
        return RejectReason.INVALID_PRICE
    with exact_decimal():
        return RejectReason.TICK_MISALIGNED if price % tick != 0 else None


def _check_order(order: OrderRequest) -> RejectReason | None:
    if order.order_type not in ("LIMIT", "SL_LIMIT"):
        return RejectReason.ORDER_TYPE_FORBIDDEN
    if order.time_in_force != "DAY":
        return RejectReason.TIME_IN_FORCE_FORBIDDEN
    if type(order.qty_lots) is not int or order.qty_lots <= 0:
        return RejectReason.INVALID_QUANTITY
    tick = order.spec.tick_size
    if reason := _check_price(order.price, tick):
        return reason
    trigger = order.trigger_price
    if order.order_type == "LIMIT":
        return None if trigger is None else RejectReason.INVALID_TRIGGER
    if trigger is None:
        return RejectReason.INVALID_TRIGGER
    if reason := _check_price(trigger, tick):
        return reason
    crossed = order.price < trigger if order.side is Side.BUY else order.price > trigger
    return RejectReason.INVALID_TRIGGER if crossed else None
