"""Backtest value types. Bars are float market data; every rupee amount is Decimal."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import Protocol

from src.risk.indian_costs import RoundTripCost
from src.risk.market_config import Broker, ContractSpec, Exchange, Segment, require_decimal
from src.risk.session_calendar import SessionTimes

BAR_LENGTH = timedelta(minutes=5)


def to_decimal(value: float) -> Decimal:
    """Shortest decimal text of a market-data float (never its binary expansion)."""
    return Decimal(str(value))


class Side(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"

    @property
    def sign(self) -> int:
        return 1 if self is Side.LONG else -1


class ExitReason(StrEnum):
    STOP = "STOP"
    TRAIL = "TRAIL"  # stopped after the trailing stop had ratcheted
    TARGET = "TARGET"
    SQUARE_OFF = "SQUARE_OFF"
    SESSION_END = "SESSION_END"  # data ended before square-off (half day or missing bars)


@dataclass(frozen=True, slots=True)
class Bar:
    ts: datetime  # bar open, IST
    open: float
    high: float
    low: float
    close: float
    volume: float

    @property
    def end(self) -> datetime:
        return self.ts + BAR_LENGTH


@dataclass(frozen=True, slots=True)
class Signal:
    """Decided at a bar's close. Distances are measured from the eventual fill price.

    Exactly one profit rule: a fixed target, or ``hold_to_close`` (no TP; run until stopped or
    squared off). ``trail_atr_mult`` x ``atr`` (frozen at the signal) optionally trails the best
    price since the fill, alongside either rule.
    """

    side: Side
    stop_distance: Decimal
    target_distance: Decimal | None = None
    target_price: Decimal | None = None
    hold_to_close: bool = False
    trail_atr_mult: Decimal | None = None
    atr: Decimal | None = None
    valid_until: datetime | None = None  # latest fill-bar open; later fills are cancelled

    def __post_init__(self) -> None:
        require_decimal("stop_distance", self.stop_distance)
        targets = [t for t in (self.target_distance, self.target_price) if t is not None]
        if len(targets) + self.hold_to_close != 1:
            raise ValueError(
                "exactly one of target_distance / target_price / hold_to_close is required"
            )
        for target in targets:
            require_decimal("target", target)
        if (self.trail_atr_mult is None) != (self.atr is None):
            raise ValueError("trail_atr_mult and atr go together")
        if self.trail_atr_mult is not None:
            require_decimal("trail_atr_mult", self.trail_atr_mult)
            require_decimal("atr", self.atr)

    @property
    def trail_distance(self) -> Decimal | None:
        if self.trail_atr_mult is None or self.atr is None:
            return None
        return self.trail_atr_mult * self.atr


class IntradayStrategy(Protocol):
    """One instance per symbol. Only ever sees completed bars, in order."""

    max_trades_per_day: int

    def start_session(self, session: date, times: SessionTimes) -> None: ...
    def on_bar(self, bar: Bar) -> Signal | None: ...


@dataclass(frozen=True, slots=True)
class SymbolData:
    symbol: str
    spec: ContractSpec
    bars: Sequence[Bar]

    @property
    def exchange(self) -> Exchange:
        return self.spec.segment.exchange


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    broker: Broker = Broker.ANGEL_ONE
    starting_equity: Decimal = Decimal(500000)
    daily_loss_percent: Decimal = Decimal("2.0")
    equity_notional: Decimal = Decimal(100000)
    futures_lots: int = 1
    slippage_bps: Decimal = Decimal(3)  # NSE equities
    slippage_ticks: Decimal = Decimal(2)  # futures
    # MCX only. Ex-post data-quality exclusion: no entries in a session containing a 5m bar that
    # jumps more than this fraction. The session is judged whole, so this is NOT a live rule.
    max_single_bar_jump_pct: Decimal | None = None

    def __post_init__(self) -> None:
        for name in ("starting_equity", "daily_loss_percent", "equity_notional"):
            require_decimal(name, getattr(self, name))
        for name in ("slippage_bps", "slippage_ticks"):
            require_decimal(name, getattr(self, name), positive=False)
        if self.max_single_bar_jump_pct is not None:
            require_decimal("max_single_bar_jump_pct", self.max_single_bar_jump_pct)
        if self.futures_lots < 1:
            raise ValueError("futures_lots must be >= 1")

    def slippage(self, price: Decimal, spec: ContractSpec) -> Decimal:
        if spec.segment is Segment.NSE_EQUITY_INTRADAY:
            return price * self.slippage_bps * Decimal("0.0001")
        return self.slippage_ticks * spec.tick_size


@dataclass(frozen=True, slots=True)
class Trade:
    symbol: str
    side: Side
    qty: int  # shares for equities, lots for futures
    entry_ts: datetime  # open of the fill bar
    exit_ts: datetime  # close of the exit bar
    entry_price: Decimal  # slippage included
    exit_price: Decimal
    margin: Decimal
    reason: ExitReason
    cost: RoundTripCost
    raw_entry: Decimal  # before slippage
    raw_exit: Decimal
    zero_cost_pnl: Decimal  # same fills and size: no slippage, no charges

    @property
    def slippage(self) -> Decimal:
        return self.zero_cost_pnl - self.gross

    @property
    def gross(self) -> Decimal:
        return self.cost.gross_pnl

    @property
    def charges(self) -> Decimal:
        return self.cost.total_charges

    @property
    def net(self) -> Decimal:
        return self.cost.net_pnl


@dataclass(frozen=True, slots=True)
class BacktestResult:
    trades: tuple[Trade, ...]
    sessions: dict[str, tuple[date, ...]]  # per symbol, every session seen
    equity_curve: tuple[tuple[datetime, Decimal], ...]
    breaker_days: tuple[date, ...]
    starting_equity: Decimal
    spike_sessions: dict[str, tuple[date, ...]]  # sessions excluded by the jump guard
