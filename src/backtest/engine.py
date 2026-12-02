"""Event-driven 5-minute portfolio backtest with causal fills and pessimistic exits.

At each timestamp, across all symbols: (1) signals from earlier bars fill at the open,
(2) stops, targets and square-offs resolve, (3) the daily-loss breaker is marked at the close,
(4) strategies see the completed bar. No step can use a later one's information.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from itertools import groupby, pairwise
from pathlib import Path

import pandas as pd

from src.backtest.models import (
    BacktestConfig,
    BacktestResult,
    Bar,
    ExitReason,
    IntradayStrategy,
    Side,
    Signal,
    SymbolData,
    Trade,
    to_decimal,
)
from src.data.smartapi_fetcher import validate_candles
from src.risk.indian_costs import calculate_margin_required, calculate_round_trip_cost
from src.risk.market_config import ContractSpec, Exchange, Segment, exact_decimal
from src.risk.session_calendar import (
    IST,
    SessionPhase,
    SessionTimes,
    is_trading_day,
    session_phase,
    session_times,
)

VAULT_DIR = "sealed_vault"
StrategyFactory = Callable[[], IntradayStrategy]


def guard_path(path: Path) -> Path:
    """Resolve ``path``; PermissionError if it is, or links, inside the sealed vault."""
    resolved = path.resolve()
    # casefold: macOS filesystems are case-insensitive
    if any(p.casefold() == VAULT_DIR for q in (path, resolved) for p in q.parts):
        raise PermissionError("sealed_vault is off limits to research code")
    return resolved


def load_bars(path: Path) -> list[Bar]:
    frame = pd.read_parquet(guard_path(path))
    validate_candles(frame)
    stamps = [t.to_pydatetime().replace(tzinfo=IST) for t in frame["timestamp"]]
    columns = [frame[c].tolist() for c in ("open", "high", "low", "close", "volume")]
    return [Bar(*row) for row in zip(stamps, *columns, strict=True)]


def _to_tick(value: Decimal, spec: ContractSpec, rounding: str) -> Decimal:
    return (value / spec.tick_size).to_integral_value(rounding=rounding) * spec.tick_size


@dataclass(slots=True)
class _Position:
    side: Side
    qty: int
    entry: Decimal
    stop: Decimal
    target: Decimal | None  # None: hold to the session close
    margin: Decimal
    bar: Bar  # fill bar
    raw_entry: Decimal
    trail: Decimal | None = None
    trailed: bool = False


@dataclass(slots=True)
class _Book:
    data: SymbolData
    strategy: IntradayStrategy
    day: date | None = None
    times: SessionTimes | None = None
    pending: Signal | None = None
    position: _Position | None = None
    last_close: Decimal = Decimal(0)
    trades_today: int = 0
    sessions: list[date] = field(default_factory=list)
    spikes: frozenset[date] = frozenset()


class Backtester:
    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def run(self, universe: Sequence[SymbolData], factory: StrategyFactory) -> BacktestResult:
        books = {d.symbol: _Book(d, factory()) for d in universe}
        if not books or len(books) != len(universe):
            raise ValueError("universe must be non-empty with unique symbols")
        if (limit := self.config.max_single_bar_jump_pct) is not None:
            for book in books.values():
                if book.data.exchange is Exchange.MCX:
                    book.spikes = spike_sessions(book.data, limit)
        run = _Run(self.config, books)
        events = [
            (bar.ts, n, bar, last)
            for n, data in enumerate(universe)
            for bar, last in _session_bars(data)
        ]
        events.sort(key=lambda e: (e[0], e[1]))
        ordered = list(books.values())
        for ts, group in groupby(events, key=lambda e: e[0]):
            run.step(ts.date(), [(ordered[n], bar, last) for _, n, bar, last in group])
        return run.result()


def spike_sessions(data: SymbolData, limit: Decimal) -> frozenset[date]:
    """Sessions with a 5m bar whose range, with the previous same-session close, exceeds limit.

    Overnight gaps never count. Uses the whole session, so it is an ex-post data filter.
    """
    out: set[date] = set()
    prev: Bar | None = None
    for bar, _ in _session_bars(data):
        levels = [bar.high, bar.low]
        if prev is not None and prev.ts.date() == bar.ts.date():
            levels.append(prev.close)
        if to_decimal(max(levels)) > to_decimal(min(levels)) * (1 + limit):
            out.add(bar.ts.date())
        prev = bar
    return frozenset(out)


def _session_bars(data: SymbolData) -> list[tuple[Bar, bool]]:
    """Bars inside valid sessions, each flagged when it is that day's last."""
    out: list[tuple[Bar, bool]] = []
    for day, group in groupby(data.bars, key=lambda b: b.ts.date()):
        if not is_trading_day(day):
            continue
        times = session_times(data.exchange, day)
        bars = [b for b in group if times.open <= b.ts.time() < times.close]
        if any(a.ts >= b.ts for a, b in pairwise(bars)):
            raise ValueError("bars must be strictly increasing")
        out += [(b, i == len(bars) - 1) for i, b in enumerate(bars)]
    return out


class _Run:
    def __init__(self, config: BacktestConfig, books: Mapping[str, _Book]) -> None:
        self.config, self.books = config, books
        self.day: date | None = None
        self.day_realised = Decimal(0)
        self.equity = config.starting_equity
        self.loss_limit = config.starting_equity * config.daily_loss_percent / 100
        self.halted = False
        self.breaker_days: list[date] = []
        self.trades: list[Trade] = []
        self.curve: list[tuple[datetime, Decimal]] = []

    def step(self, day: date, items: Sequence[tuple[_Book, Bar, bool]]) -> None:
        if day != self.day:
            self.day, self.day_realised, self.halted = day, Decimal(0), False
        for book, bar, _ in items:
            if book.day != day:
                self._new_session(book, day)
            if book.pending is not None:
                self._fill(book, bar)
        for book, bar, last in items:
            self._exits(book, bar, last)
            book.last_close = to_decimal(bar.close)
        self._breaker(day)
        for book, bar, _ in items:
            signal = book.strategy.on_bar(bar)
            if signal is not None and book.position is None:
                book.pending = signal

    def _new_session(self, book: _Book, day: date) -> None:
        if book.position is not None:
            raise AssertionError("position carried overnight")
        book.day, book.pending, book.trades_today = day, None, 0
        book.times = session_times(book.data.exchange, day)
        book.sessions.append(day)
        book.strategy.start_session(day, book.times)

    def _fill(self, book: _Book, bar: Bar) -> None:
        signal, book.pending = book.pending, None
        assert signal is not None
        spec, config = book.data.spec, self.config
        if (
            self.halted
            or book.day in book.spikes
            or (signal.valid_until is not None and bar.ts > signal.valid_until)
            or book.trades_today >= book.strategy.max_trades_per_day
            or session_phase(book.data.exchange, bar.ts) is not SessionPhase.ENTRY_OPEN
        ):
            return
        sign = signal.side.sign
        with exact_decimal():
            raw = to_decimal(bar.open)
            entry = raw + sign * config.slippage(raw, spec)
        if spec.segment is Segment.NSE_EQUITY_INTRADAY:
            qty = int(config.equity_notional // entry)
        else:
            qty = config.futures_lots
        if qty < 1:
            return
        stop = entry - sign * _to_tick(signal.stop_distance, spec, ROUND_CEILING)
        target: Decimal | None = None
        if signal.target_distance is not None:
            target = entry + sign * _to_tick(signal.target_distance, spec, ROUND_CEILING)
        elif signal.target_price is not None:
            away = ROUND_CEILING if sign > 0 else ROUND_FLOOR
            target = _to_tick(signal.target_price, spec, away)
        margin = calculate_margin_required(entry, qty, spec)
        trail = signal.trail_distance
        if trail is not None:
            trail = _to_tick(trail, spec, ROUND_CEILING)
        book.position = _Position(
            signal.side, qty, entry, stop, target, margin, bar, raw, trail
        )
        book.trades_today += 1

    def _exits(self, book: _Book, bar: Bar, last: bool) -> None:
        pos = book.position
        if pos is None:
            return
        assert book.times is not None
        long = pos.side is Side.LONG
        open_, high, low = to_decimal(bar.open), to_decimal(bar.high), to_decimal(bar.low)
        # the stop is tested first, so a bar spanning both levels is always a loss
        if low <= pos.stop if long else high >= pos.stop:
            gapped = min(open_, pos.stop) if long else max(open_, pos.stop)
            self._close(book, bar, gapped, ExitReason.TRAIL if pos.trailed else ExitReason.STOP)
        elif pos.target is not None and (high >= pos.target if long else low <= pos.target):
            price = pos.target
            if bar is pos.bar and (open_ >= price if long else open_ <= price):
                price = open_  # entry gapped past the target: no better price was on offer
            self._close(book, bar, price, ExitReason.TARGET)
        elif bar.end.time() >= book.times.square_off:
            self._close(book, bar, to_decimal(bar.close), ExitReason.SQUARE_OFF)
        elif last:
            self._close(book, bar, to_decimal(bar.close), ExitReason.SESSION_END)
        elif pos.trail is not None:
            # ratchet only after the bar completes: binding from the next bar, never loosened
            level = high - pos.trail if long else low + pos.trail
            if level > pos.stop if long else level < pos.stop:
                pos.stop, pos.trailed = level, True

    def _close(self, book: _Book, bar: Bar, raw: Decimal, reason: ExitReason) -> None:
        pos, spec = book.position, book.data.spec
        assert pos is not None
        with exact_decimal():
            price = raw - pos.side.sign * self.config.slippage(raw, spec)
        buy, sell = (pos.entry, price) if pos.side is Side.LONG else (price, pos.entry)
        cost = calculate_round_trip_cost(
            spec.segment, self.config.broker, buy, sell, pos.qty, spec
        )
        with exact_decimal():
            zero = (raw - pos.raw_entry) * pos.side.sign * pos.qty * spec.rupee_per_point
        self.trades.append(
            Trade(book.data.symbol, pos.side, pos.qty, pos.bar.ts, bar.end, pos.entry, price,
                  pos.margin, reason, cost, pos.raw_entry, raw, zero)
        )
        with exact_decimal():
            self.day_realised += cost.net_pnl
            self.equity += cost.net_pnl
        self.curve.append((bar.end, self.equity))
        book.position = None

    def _breaker(self, day: date) -> None:
        """Realised net plus open mark-to-market against the daily limit."""
        if self.halted:
            return
        total = self.day_realised
        for book in self.books.values():
            if (pos := book.position) is not None:
                move = (book.last_close - pos.entry) * pos.side.sign
                total += move * pos.qty * book.data.spec.rupee_per_point
        if total <= -self.loss_limit:
            self.halted = True
            self.breaker_days.append(day)

    def result(self) -> BacktestResult:
        return BacktestResult(
            tuple(self.trades),
            {s: tuple(b.sessions) for s, b in self.books.items()},
            tuple(self.curve),
            tuple(self.breaker_days),
            self.config.starting_equity,
            {s: tuple(sorted(b.spikes)) for s, b in self.books.items()},
        )
