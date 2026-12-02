"""Cash-only CNC daily portfolio backtest with strictly causal fills.

Each session: (1) a stop at or above the open sells there; (2) at 09:20, orders decided at the
previous close fill, sells before buys (sale proceeds fund same-morning buys); (3) the daily low
tests every stop; (4) the book is marked at the close; (5) the strategy decides. No step can see a
later one. The entry day's low may predate the 09:20 fill: pessimistic by design. No leverage, no
shorting: a buy is cut to the cash that covers its value and charges. Cash carried into a session
earns ``cash_annual_yield / 252`` before anything trades (0 by default).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Protocol

import pandas as pd

from src.backtest.engine import guard_path
from src.backtest.metrics import TRADING_DAYS, drawdown, profit_factor, sharpe
from src.data.daily_resampler import EXEC_COLUMN, ScaleJump, load_universe
from src.risk.indian_costs import LegCost, calculate_leg_cost
from src.risk.market_config import Broker, Segment, require_decimal

ZERO, ONE = Decimal(0), Decimal(1)
FILL_QUANTUM = Decimal("0.0001")  # back-adjusted prices have no exchange tick
BPS = Decimal(10000)
DAYS_PER_YEAR = Decimal("365.25")
STCG_RATE, LTCG_RATE = Decimal("0.20"), Decimal("0.125")
LTCG_EXEMPTION = Decimal(125000)  # per financial year
LONG_TERM_DAYS = 365  # calendar days; a gain is long term only when held for more
LOSS_CARRY_YEARS = 8


class SwingExit(StrEnum):
    SIGNAL = "SIGNAL"
    MAX_HOLD = "MAX_HOLD"
    STOP = "STOP"
    REBALANCE = "REBALANCE"
    END_OF_DATA = "END_OF_DATA"


@dataclass(frozen=True, slots=True)
class StopRule:
    """Stop at ``mult`` x ATR below the fill; trailing ratchets off the highest close since."""

    mult: Decimal
    atr: Decimal  # at the signal close
    trailing: bool = False


@dataclass(frozen=True, slots=True)
class Entry:
    symbol: str
    stop: StopRule | None = None


@dataclass(frozen=True, slots=True)
class Orders:
    """Decided at a close, filled at the next session's 09:20 open."""

    exits: Mapping[str, SwingExit] = field(default_factory=dict)
    entries: Sequence[Entry] = ()  # best first, 1/max_slots of equity each
    weights: Mapping[str, Decimal] | None = None  # full rebalance; excludes entries/exits


@dataclass(frozen=True, slots=True)
class Session:
    day: date
    next_day: date | None  # exchange-calendar knowledge only; None at the end of the data
    index: int


@dataclass(frozen=True, slots=True)
class Holding:
    qty: int
    entry_index: int


class SwingStrategy(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def max_slots(self) -> int: ...

    def on_close(self, session: Session, holdings: Mapping[str, Holding]) -> Orders: ...

    def atr(self, symbol: str, day: date) -> Decimal | None: ...


@dataclass(frozen=True, slots=True)
class SwingConfig:
    starting_equity: Decimal = Decimal(500000)
    slippage_bps: Decimal = Decimal(5)
    broker: Broker = Broker.ANGEL_ONE
    cash_annual_yield: Decimal = ZERO  # liquid ETF / T-bill parking, e.g. 0.06

    def __post_init__(self) -> None:
        require_decimal("starting_equity", self.starting_equity)
        require_decimal("slippage_bps", self.slippage_bps, positive=False)
        require_decimal("cash_annual_yield", self.cash_annual_yield, positive=False)
        if self.slippage_bps >= BPS:
            raise ValueError("slippage_bps must be < 10000")


@dataclass(frozen=True, slots=True)
class Fill:
    day: date
    symbol: str
    is_buy: bool
    qty: int
    raw: Decimal
    price: Decimal  # after slippage
    cost: LegCost
    cash_after: Decimal


@dataclass(frozen=True, slots=True)
class SwingTrade:
    """One sell against average cost (a rebalance trim is a partial sell)."""

    symbol: str
    entry_day: date
    exit_day: date
    hold_days: int  # trading sessions
    qty: int
    reason: SwingExit
    zero_cost_pnl: Decimal  # raw prices, no slippage, no charges
    gross: Decimal  # after slippage
    charges: Decimal  # both legs

    @property
    def net(self) -> Decimal:
        return self.gross - self.charges


@dataclass(frozen=True, slots=True)
class SwingResult:
    strategy: str
    config: SwingConfig
    trades: list[SwingTrade]
    fills: list[Fill]
    curve: list[tuple[date, Decimal]]  # closing equity; the first is the starting equity
    exposure: list[Decimal]  # invested fraction at each close after the first
    max_positions: int
    interest: Decimal = ZERO  # earned on idle cash


@dataclass(slots=True)
class _Position:
    qty: int
    entry_day: date
    entry_index: int
    raw_basis: Decimal
    basis: Decimal
    charges: Decimal
    last_close: Decimal
    rule: StopRule | None
    stop: Decimal | None
    high_close: Decimal  # the fill until the first close above it


@dataclass(frozen=True, slots=True)
class _Bar:
    open: Decimal
    low: Decimal
    close: Decimal
    execution: Decimal | None


def _dec(value: float) -> Decimal:
    return Decimal(str(value))


def load_swing_universe(
    dev: Path, symbols: Sequence[str]
) -> tuple[dict[str, pd.DataFrame], list[ScaleJump]]:
    """Sanitised daily frames; PermissionError for anything in the sealed vault."""
    return load_universe(guard_path(dev), symbols)


def affordable_qty(cash: Decimal, budget: Decimal, price: Decimal, broker: Broker) -> int:
    """Largest whole quantity within ``budget`` whose value plus buy charges fits ``cash``."""
    qty = int(min(budget, cash) / price) if budget > 0 and cash > 0 else 0
    while qty > 0:
        value = price * qty
        need = value + calculate_leg_cost(
            Segment.NSE_EQUITY_DELIVERY, broker, value, is_buy=True).total
        if need <= cash:
            return qty
        qty -= max(1, int((need - cash) / price))
    return 0


class SwingBacktester:
    def __init__(self, config: SwingConfig | None = None) -> None:
        self.config = config or SwingConfig()

    def run(self, frames: Mapping[str, pd.DataFrame], strategy: SwingStrategy,
            start: date) -> SwingResult:
        """``start`` is the first signal close; every position is sold at the last close."""
        if not frames:
            raise ValueError("no symbols")
        calendar = sorted(set().union(*(f.index for f in frames.values())))
        bars: dict[str, dict[date, _Bar]] = {}
        for symbol, frame in frames.items():
            if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
                raise ValueError(f"{symbol}: days must be strictly increasing")
            columns = (frame[c].tolist() for c in ("open", "low", "close", EXEC_COLUMN))
            bars[symbol] = {
                day: _Bar(_dec(o), _dec(low), _dec(c), None if pd.isna(e) else _dec(e))
                for day, o, low, c, e in zip(frame.index, *columns, strict=True)
            }
        sessions = [
            Session(d, calendar[i + 1] if i + 1 < len(calendar) else None, i)
            for i, d in enumerate(calendar)
        ]
        live = [s for s in sessions if s.day >= start]
        if len(live) < 2:
            raise ValueError("no sessions after start")
        run = _Run(self.config, strategy, bars)
        run.begin(live[0])
        for session in live[1:]:
            run.step(session)
        run.finish(live[-1])
        return SwingResult(strategy.name, self.config, run.trades, run.fills, run.curve,
                           run.exposure, run.max_positions, run.interest)


class _Run:
    def __init__(self, config: SwingConfig, strategy: SwingStrategy,
                 bars: Mapping[str, Mapping[date, _Bar]]) -> None:
        self.config, self.strategy, self.bars = config, strategy, bars
        self.cash = self.equity = config.starting_equity
        self.positions: dict[str, _Position] = {}
        self.orders = Orders()
        self.trades: list[SwingTrade] = []
        self.fills: list[Fill] = []
        self.curve: list[tuple[date, Decimal]] = []
        self.exposure: list[Decimal] = []
        self.max_positions = 0
        self.interest = ZERO

    def begin(self, session: Session) -> None:
        self.curve.append((session.day, self.equity))
        self._decide(session)

    def step(self, session: Session) -> None:
        accrued = self.cash * self.config.cash_annual_yield / TRADING_DAYS
        self.cash += accrued
        self.interest += accrued
        today = {s: b[session.day] for s, b in self.bars.items() if session.day in b}
        for symbol in sorted(self.positions):  # resting stops gapped through at the open
            pos, bar = self.positions[symbol], today.get(symbol)
            if bar and pos.stop is not None and bar.open <= pos.stop:
                self._sell(symbol, pos.qty, bar.open, session, SwingExit.STOP)
        self._execute(session, today)
        self.max_positions = max(self.max_positions, len(self.positions))
        for symbol in sorted(self.positions):
            pos, bar = self.positions[symbol], today.get(symbol)
            if bar and pos.stop is not None and bar.low <= pos.stop:
                self._sell(symbol, pos.qty, pos.stop, session, SwingExit.STOP)
        for symbol, pos in self.positions.items():
            if bar := today.get(symbol):
                pos.last_close = bar.close
                self._trail(symbol, pos, session.day)
        self._mark(session.day)
        self._decide(session)

    def finish(self, session: Session) -> None:
        for symbol in sorted(self.positions):
            pos = self.positions[symbol]
            self._sell(symbol, pos.qty, pos.last_close, session, SwingExit.END_OF_DATA)
        self.equity = self.cash
        self.curve[-1] = (session.day, self.cash)

    def _decide(self, session: Session) -> None:
        stuck = {s: r for s, r in self.orders.exits.items() if s in self.positions}
        orders = self.strategy.on_close(
            session,
            {s: Holding(p.qty, p.entry_index) for s, p in self.positions.items()},
        )
        # an exit that could not fill (no 09:20 bar) stays due
        self.orders = Orders({**stuck, **orders.exits}, orders.entries, orders.weights)

    def _mark(self, day: date) -> None:
        held = sum((p.last_close * p.qty for p in self.positions.values()), ZERO)
        self.equity = self.cash + held
        self.curve.append((day, self.equity))
        self.exposure.append(held / self.equity)

    def _trail(self, symbol: str, pos: _Position, day: date) -> None:
        pos.high_close = max(pos.high_close, pos.last_close)
        if pos.rule is None or not pos.rule.trailing or pos.stop is None:
            return
        atr = self.strategy.atr(symbol, day)
        if atr is not None:
            pos.stop = max(pos.stop, pos.high_close - pos.rule.mult * atr)

    def _execute(self, session: Session, today: Mapping[str, _Bar]) -> None:
        # sized on the previous close's equity
        if self.orders.weights is not None:
            self._rebalance(session, today, self.orders.weights)
            return
        for symbol in sorted(self.orders.exits):
            pos, bar = self.positions.get(symbol), today.get(symbol)
            if pos and bar and bar.execution is not None:
                self._sell(symbol, pos.qty, bar.execution, session, self.orders.exits[symbol])
        budget = self.equity / self.strategy.max_slots
        for entry in self.orders.entries:
            if len(self.positions) >= self.strategy.max_slots:
                break
            bar = today.get(entry.symbol)
            if entry.symbol in self.positions or bar is None or bar.execution is None:
                continue
            self._buy(entry.symbol, budget, bar, session, entry.stop)

    def _rebalance(self, session: Session, today: Mapping[str, _Bar],
                   weights: Mapping[str, Decimal]) -> None:
        if any(w < 0 for w in weights.values()) or sum(weights.values(), ZERO) > ONE:
            raise ValueError("weights must be >= 0 and sum to at most 1")
        base = self.equity
        live = {s: b for s, b in today.items() if b.execution is not None}
        targets: dict[str, int] = {}
        for symbol, bar in live.items():
            assert bar.execution is not None
            targets[symbol] = int(base * weights.get(symbol, ZERO) / bar.execution)
        for symbol in sorted(live):
            pos, price = self.positions.get(symbol), live[symbol].execution
            assert price is not None
            if pos and pos.qty > targets[symbol]:
                self._sell(symbol, pos.qty - targets[symbol], price, session, SwingExit.REBALANCE)
        for symbol in sorted(live):
            pos = self.positions.get(symbol)
            need = targets[symbol] - (pos.qty if pos else 0)
            if need > 0:
                self._buy(symbol, self._buy_price(live[symbol]) * need, live[symbol], session,
                          None)

    def _buy_price(self, bar: _Bar) -> Decimal:
        assert bar.execution is not None
        return (bar.execution * (ONE + self.config.slippage_bps / BPS)).quantize(
            FILL_QUANTUM, ROUND_CEILING)

    def _buy(self, symbol: str, budget: Decimal, bar: _Bar, session: Session,
             rule: StopRule | None) -> None:
        raw, price = bar.execution, self._buy_price(bar)
        assert raw is not None
        qty = affordable_qty(self.cash, budget, price, self.config.broker)
        if qty == 0:
            return
        cost = calculate_leg_cost(
            Segment.NSE_EQUITY_DELIVERY, self.config.broker, price * qty, is_buy=True)
        self.cash -= price * qty + cost.total
        if self.cash < 0:
            raise AssertionError("cash-only violated")
        self.fills.append(Fill(session.day, symbol, True, qty, raw, price, cost, self.cash))
        pos = self.positions.get(symbol)
        if pos is None:
            stop = price - rule.mult * rule.atr if rule else None
            pos = self.positions[symbol] = _Position(
                0, session.day, session.index, ZERO, ZERO, ZERO, price, rule, stop, price)
        pos.qty += qty
        pos.raw_basis += raw * qty
        pos.basis += price * qty
        pos.charges += cost.total

    def _sell(self, symbol: str, qty: int, raw: Decimal, session: Session,
              reason: SwingExit) -> None:
        pos = self.positions[symbol]
        if not 0 < qty <= pos.qty:
            raise AssertionError("short selling is not allowed")
        price = (raw * (ONE - self.config.slippage_bps / BPS)).quantize(FILL_QUANTUM, ROUND_FLOOR)
        cost = calculate_leg_cost(
            Segment.NSE_EQUITY_DELIVERY, self.config.broker, price * qty, is_buy=False)
        whole = qty == pos.qty
        raw_part, part, fee_part = (
            x if whole else x * qty / pos.qty
            for x in (pos.raw_basis, pos.basis, pos.charges)
        )
        self.cash += price * qty - cost.total
        self.fills.append(Fill(session.day, symbol, False, qty, raw, price, cost, self.cash))
        self.trades.append(SwingTrade(
            symbol, pos.entry_day, session.day, session.index - pos.entry_index, qty, reason,
            raw * qty - raw_part, price * qty - part, fee_part + cost.total))
        pos.qty -= qty
        pos.raw_basis -= raw_part
        pos.basis -= part
        pos.charges -= fee_part
        if whole:
            del self.positions[symbol]


@dataclass(frozen=True, slots=True)
class RealizedGain:
    day: date
    amount: Decimal
    long_term: bool


def realized_gains(fills: Sequence[Fill]) -> list[RealizedGain]:
    """FIFO lots (the demat rule), after slippage and charges; STT is not deductible."""
    lots: dict[str, deque[tuple[int, date, Decimal]]] = {}
    out: list[RealizedGain] = []
    for fill in fills:
        fees = (fill.cost.total - fill.cost.stt_ctt) / fill.qty
        queue = lots.setdefault(fill.symbol, deque())
        if fill.is_buy:
            queue.append((fill.qty, fill.day, fill.price + fees))
            continue
        left, proceeds = fill.qty, fill.price - fees
        while left:
            qty, bought, unit = queue.popleft()
            used = min(qty, left)
            out.append(RealizedGain(fill.day, (proceeds - unit) * used,
                                    (fill.day - bought).days > LONG_TERM_DAYS))
            left -= used
            if qty > used:
                queue.appendleft((qty - used, bought, unit))
    return out


def financial_year(day: date) -> int:
    """Calendar year in which the April-March year starts."""
    return day.year if day.month >= 4 else day.year - 1


class TaxLedger:
    """Equity capital-gains tax by financial year with set-off and loss carry-forward."""

    def __init__(self) -> None:
        self._short: list[tuple[int, Decimal]] = []
        self._long: list[tuple[int, Decimal]] = []

    @staticmethod
    def _use(losses: list[tuple[int, Decimal]], gain: Decimal) -> Decimal:
        """Consume carried losses, oldest first; returns the gain left."""
        while losses and gain > 0:
            year, loss = losses.pop(0)
            used = min(loss, gain)
            gain -= used
            if loss > used:
                losses.insert(0, (year, loss - used))
        return gain

    def assess(self, year: int, short: Decimal, long: Decimal) -> Decimal:
        self._short = [x for x in self._short if year - x[0] <= LOSS_CARRY_YEARS]
        self._long = [x for x in self._long if year - x[0] <= LOSS_CARRY_YEARS]
        if short < 0 < long:  # a short-term loss offsets either kind, a long-term loss only LTCG
            used = min(-short, long)
            short, long = short + used, long - used
        long = self._use(self._long, long)
        short = self._use(self._short, short)
        long = self._use(self._short, long)
        if short < 0:
            self._short.append((year, -short))
        if long < 0:
            self._long.append((year, -long))
        return (max(short, ZERO) * STCG_RATE
                + max(long - LTCG_EXEMPTION, ZERO) * LTCG_RATE)


def estimate_post_tax(result: SwingResult) -> tuple[Decimal, Decimal]:
    """(final equity, tax paid). Each year's tax leaves the book at the last session on or before
    31 March (or the end of data), so it stops compounding; the rest keeps the pre-tax returns."""
    gains: dict[int, list[Decimal]] = {}
    for g in realized_gains(result.fills):
        gains.setdefault(financial_year(g.day), [ZERO, ZERO])[g.long_term] += g.amount
    closing = {financial_year(day): value for day, value in result.curve}
    ledger, share, paid = TaxLedger(), ONE, ZERO
    for year in sorted(closing):
        short, long = gains.get(year, [ZERO, ZERO])
        tax = ledger.assess(year, short * share, long * share)
        share -= tax / closing[year]
        paid += tax
    return result.curve[-1][1] * share, paid


@dataclass(frozen=True, slots=True)
class SwingMetrics:
    trades: int
    win_rate: Decimal | None
    avg_hold_days: Decimal | None
    exposure_pct: Decimal
    cagr_pct: Decimal
    pf_zero: Decimal | None
    pf_net: Decimal | None
    zero_cost: Decimal
    net: Decimal
    charges: Decimal
    slippage: Decimal
    cost_drag_pct: Decimal | None  # costs as percent of |zero-cost PnL|
    turnover: Decimal  # one-way traded value / average equity, per year
    max_drawdown_pct: Decimal
    sharpe: Decimal | None  # daily equity returns, zero risk-free rate
    sortino: Decimal | None
    calmar: Decimal | None
    by_year: dict[int, tuple[Decimal, Decimal]]  # return %, max drawdown % within the year
    post_tax_cagr_pct: Decimal
    taxes: Decimal
    interest: Decimal

    @property
    def costs(self) -> Decimal:
        return self.charges + self.slippage


def sortino(daily: Sequence[Decimal]) -> Decimal | None:
    if not daily:
        return None
    downside = sum((min(d, ZERO) ** 2 for d in daily), ZERO) / len(daily)
    mean = sum(daily, ZERO) / len(daily)
    return mean / downside.sqrt() * TRADING_DAYS.sqrt() if downside else None


def _drawdown_pct(values: Sequence[Decimal]) -> Decimal:
    steps = [b - a for a, b in pairwise(values)]
    return drawdown(values[0], steps)[1]


def compute_swing_metrics(result: SwingResult) -> SwingMetrics:
    trades, values = result.trades, [v for _, v in result.curve]
    count = len(trades)
    daily = [b / a - 1 for a, b in pairwise(values)]
    span = Decimal((result.curve[-1][0] - result.curve[0][0]).days) / DAYS_PER_YEAR
    cagr = ((values[-1] / values[0]) ** (ONE / span) - 1) * 100
    worst = _drawdown_pct(values)
    after_tax, taxes = estimate_post_tax(result)
    zero = sum((t.zero_cost_pnl for t in trades), ZERO)
    gross = sum((t.gross for t in trades), ZERO)
    charges = sum((t.charges for t in trades), ZERO)
    traded = sum((f.price * f.qty for f in result.fills), ZERO)
    years: dict[int, list[Decimal]] = {}
    for (prev_day, prev), (day, value) in pairwise(result.curve):
        assert prev_day < day
        years.setdefault(day.year, [prev]).append(value)
    return SwingMetrics(
        trades=count,
        win_rate=Decimal(sum(t.net > 0 for t in trades)) / count * 100 if count else None,
        avg_hold_days=Decimal(sum(t.hold_days for t in trades)) / count if count else None,
        exposure_pct=sum(result.exposure, ZERO) / len(result.exposure) * 100,
        cagr_pct=cagr,
        pf_zero=profit_factor(t.zero_cost_pnl for t in trades),
        pf_net=profit_factor(t.net for t in trades),
        zero_cost=zero,
        net=values[-1] - values[0],
        charges=charges,
        slippage=zero - gross,
        cost_drag_pct=(zero - gross + charges) / abs(zero) * 100 if zero else None,
        turnover=traded / 2 / (sum(values, ZERO) / len(values)) / span,
        max_drawdown_pct=worst,
        sharpe=sharpe(daily),
        sortino=sortino(daily),
        calmar=cagr / worst if worst else None,
        by_year={y: ((v[-1] / v[0] - 1) * 100, _drawdown_pct(v)) for y, v in years.items()},
        post_tax_cagr_pct=((after_tax / values[0]) ** (ONE / span) - 1) * 100,
        taxes=taxes,
        interest=result.interest,
    )
