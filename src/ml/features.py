"""Candidate trades of ``nse_rs_momentum_15m`` and their causal meta-label features.

Features come from one streaming pass: at the close of each 5m timestamp every stock's state
absorbs its completed bars, then the candidates decided at that instant are read out. Nothing
later than the signal bar has been seen when a row is produced.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from decimal import Decimal
from itertools import groupby
from math import nan, sqrt
from pathlib import Path
from statistics import fmean, median, stdev

from src.backtest.engine import Backtester, _session_bars, guard_path, load_bars
from src.backtest.models import BacktestConfig, Bar, Side, SymbolData, Trade
from src.data.scrip_master import NSE_UNIVERSE
from src.risk.market_config import load_market_config
from src.strategy.baselines import Atr, SessionVwap
from src.strategy.hypotheses import Resampler15, RsMomentum, RsRules, rs_momentum_factory

FEATURES = (
    "direction", "stock_ret_1h", "basket_ret_1h", "excess_ret_1h", "dir_x_basket_ret",
    "basket_breadth", "dir_x_breadth", "rvol_1h", "atr_pct", "vwap_dist_atr",
    "range_compression", "basket_vol_20d",
)
TOP2_BOTH = RsRules(picks=2)
WINDOW = 20  # rolling window, completed sessions only
HOUR_END, HOUR_BARS = RsMomentum.RANK_AT, RsMomentum.HOUR_BARS
# An overnight move this large is a price-adjustment break in the file (TATASTEEL has 10x steps),
# not a return: it is excluded from volatility and the daily ATR is rescaled through it.
BREAK = 0.40
_NO_BREAKER = Decimal(10**9)  # percent; equity is left alone to stay exact in 28 digits

Key = tuple[str, date]


def load_dev_universe(dev: Path) -> list[SymbolData]:
    """The 20 NSE dev files; PermissionError for anything in or linked into the vault."""
    root = guard_path(dev)
    if root.name != "dev":
        raise PermissionError("only the data/dev silo may be read")
    paths = {s: guard_path(root / f"NSE_{s}_FIVE_MINUTE.parquet") for s in NSE_UNIVERSE}
    if absent := [s for s, p in paths.items() if not p.exists()]:
        raise FileNotFoundError(f"missing dev files: {', '.join(absent)}")
    spec = load_market_config().instruments["NSE_EQ_GENERIC"]
    return [SymbolData(s, spec, load_bars(p)) for s, p in paths.items()]


def sized(scale: int, bps: Decimal) -> BacktestConfig:
    """Rs 1L notional on Rs 5L equity, scaled together so the loss breaker stays equivalent."""
    base = BacktestConfig()
    return replace(base, equity_notional=base.equity_notional * scale,
                   starting_equity=base.starting_equity * scale, slippage_bps=bps)


def candidate_trades(universe: Sequence[SymbolData], config: BacktestConfig) -> dict[Key, Trade]:
    """Every Top-2/Bottom-2 trade, at most one per symbol and session, ignoring the portfolio.

    The loss breaker is off here: whether a candidate exists must not depend on other candidates.
    It is applied, with the position cap, when the portfolio is replayed.
    """
    free = replace(config, daily_loss_percent=_NO_BREAKER)
    result = Backtester(free).run(universe, rs_momentum_factory(len(universe), TOP2_BOTH))
    if result.breaker_days:
        raise AssertionError("candidates must not be subject to the breaker")
    out = {(t.symbol, t.entry_ts.date()): t for t in result.trades}
    if len(out) != len(result.trades):
        raise AssertionError("more than one candidate for a symbol and session")
    return dict(sorted(out.items(), key=lambda kv: (kv[1].entry_ts, kv[0][0])))


@dataclass(frozen=True, slots=True)
class Candidate:
    symbol: str
    side: Side
    decided: datetime  # close of the signal bar
    entry_ts: datetime

    @property
    def key(self) -> Key:
        return self.symbol, self.entry_ts.date()


def session_paths(universe: Sequence[SymbolData], keys: set[Key]) -> dict[Key, tuple[Bar, ...]]:
    """The in-session bars of each candidate's symbol and day."""
    out: dict[Key, tuple[Bar, ...]] = {}
    for data in universe:
        for day, group in groupby(_session_bars(data), key=lambda e: e[0].ts.date()):
            if (data.symbol, day) in keys:
                out[data.symbol, day] = tuple(b for b, _ in group)
    return out


def to_candidates(
    trades: Mapping[Key, Trade], paths: Mapping[Key, Sequence[Bar]]
) -> list[Candidate]:
    """A pending signal only survives to the symbol's next bar, so the signal bar is the one
    immediately before the fill bar."""
    out: list[Candidate] = []
    for key, t in trades.items():
        signal_bar = max((b for b in paths[key] if b.ts < t.entry_ts), key=lambda b: b.ts)
        out.append(Candidate(t.symbol, t.side, signal_bar.end, t.entry_ts))
    return out


class _Stock:
    """One symbol's state after its latest completed bar."""

    def __init__(self) -> None:
        self.resampler, self.atr, self.vwap = Resampler15(), Atr(), SessionVwap()
        self.volumes: deque[float] = deque(maxlen=WINDOW)
        self.ranges: deque[float] = deque(maxlen=WINDOW)  # daily true ranges
        self.day: date | None = None
        self.prev_close: float | None = None  # last completed session
        self.last: Bar | None = None
        self.high, self.low, self.first_open = float("-inf"), float("inf"), nan

    def finish_session(self) -> tuple[date, float] | None:
        """Roll the completed session into history; returns its (day, close-to-close return)."""
        day, last, prev = self.day, self.last, self.prev_close
        if day is None or last is None:
            return None
        ret: tuple[date, float] | None = None
        span = self.high - self.low
        if prev is not None:
            ratio = self.first_open / prev
            if abs(ratio - 1) > BREAK:
                self.ranges = deque((r * ratio for r in self.ranges), maxlen=WINDOW)
            else:
                span = max(span, abs(self.high - prev), abs(self.low - prev))
                ret = day, last.close / prev - 1
        self.ranges.append(span)
        self.prev_close, self.day = last.close, None
        return ret

    def start_session(self, day: date, first: Bar) -> None:
        for part in (self.resampler, self.atr, self.vwap):
            part.start_session()
        self.day, self.first_open = day, first.open
        self.high, self.low = float("-inf"), float("inf")
        self.hour_bars = 0
        self.hour_volume = 0.0
        self.ret_1h = self.rvol_1h = self.range_1h = nan

    def update(self, bar: Bar) -> None:
        self.last = bar
        self.vwap.update(bar)
        self.high, self.low = max(self.high, bar.high), min(self.low, bar.low)
        if bar.ts.time() < HOUR_END:
            self.hour_bars += 1
            self.hour_volume += bar.volume
            if self.hour_bars == HOUR_BARS and bar.end.time() == HOUR_END:
                self.ret_1h = bar.close / self.first_open - 1
                self.range_1h = self.high - self.low
                full = len(self.volumes) == WINDOW
                typical = median(self.volumes) if full else 0.0
                self.rvol_1h = self.hour_volume / typical if typical > 0 else nan
                self.volumes.append(self.hour_volume)  # joins only after being judged
        for b in self.resampler.update(bar):
            self.atr.update(b)

    def daily_atr(self) -> float:
        """Mean true range of the last 20 completed sessions, in today's price scale."""
        if len(self.ranges) < WINDOW or self.prev_close is None:
            return nan
        ratio = self.first_open / self.prev_close
        return fmean(self.ranges) * (ratio if abs(ratio - 1) > BREAK else 1.0)


class FeatureStream:
    """Feed every 5m bar closing at one instant, then read features for that instant."""

    def __init__(self, symbols: Sequence[str]) -> None:
        self.stocks = {s: _Stock() for s in symbols}
        self.basket: deque[float] = deque(maxlen=WINDOW)
        self._day: date | None = None

    def step(self, bars: Mapping[str, Bar]) -> None:
        day = next(iter(bars.values())).ts.date()
        if day != self._day:
            done = [r for s in self.stocks.values() if (r := s.finish_session()) is not None]
            # a stock absent on the last market day has no one-day return for it
            rets = [r for d, r in done if d == self._day]
            if rets:
                self.basket.append(fmean(rets))
            self._day = day
        for symbol, bar in bars.items():
            stock = self.stocks[symbol]
            if stock.day != day:
                stock.start_session(day, bar)
            stock.update(bar)

    def features(self, symbol: str, side: Side) -> list[float]:
        stock = self.stocks[symbol]
        live = [s for s in self.stocks.values() if s.day == self._day and s.last is not None]
        atr, vwap, last = stock.atr.value, stock.vwap.value, stock.last
        if last is None or atr is None or vwap is None or stock not in live:
            raise ValueError(f"no state for {symbol}")
        sign = side.sign
        hours = [s.ret_1h for s in live if s.ret_1h == s.ret_1h]
        basket = fmean(hours) if hours else nan
        above = [s.last.close > s.vwap.value for s in live
                 if s.last is not None and s.vwap.value is not None]
        breadth = sum(above) / len(above)
        daily = stock.daily_atr()
        full = len(self.basket) == WINDOW
        return [
            float(sign),
            stock.ret_1h,
            basket,
            stock.ret_1h - basket,
            sign * basket,
            breadth,
            sign * (breadth - 0.5),
            stock.rvol_1h,
            atr / last.close,
            sign * (last.close - vwap) / atr,
            stock.range_1h / daily if daily > 0 else nan,
            stdev(self.basket) * sqrt(252) if full else nan,
        ]


def extract_features(
    universe: Sequence[SymbolData], candidates: Sequence[Candidate]
) -> list[list[float]]:
    """One row of ``FEATURES`` per candidate, in order; NaN while a rolling window warms up."""
    wanted: defaultdict[datetime, list[int]] = defaultdict(list)
    for i, c in enumerate(candidates):
        wanted[c.decided].append(i)
    events = [(b.end, d.symbol, b) for d in universe for b, _ in _session_bars(d)]
    events.sort(key=lambda e: e[0])
    stream = FeatureStream([d.symbol for d in universe])
    rows: dict[int, list[float]] = {}
    for end, group in groupby(events, key=lambda e: e[0]):
        stream.step({symbol: bar for _, symbol, bar in group})
        for i in wanted.get(end, ()):
            rows[i] = stream.features(candidates[i].symbol, candidates[i].side)
    return [rows[i] for i in range(len(candidates))]

