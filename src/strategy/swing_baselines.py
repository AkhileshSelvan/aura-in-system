"""Fixed textbook CNC swing rules. Indicators at day D use that symbol's bars up to D only."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date
from decimal import ROUND_FLOOR, Decimal

import numpy as np
import pandas as pd

from src.backtest.swing_engine import (
    Entry,
    Holding,
    Orders,
    Session,
    StopRule,
    SwingExit,
    SwingStrategy,
)

Frames = Mapping[str, pd.DataFrame]
Table = dict[str, dict[date, float]]
SLOTS = 4
WARMUP_SESSIONS = 200


def wilder(values: pd.Series, n: int) -> pd.Series:
    return values.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int) -> pd.Series:
    change = close.diff()
    up = wilder(change.clip(lower=0).iloc[1:], n)
    down = wilder((-change.clip(upper=0)).iloc[1:], n)
    total = up + down
    # no movement at all is neutral
    return (100 * up / total).where(total > 0, 50.0).where(total.notna()).reindex(close.index)


def atr(frame: pd.DataFrame, n: int) -> pd.Series:
    prev = frame["close"].shift()
    ranges = pd.concat([frame["high"] - frame["low"], (frame["high"] - prev).abs(),
                        (frame["low"] - prev).abs()], axis=1)
    return wilder(ranges.max(axis=1), n)


def _table(frames: Frames, make: Callable[[pd.DataFrame], pd.Series]) -> Table:
    return {s: {d: float(v) for d, v in make(f).dropna().items()} for s, f in frames.items()}


def _sma(n: int) -> Callable[[pd.DataFrame], pd.Series]:
    return lambda f: f["close"].rolling(n).mean()


class _Base:
    max_slots = SLOTS

    def __init__(self, frames: Frames) -> None:
        self.symbols = sorted(frames)
        self.close = _table(frames, lambda f: f["close"])
        self._atr = _table(frames, lambda f: atr(f, 14))

    def atr(self, symbol: str, day: date) -> Decimal | None:
        value = self._atr[symbol].get(day)
        return None if value is None else Decimal(f"{value:.4f}")

    def _entry(self, symbol: str, day: date, mult: str, trailing: bool) -> Entry:
        value = self.atr(symbol, day)
        assert value is not None
        return Entry(symbol, StopRule(Decimal(mult), value, trailing))


def _above(a: Table, b: Table, symbol: str, day: date) -> bool:
    """False while either value is missing."""
    x, y = a[symbol].get(day), b[symbol].get(day)
    return x is not None and y is not None and x > y


class Rsi2Pullback(_Base):
    name = "nse_swing_rsi2_pullback"
    max_hold = 10

    def __init__(self, frames: Frames) -> None:
        super().__init__(frames)
        self.sma200, self.sma5 = _table(frames, _sma(200)), _table(frames, _sma(5))
        self.rsi2 = _table(frames, lambda f: rsi(f["close"], 2))

    def on_close(self, session: Session, holdings: Mapping[str, Holding]) -> Orders:
        day = session.day
        exits: dict[str, SwingExit] = {}
        for symbol, held in holdings.items():
            if _above(self.close, self.sma5, symbol, day):
                exits[symbol] = SwingExit.SIGNAL
            elif session.index + 1 - held.entry_index >= self.max_hold:
                exits[symbol] = SwingExit.MAX_HOLD
        ranked = sorted(
            (self.rsi2[s][day], s) for s in self.symbols
            if s not in holdings and self.rsi2[s].get(day, 100.0) < 15
            and _above(self.close, self.sma200, s, day)
        )
        free = self.max_slots - len(holdings) + len(exits)
        return Orders(exits, [self._entry(s, day, "3.0", False) for _, s in ranked[:free]])


class MomentumRotation(_Base):
    """Decides at the week's last session close (normally Friday)."""

    name = "nse_swing_mom_rotation"
    keep_rank = 6

    def __init__(self, frames: Frames) -> None:
        super().__init__(frames)
        self.sma100 = _table(frames, _sma(100))
        self.score = _table(frames, lambda f: (
            f["close"].pct_change(60) / f["close"].pct_change().rolling(20).std()
        ).replace([np.inf, -np.inf], np.nan))

    def on_close(self, session: Session, holdings: Mapping[str, Holding]) -> Orders:
        day, following = session.day, session.next_day
        if following is None or following.isocalendar()[:2] == day.isocalendar()[:2]:
            return Orders()
        eligible = sorted(
            (-self.score[s][day], s) for s in self.symbols
            if day in self.score[s] and _above(self.close, self.sma100, s, day)
        )
        ranked = [s for _, s in eligible]
        # a holding without a bar today cannot be judged, so it is kept
        exits = {s: SwingExit.SIGNAL for s in holdings
                 if day in self.close[s] and s not in ranked[:self.keep_rank]}
        free = self.max_slots - len(holdings) + len(exits)
        fresh = [s for s in ranked[:self.max_slots] if s not in holdings]
        return Orders(exits, [Entry(s) for s in fresh[:free]])


class DonchianBreakout(_Base):
    name = "nse_swing_donchian_breakout"

    def __init__(self, frames: Frames) -> None:
        super().__init__(frames)
        self.sma100 = _table(frames, _sma(100))
        self.high20 = _table(frames, lambda f: f["high"].rolling(20).max().shift())
        self.ret20 = _table(frames, lambda f: f["close"].pct_change(20))
        self.atr_pct = _table(frames, lambda f: atr(f, 14) / f["close"])
        self.atr_median = _table(
            frames, lambda f: (atr(f, 14) / f["close"]).rolling(60).median())

    def on_close(self, session: Session, holdings: Mapping[str, Holding]) -> Orders:
        day = session.day
        returns = [self.ret20[s][day] for s in self.symbols if day in self.ret20[s]]
        basket = sum(returns) / len(returns) if returns else 0.0
        ranked = sorted(
            (basket - self.ret20[s][day], s) for s in self.symbols
            if s not in holdings and day in self.ret20[s]
            and _above(self.close, self.sma100, s, day)
            and _above(self.close, self.high20, s, day)
            and _above(self.atr_median, self.atr_pct, s, day)
        )
        free = self.max_slots - len(holdings)
        return Orders(entries=[self._entry(s, day, "2.5", True) for _, s in ranked[:free]])


def _zscores(values: Mapping[str, float]) -> dict[str, float]:
    if not values:
        return {}
    array = np.array(list(values.values()))
    spread = float(array.std())
    if spread == 0:
        return dict.fromkeys(values, 0.0)
    return {s: (v - float(array.mean())) / spread for s, v in values.items()}


def _vol_adjusted(n: int) -> Callable[[pd.DataFrame], pd.Series]:
    def make(f: pd.DataFrame) -> pd.Series:
        vol = f["close"].pct_change().rolling(n).std()
        return f["close"].pct_change(n) / vol.where(vol > 1e-12)

    return make


class MonthlyMomentum(_Base):
    """Decides at the calendar month's last session close; always fully invested."""

    name = "nse_monthly_mom_6m12m"
    max_slots = 6
    keep_rank = 9
    # floored so six weights never exceed 1
    weight = (Decimal(1) / 6).quantize(Decimal("1e-10"), ROUND_FLOOR)

    def __init__(self, frames: Frames) -> None:
        super().__init__(frames)
        self.mom = [_table(frames, _vol_adjusted(n)) for n in (126, 252)]

    def scores(self, day: date) -> dict[str, float]:
        """Mean of the two cross-sectional z-scores over the stocks that have both."""
        ready = [s for s in self.symbols if all(day in t[s] for t in self.mom)]
        short, long = (_zscores({s: t[s][day] for s in ready}) for t in self.mom)
        return {s: (short[s] + long[s]) / 2 for s in ready}

    def eligible(self, symbol: str, day: date) -> bool:
        return True

    def slots(self, day: date) -> int:
        return self.max_slots

    def on_close(self, session: Session, holdings: Mapping[str, Holding]) -> Orders:
        day, following = session.day, session.next_day
        if following is None or (following.year, following.month) == (day.year, day.month):
            return Orders()
        score = self.scores(day)
        if not score:
            return Orders()
        ranked = sorted((s for s in score if self.eligible(s, day)), key=lambda s: (-score[s], s))
        # a holding without a bar today cannot be judged, so it is kept
        kept = [s for s in sorted(holdings) if day not in self.close[s]]
        kept += [s for s in ranked[:self.keep_rank] if s in holdings]
        kept = kept[:self.max_slots]
        fresh = [s for s in ranked if s not in kept][:self.max_slots - len(kept)]
        order = {s: i for i, s in enumerate(ranked)}
        chosen = sorted(kept + fresh, key=lambda s: order.get(s, -1))[:self.slots(day)]
        return Orders(weights=dict.fromkeys(chosen, self.weight))


class MonthlyMomentumRegime(MonthlyMomentum):
    """Adds a stock trend filter and halves the book while the basket is below its SMA(200)."""

    name = "nse_monthly_mom_regime"
    risk_off_slots = 3

    def __init__(self, frames: Frames) -> None:
        super().__init__(frames)
        self.sma150 = _table(frames, _sma(150))
        # daily-rebalanced equal-weight index of the stocks trading that day
        returns = pd.DataFrame({s: f["close"].pct_change() for s, f in frames.items()})
        index = (1 + returns.sort_index().mean(axis=1).fillna(0.0)).cumprod()
        below = index < index.rolling(200).mean()
        self.risk_off: dict[date, bool] = {d: bool(v) for d, v in below.items()}

    def eligible(self, symbol: str, day: date) -> bool:
        return _above(self.close, self.sma150, symbol, day)

    def slots(self, day: date) -> int:
        return self.risk_off_slots if self.risk_off[day] else self.max_slots


class EqualWeightHold(_Base):
    """Passive benchmark: buy everything, rebalance to equal weight each calendar quarter."""

    name = "equal_weight_buy_hold"

    def __init__(self, frames: Frames) -> None:
        super().__init__(frames)
        self.max_slots = len(self.symbols)
        self._started = False

    def on_close(self, session: Session, holdings: Mapping[str, Holding]) -> Orders:
        day, following = session.day, session.next_day
        quarter_end = following is not None and (
            (day.year, (day.month - 1) // 3) != (following.year, (following.month - 1) // 3))
        if self._started and not quarter_end:
            return Orders()
        self._started = True
        weight = Decimal(1) / len(self.symbols)
        return Orders(weights=dict.fromkeys(self.symbols, weight))


STRATEGIES: dict[str, Callable[[Frames], SwingStrategy]] = {
    c.name: c for c in (Rsi2Pullback, MomentumRotation, DonchianBreakout)
}
MONTHLY_STRATEGIES: dict[str, Callable[[Frames], SwingStrategy]] = {
    c.name: c for c in (MonthlyMomentum, MonthlyMomentumRegime)
}
