"""Three fixed-rule intraday baselines. Every indicator uses only bars already completed."""

from __future__ import annotations

from collections import deque
from datetime import date, datetime, timedelta
from math import sqrt

from src.backtest.models import Bar, IntradayStrategy, Side, Signal, to_decimal
from src.risk.session_calendar import IST, SessionTimes

ATR_PERIOD = 14
EMA_PERIOD = 20
STOP_ATR = 1.5
TARGET_ATR = 2.5
OPENING_RANGE = timedelta(minutes=30)
OPENING_BARS = 6
HOLD_BARS = 3  # closes on the trend side of VWAP before a pullback counts
STD_BARS = 12  # 60 minutes
STD_ENTRY = 2.0
MID_SESSION_PAD = timedelta(minutes=60)


class Atr:
    """Wilder ATR. Smoothing carries across days, but a session's first true range is its own
    high - low, so overnight and contract-rollover gaps never enter it."""

    def __init__(self) -> None:
        self.value: float | None = None
        self._seed: list[float] = []
        self._prev: float | None = None

    def start_session(self) -> None:
        self._prev = None

    def update(self, bar: Bar) -> None:
        tr = bar.high - bar.low
        if self._prev is not None:
            tr = max(tr, abs(bar.high - self._prev), abs(bar.low - self._prev))
        self._prev = bar.close
        if self.value is not None:
            self.value += (tr - self.value) / ATR_PERIOD
            return
        self._seed.append(tr)
        if len(self._seed) == ATR_PERIOD:
            self.value = sum(self._seed) / ATR_PERIOD


class SessionEma:
    """EMA seeded with the session's SMA: price levels never cross sessions."""

    def __init__(self) -> None:
        self.start_session()

    def start_session(self) -> None:
        self.value: float | None = None
        self.prev: float | None = None
        self._seed: list[float] = []

    def update(self, close: float) -> None:
        self.prev = self.value
        if self.value is not None:
            self.value += (close - self.value) * 2 / (EMA_PERIOD + 1)
            return
        self._seed.append(close)
        if len(self._seed) == EMA_PERIOD:
            self.value = sum(self._seed) / EMA_PERIOD


class SessionVwap:
    def __init__(self) -> None:
        self.start_session()

    def start_session(self) -> None:
        self.value: float | None = None
        self._pv = self._volume = 0.0

    def update(self, bar: Bar) -> None:
        self._pv += (bar.high + bar.low + bar.close) / 3 * bar.volume
        self._volume += bar.volume
        if self._volume > 0:
            self.value = self._pv / self._volume


def _atr_signal(side: Side, atr: float | None) -> Signal | None:
    if not atr:
        return None
    return Signal(side, to_decimal(STOP_ATR * atr), target_distance=to_decimal(TARGET_ATR * atr))


class OpeningRangeBreakout:
    max_trades_per_day = 1

    def __init__(self) -> None:
        self.atr = Atr()

    def start_session(self, session: date, times: SessionTimes) -> None:
        self.atr.start_session()
        self._range_end: datetime | None = None
        self._count = 0
        self._high, self._low = float("-inf"), float("inf")
        self._prev_close: float | None = None

    def on_bar(self, bar: Bar) -> Signal | None:
        self.atr.update(bar)
        if self._range_end is None:  # the actual first bar: some MCX days open late
            self._range_end = bar.ts + OPENING_RANGE
        if bar.ts < self._range_end:
            self._count += 1
            self._high, self._low = max(self._high, bar.high), min(self._low, bar.low)
            self._prev_close = bar.close
            return None
        prev, self._prev_close = self._prev_close, bar.close
        if self._count < OPENING_BARS or prev is None:
            return None  # incomplete opening range: stand aside for the day
        if prev <= self._high < bar.close:
            return _atr_signal(Side.LONG, self.atr.value)
        if prev >= self._low > bar.close:
            return _atr_signal(Side.SHORT, self.atr.value)
        return None


class VwapTrend:
    max_trades_per_day = 2

    def __init__(self) -> None:
        self.atr, self.ema, self.vwap = Atr(), SessionEma(), SessionVwap()
        self._above: deque[int] = deque(maxlen=HOLD_BARS)

    def start_session(self, session: date, times: SessionTimes) -> None:
        for indicator in (self.atr, self.ema, self.vwap):
            indicator.start_session()
        self._above.clear()

    def on_bar(self, bar: Bar) -> Signal | None:
        self.atr.update(bar)
        self.ema.update(bar.close)
        self.vwap.update(bar)
        vwap, held = self.vwap.value, tuple(self._above)
        if vwap is None:
            return None
        self._above.append((bar.close > vwap) - (bar.close < vwap))
        if self.ema.value is None or self.ema.prev is None or len(held) < HOLD_BARS:
            return None
        slope = self.ema.value - self.ema.prev
        if slope > 0 and set(held) == {1} and bar.low <= vwap < bar.close:
            return _atr_signal(Side.LONG, self.atr.value)
        if slope < 0 and set(held) == {-1} and bar.high >= vwap > bar.close:
            return _atr_signal(Side.SHORT, self.atr.value)
        return None


class VwapMeanReversion:
    max_trades_per_day = 2

    def __init__(self) -> None:
        self.atr, self.vwap = Atr(), SessionVwap()
        self._devs: deque[float] = deque(maxlen=STD_BARS)

    def start_session(self, session: date, times: SessionTimes) -> None:
        self.atr.start_session()
        self.vwap.start_session()
        self._devs.clear()
        self._first: datetime | None = None
        self._latest = datetime.combine(session, times.entry_cutoff, IST) - MID_SESSION_PAD

    def on_bar(self, bar: Bar) -> Signal | None:
        self.atr.update(bar)
        self.vwap.update(bar)
        if self._first is None:
            self._first = bar.ts
        vwap = self.vwap.value
        if vwap is None:
            return None
        dev = bar.close - vwap
        self._devs.append(dev)
        if (
            len(self._devs) < STD_BARS
            or not self._first + MID_SESSION_PAD <= bar.end <= self._latest
            or not self.atr.value
        ):
            return None
        mean = sum(self._devs) / STD_BARS
        std = sqrt(sum((d - mean) ** 2 for d in self._devs) / STD_BARS)
        if std <= 0 or abs(dev) < STD_ENTRY * std:
            return None
        return Signal(
            Side.SHORT if dev > 0 else Side.LONG,
            to_decimal(STOP_ATR * self.atr.value),
            target_price=to_decimal(vwap),  # fixed at the signal bar's VWAP
        )


BASELINES: dict[str, type[IntradayStrategy]] = {
    "orb_30m": OpeningRangeBreakout,
    "vwap_trend": VwapTrend,
    "vwap_mr": VwapMeanReversion,
}
