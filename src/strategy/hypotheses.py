"""Three pre-registered, fixed-rule 15-minute hypotheses. No parameter was searched.

Strategies receive completed 5m bars and resample them inside the session. Every signal is decided
at the close of a 15m bar and fills at the next 5m open. Trails use the ATR at the signal.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from statistics import fmean, median

from src.backtest.models import Bar, IntradayStrategy, Side, Signal, to_decimal
from src.risk.session_calendar import IST, SessionTimes
from src.strategy.baselines import Atr, SessionVwap

BUCKET = timedelta(minutes=15)
StrategyFactory = Callable[[], IntradayStrategy]


class Resampler15:
    """5m -> clock-aligned 15m bars within one session; overnight remnants are discarded."""

    def __init__(self) -> None:
        self._bar: Bar | None = None

    def start_session(self) -> None:
        self._bar = None

    def update(self, bar: Bar) -> list[Bar]:
        """15m bars known to be complete once ``bar`` closes, oldest first.

        A bucket whose last 5m bar is missing is only emitted when a later bucket starts; callers
        compare its end with ``bar.end`` to refuse such stale decisions.
        """
        out: list[Bar] = []
        start = bar.ts - timedelta(minutes=bar.ts.minute % 15)
        current = self._bar
        if current is not None and current.ts != start:
            out.append(current)
            current = None
        if current is None:
            current = Bar(start, bar.open, bar.high, bar.low, bar.close, bar.volume)
        else:
            current = Bar(start, current.open, max(current.high, bar.high),
                          min(current.low, bar.low), bar.close, current.volume + bar.volume)
        self._bar = current
        if bar.end == start + BUCKET:
            out.append(current)
            self._bar = None
        return out


class GapFreeEma:
    """EMA of closes, continuous across sessions: at each new session it is shifted by the
    overnight/rollover gap, so only within-session moves ever affect its slope."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self.slope = 0.0
        self._seed: list[float] = []
        self._last: float | None = None
        self._new = False

    def start_session(self) -> None:
        self._new = True

    def update(self, bar: Bar) -> None:
        if self._new and self._last is not None:
            gap = bar.open - self._last
            self._seed = [s + gap for s in self._seed]
            if self.value is not None:
                self.value += gap
        self._new, self._last = False, bar.close
        if self.value is not None:
            self.slope = (bar.close - self.value) * 2 / (self.period + 1)
            self.value += self.slope
            return
        self._seed.append(bar.close)
        if len(self._seed) == self.period:
            self.value = fmean(self._seed)


class Adx:
    """Wilder ADX. Smoothing carries across days, but a session's first bar contributes nothing,
    so no directional movement or true range spans an overnight gap."""

    def __init__(self, period: int = 14) -> None:
        self.period = period
        self.value: float | None = None
        self._prev: Bar | None = None
        self._seed: list[tuple[float, float, float]] = []
        self._smooth: tuple[float, float, float] | None = None
        self._dx: list[float] = []

    def start_session(self) -> None:
        self._prev = None

    def update(self, bar: Bar) -> None:
        prev, self._prev = self._prev, bar
        if prev is None:
            return
        up, down = bar.high - prev.high, prev.low - bar.low
        row = (
            up if up > down and up > 0 else 0.0,
            down if down > up and down > 0 else 0.0,
            max(bar.high, prev.close) - min(bar.low, prev.close),
        )
        n = self.period
        if self._smooth is None:
            self._seed.append(row)
            if len(self._seed) < n:
                return
            self._smooth = (fmean(r[0] for r in self._seed), fmean(r[1] for r in self._seed),
                            fmean(r[2] for r in self._seed))
        else:
            s = self._smooth
            self._smooth = (s[0] + (row[0] - s[0]) / n, s[1] + (row[1] - s[1]) / n,
                            s[2] + (row[2] - s[2]) / n)
        plus, minus, _ = self._smooth  # the true range cancels out of DX
        dx = 100 * abs(plus - minus) / (plus + minus) if plus + minus > 0 else 0.0
        if self.value is not None:
            self.value += (dx - self.value) / n
            return
        self._dx.append(dx)
        if len(self._dx) == n:
            self.value = fmean(self._dx)


def _ride(side: Side, stop: float, trail_mult: float, atr: float,
          valid_until: datetime | None = None) -> Signal:
    """No target: hold until stopped, trailed out or squared off."""
    return Signal(side, to_decimal(stop), hold_to_close=True, atr=to_decimal(atr),
                  trail_atr_mult=to_decimal(trail_mult), valid_until=valid_until)


class UsSessionBreakout:
    """MCX: break of the 09:00-17:30 box during the NYMEX/COMEX overlap."""

    max_trades_per_day = 1
    BOX_END, WINDOW_START, WINDOW_END = time(17, 30), time(17, 35), time(21, 30)
    MIN_BOX_BARS = 48  # four hours of 5m bars
    VOLUME_SESSIONS, VOLUME_MULT = 20, 1.2
    MIN_WIDTH, MAX_WIDTH = 0.5, 2.5  # x daily ATR(14)
    STOP_ATR, TRAIL_ATR = 1.5, 2.0

    def __init__(self) -> None:
        self.resampler, self.atr, self.daily_atr = Resampler15(), Atr(), Atr()
        self._volumes: defaultdict[time, deque[float]] = defaultdict(
            lambda: deque(maxlen=self.VOLUME_SESSIONS)
        )
        self._day: Bar | None = None  # running range of the current session

    def start_session(self, session: date, times: SessionTimes) -> None:
        if self._day is not None:  # yesterday is complete; its range excludes overnight gaps
            self.daily_atr.start_session()
            self.daily_atr.update(self._day)
        self._day = None
        self.resampler.start_session()
        self.atr.start_session()
        self._count = 0
        self._high, self._low = float("-inf"), float("inf")
        self._prev: float | None = None
        self._until = datetime.combine(session, self.WINDOW_END, IST)

    def on_bar(self, bar: Bar) -> Signal | None:
        d = self._day
        self._day = bar if d is None else Bar(
            d.ts, d.open, max(d.high, bar.high), min(d.low, bar.low), bar.close, 0
        )
        if bar.ts.time() < self.BOX_END:
            self._count += 1
            self._high, self._low = max(self._high, bar.high), min(self._low, bar.low)
        signal = None
        for b in self.resampler.update(bar):
            signal = self._on_15m(b, fresh=b.ts + BUCKET == bar.end)
        return signal

    def _on_15m(self, b: Bar, *, fresh: bool) -> Signal | None:
        self.atr.update(b)
        prev, self._prev = self._prev, b.close
        history = self._volumes[b.ts.time()]
        typical = median(history) if len(history) == self.VOLUME_SESSIONS else None
        history.append(b.volume)
        end, atr, daily = b.ts + BUCKET, self.atr.value, self.daily_atr.value
        if (
            not fresh
            or b.ts.time() < self.BOX_END
            or not self.WINDOW_START <= end.time() <= self.WINDOW_END
            or self._count < self.MIN_BOX_BARS
            or prev is None
            or typical is None
            or not atr
            or not daily
            or not self.MIN_WIDTH <= (self._high - self._low) / daily <= self.MAX_WIDTH
            or b.volume <= self.VOLUME_MULT * typical
        ):
            return None
        if prev <= self._high < b.close:
            side = Side.LONG
        elif prev >= self._low > b.close:
            side = Side.SHORT
        else:
            return None
        to_mid = abs(b.close - (self._high + self._low) / 2)
        return _ride(side, min(self.STOP_ATR * atr, to_mid), self.TRAIL_ATR, atr, self._until)


class TrendDonchian:
    """MCX: intraday 20-bar channel break with the EMA(50) slope and ADX(14) >= 22.

    The channel needs 20 earlier bars of the same session, so no signal can occur in its first
    five hours (hence never in the first 30 minutes)."""

    max_trades_per_day = 1
    CHANNEL, EMA, MIN_ADX = 20, 50, 22.0
    STOP_ATR, TRAIL_ATR = 2.0, 2.5

    def __init__(self) -> None:
        self.resampler, self.atr = Resampler15(), Atr()
        self.ema, self.adx = GapFreeEma(self.EMA), Adx()
        self._bars: deque[Bar] = deque(maxlen=self.CHANNEL)

    def start_session(self, session: date, times: SessionTimes) -> None:
        for part in (self.resampler, self.atr, self.ema, self.adx):
            part.start_session()
        self._bars.clear()

    def on_bar(self, bar: Bar) -> Signal | None:
        signal = None
        for b in self.resampler.update(bar):
            signal = self._on_15m(b, fresh=b.ts + BUCKET == bar.end)
        return signal

    def _on_15m(self, b: Bar, *, fresh: bool) -> Signal | None:
        # channel and trend come from bars before the breakout bar
        channel, slope = tuple(self._bars), self.ema.slope
        self._bars.append(b)
        self.atr.update(b)
        self.ema.update(b)
        self.adx.update(b)
        atr, adx = self.atr.value, self.adx.value
        if (
            not fresh or len(channel) < self.CHANNEL or not atr
            or adx is None or adx < self.MIN_ADX
        ):
            return None
        if b.close > max(c.high for c in channel) and slope > 0:
            side = Side.LONG
        elif b.close < min(c.low for c in channel) and slope < 0:
            side = Side.SHORT
        else:
            return None
        return _ride(side, self.STOP_ATR * atr, self.TRAIL_ATR, atr)


@dataclass(frozen=True, slots=True)
class OpeningHour:
    ret: float  # 10:15 price over the 09:15 open, minus one
    vwap_side: int  # sign of 10:15 price minus session VWAP
    # first-hour volume over the median of the symbol's previous 20 complete first hours
    rel_volume: float | None = None


@dataclass(frozen=True, slots=True)
class RsRules:
    """Structural choices; the defaults are the Stage 4A hypothesis."""

    picks: int = 1  # strongest and weakest names considered
    sides: frozenset[Side] = frozenset(Side)
    min_excess: float | None = None  # |first-hour return - basket mean|
    min_rel_volume: float | None = None


STAGE_4A = RsRules()


def rank_sides(hours: dict[int, OpeningHour], rules: RsRules = STAGE_4A) -> dict[int, Side]:
    """Long the strongest / short the weakest, if also beyond the basket mean and VWAP.

    A pick failing any condition is dropped, never replaced by the next-ranked name.
    """
    mean = fmean(h.ret for h in hours.values())
    order = sorted(hours, key=lambda k: (hours[k].ret, k))

    def catalyst(h: OpeningHour) -> bool:
        if rules.min_excess is not None and abs(h.ret - mean) < rules.min_excess:
            return False
        return rules.min_rel_volume is None or (
            h.rel_volume is not None and h.rel_volume >= rules.min_rel_volume
        )

    sides: dict[int, Side] = {}
    for k in order[-rules.picks:]:
        if hours[k].ret > mean and hours[k].vwap_side > 0 and catalyst(hours[k]):
            sides[k] = Side.LONG
    for k in order[:rules.picks]:
        if hours[k].ret < mean and hours[k].vwap_side < 0 and catalyst(hours[k]):
            sides[k] = Side.SHORT
    return {k: side for k, side in sides.items() if side in rules.sides}


class RankBoard:
    """Shared by one run's strategies. Each posts at the close of its 10:10 bar; the rank is first
    read at 10:30, after every symbol's 10:15 state is known, and needs 90% of the basket rounded
    up: all five of the Stage 4A basket, 18 of 20."""

    def __init__(self, size: int = 5, rules: RsRules = STAGE_4A) -> None:
        self.quorum = (9 * size + 9) // 10
        self.rules = rules
        self.members = 0
        self._day: date | None = None
        self._hours: dict[int, OpeningHour] = {}
        self._ranked: dict[int, Side] | None = None

    def join(self) -> int:
        self.members += 1
        return self.members - 1

    def post(self, day: date, member: int, hour: OpeningHour) -> None:
        if day != self._day:
            self._day, self._hours = day, {}
        self._hours[member], self._ranked = hour, None

    def side(self, day: date, member: int) -> Side | None:
        if day != self._day or len(self._hours) < self.quorum:
            return None
        if self._ranked is None:  # everyone has posted by the first read
            self._ranked = rank_sides(self._hours, self.rules)
        return self._ranked.get(member)


class RsMomentum:
    """NSE: first-hour relative strength leader/laggard breaking its first-hour range."""

    max_trades_per_day = 1
    RANK_AT, WINDOW_END = time(10, 15), time(13, 30)
    HOUR_BARS, VOLUME_SESSIONS = 12, 20
    STOP_ATR, TRAIL_ATR = 2.0, 2.5

    def __init__(self, board: RankBoard) -> None:
        self.board, self.member = board, board.join()
        self.resampler, self.atr, self.vwap = Resampler15(), Atr(), SessionVwap()
        self._volumes: deque[float] = deque(maxlen=self.VOLUME_SESSIONS)

    def start_session(self, session: date, times: SessionTimes) -> None:
        for part in (self.resampler, self.atr, self.vwap):
            part.start_session()
        self._session = session
        self._count = 0
        self._open = self._volume = 0.0
        self._high, self._low = float("-inf"), float("inf")
        self._prev: float | None = None
        self._until = datetime.combine(session, self.WINDOW_END, IST)

    def on_bar(self, bar: Bar) -> Signal | None:
        self.vwap.update(bar)
        if bar.ts.time() < self.RANK_AT:
            if self._count == 0:
                self._open = bar.open
            self._count += 1
            self._volume += bar.volume
            self._high, self._low = max(self._high, bar.high), min(self._low, bar.low)
            # a missing bar leaves the count short: the symbol is not ranked that day
            if self._count == self.HOUR_BARS and bar.end.time() == self.RANK_AT:
                vwap = self.vwap.value if self.vwap.value is not None else bar.close
                side = (bar.close > vwap) - (bar.close < vwap)
                hour = OpeningHour(bar.close / self._open - 1, side, self._rel_volume())
                self.board.post(self._session, self.member, hour)
        signal = None
        for b in self.resampler.update(bar):
            signal = self._on_15m(b, fresh=b.ts + BUCKET == bar.end)
        return signal

    def _rel_volume(self) -> float | None:
        """Against previous sessions only; today joins the history after being judged."""
        typical = median(self._volumes) if len(self._volumes) == self.VOLUME_SESSIONS else 0.0
        self._volumes.append(self._volume)
        return self._volume / typical if typical > 0 else None

    def _on_15m(self, b: Bar, *, fresh: bool) -> Signal | None:
        self.atr.update(b)
        prev, self._prev = self._prev, b.close
        atr, vwap = self.atr.value, self.vwap.value
        if (
            not fresh or b.ts.time() < self.RANK_AT
            or (b.ts + BUCKET).time() > self.WINDOW_END
            or prev is None or not atr or vwap is None
        ):
            return None
        side = self.board.side(self._session, self.member)
        broke_up = prev <= self._high < b.close and b.close > vwap
        broke_down = prev >= self._low > b.close and b.close < vwap
        if (side is Side.LONG and broke_up) or (side is Side.SHORT and broke_down):
            return _ride(side, self.STOP_ATR * atr, self.TRAIL_ATR, atr, self._until)
        return None


def rs_momentum_factory(size: int = 5, rules: RsRules = STAGE_4A) -> StrategyFactory:
    """A factory whose instances share one fresh board; call it once per backtest run."""
    board = RankBoard(size, rules)
    return lambda: RsMomentum(board)


MCX_HYPOTHESES: dict[str, StrategyFactory] = {
    "mcx_us_session_breakout": UsSessionBreakout,
    "mcx_trend_donchian_15m": TrendDonchian,
}
NSE_HYPOTHESIS = "nse_rs_momentum_15m"
