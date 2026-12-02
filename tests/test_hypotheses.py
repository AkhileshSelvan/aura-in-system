from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
from random import Random

import pytest

from src.backtest.engine import Backtester, spike_sessions
from src.backtest.metrics import compute_metrics
from src.backtest.models import (
    BacktestConfig,
    BacktestResult,
    Bar,
    ExitReason,
    IntradayStrategy,
    Side,
    Signal,
    SymbolData,
)
from src.risk.session_calendar import session_times
from src.strategy.hypotheses import (
    MCX_HYPOTHESES,
    Adx,
    GapFreeEma,
    OpeningHour,
    RankBoard,
    Resampler15,
    RsMomentum,
    TrendDonchian,
    UsSessionBreakout,
    rank_sides,
    rs_momentum_factory,
)
from tests.test_backtest_engine import CRUDE, DAY, EQ, NO_SLIP, WINTER, at, bar, flat, run

NEXT = DAY + timedelta(days=1)


def ride(side: Side = Side.LONG, stop: int = 5, trail: int = 4) -> Signal:
    return Signal(side, D(stop), hold_to_close=True, trail_atr_mult=D(2), atr=D(trail) / 2)


def weekdays(n: int, start: date = date(2026, 6, 1)) -> list[date]:
    days = (start + timedelta(days=i) for i in range(2 * n + 7))
    return [d for d in days if d.weekday() < 5][:n]


def noisy(days: list[date], open_: str, count: int, seed: int) -> list[Bar]:
    rng, price, out = Random(seed), 1000.0, list[Bar]()
    for day in days:
        price *= 1 + rng.gauss(0, 0.01)
        drift = rng.gauss(0, 0.0008)
        for i in range(count):
            o, price = price, round(price * (1 + drift + rng.gauss(0, 0.002)), 2)
            out.append(Bar(at(day, open_) + timedelta(minutes=5 * i), o, max(o, price) + 1,
                           min(o, price) - 1, price, rng.randint(1, 500)))
    return out


# --- resampling -----------------------------------------------------------------------------


def test_resample_is_exact_and_emitted_only_when_complete() -> None:
    r = Resampler15()
    bars = [bar(at(DAY, "09:15"), 100, 103, 99, 102, 1), bar(at(DAY, "09:20"), 102, 105, 101, 104,
            2), bar(at(DAY, "09:25"), 104, 104, 95, 96, 3)]
    assert r.update(bars[0]) == r.update(bars[1]) == []
    assert r.update(bars[2]) == [Bar(at(DAY, "09:15"), 100, 105, 95, 96, 6)]


def test_resample_never_spans_sessions_and_flags_gaps_late() -> None:
    r = Resampler15()
    r.update(bar(at(DAY, "23:20"), 500))  # unfinished bucket
    r.start_session()
    out = [b for x in flat(NEXT, "09:00", 3) for b in r.update(x)]
    assert [(b.ts, b.high) for b in out] == [(at(NEXT, "09:00"), 100)]
    # 09:25 missing: the 09:15 bucket appears only once 09:30 trades, still built from 09:15-09:20
    assert [r.update(x) for x in flat(NEXT, "09:15", 2)] == [[], []]
    late, = r.update(bar(at(NEXT, "09:30"), 900))
    assert (late.ts, late.high, late.volume) == (at(NEXT, "09:15"), 100, 20)
    # two buckets can complete on one bar, oldest first
    assert [b.ts for b in r.update(bar(at(NEXT, "09:55"), 1))] == [
        at(NEXT, "09:30"), at(NEXT, "09:45")]


def test_continuous_indicators_ignore_overnight_gaps() -> None:
    ema, adx = GapFreeEma(3), Adx(2)
    for i, b in enumerate(flat(DAY, "09:00", 8)):
        x = bar(b.ts, 100 + i, 101 + i, 99 + i)
        ema.update(x)
        adx.update(x)
    assert ema.slope > 0 and adx.value == 100
    value, slope, strength = ema.value, ema.slope, adx.value
    ema.start_session()
    adx.start_session()
    first = bar(at(NEXT, "09:00"), 50, 51, 49, 50)  # gap down 57
    ema.update(first)
    adx.update(first)
    assert value is not None and ema.value is not None
    assert 0 <= ema.slope < slope and abs(ema.value - (value - 57)) < 2
    assert adx.value == strength


# --- trailing stop and hold -----------------------------------------------------------------


@pytest.mark.parametrize("side", list(Side))
def test_trail_ratchets_from_next_bar_and_never_loosens(side: Side) -> None:
    s = side.sign

    def b(hhmm: str, o: float, best: float, worst: float, c: float) -> Bar:
        hi, lo = sorted((100 + s * best, 100 + s * worst), reverse=True)
        return bar(at(DAY, hhmm), 100 + s * o, hi, lo, 100 + s * c)

    bars = [bar(at(DAY, "10:00")),
            b("10:05", 0, 1, -1, 1),  # trail would be -3: tightens the -5 initial stop
            b("10:10", 1, 10, 1, 9),  # spans its own new trail level (+6) but is not stopped
            b("10:15", 9, 9, 7, 8),  # lower extreme: stop stays +6
            b("10:20", 8, 8, 6, 8)]
    trade, = run(bars, {at(DAY, "10:00"): ride(side)}).trades
    assert (trade.reason, trade.exit_price) == (ExitReason.TRAIL, D(100 + 6 * s))
    assert trade.exit_ts == at(DAY, "10:25")
    gapped, = run([*bars[:4], b("10:20", 2, 3, 1, 2)], {at(DAY, "10:00"): ride(side)}).trades
    assert gapped.exit_price == D(100 + 2 * s)  # gap through the trail fills at the open


def test_initial_stop_still_applies_before_trail_tightens() -> None:
    bars = [*flat(DAY, "10:00", 2), bar(at(DAY, "10:10"), 100, 100, 90)]
    trade, = run(bars, {at(DAY, "10:00"): ride(stop=5, trail=9)}).trades
    assert (trade.reason, trade.exit_price) == (ExitReason.STOP, D(95))


@pytest.mark.parametrize(("day", "start", "end"), [(DAY, "22:30", "23:10"),
                                                   (WINTER, "22:55", "23:35")])
def test_hold_has_no_target_and_squares_off(day: date, start: str, end: str) -> None:
    bars = [bar(b.ts, 100 + 10 * i) for i, b in enumerate(flat(day, start, 10))]
    trade, = run(bars, {bars[0].ts: ride(trail=50)}, symbol="CRUDEOILM").trades
    assert (trade.reason, trade.exit_ts) == (ExitReason.SQUARE_OFF, at(day, end))
    assert trade.zero_cost_pnl > 0


def test_trail_works_alongside_fixed_target() -> None:
    signal = Signal(Side.LONG, D(5), target_distance=D(8), trail_atr_mult=D(2), atr=D(2))
    up = [*flat(DAY, "10:00", 2), bar(at(DAY, "10:10"), 100, 106, 100, 106)]
    hit, = run([*up, bar(at(DAY, "10:15"), 106, 109, 106)], {at(DAY, "10:00"): signal}).trades
    out, = run([*up, bar(at(DAY, "10:15"), 106, 109, 101)], {at(DAY, "10:00"): signal}).trades
    assert (hit.reason, hit.exit_price) == (ExitReason.TARGET, D(108))
    assert (out.reason, out.exit_price) == (ExitReason.TRAIL, D(102))  # pessimistic order


def test_signal_expiry_and_validation() -> None:
    late = replace(ride(), valid_until=at(DAY, "10:05"))
    assert len(run(flat(DAY, "10:00", 4), {at(DAY, "10:00"): late}).trades) == 1
    assert run(flat(DAY, "10:00", 4), {at(DAY, "10:05"): late}).trades == ()
    with pytest.raises(ValueError, match="exactly one"):
        Signal(Side.LONG, D(1), target_distance=D(1), hold_to_close=True)
    with pytest.raises(ValueError, match="go together"):
        Signal(Side.LONG, D(1), hold_to_close=True, trail_atr_mult=D(2))


# --- zero-cost / gross / net ----------------------------------------------------------------


@pytest.mark.parametrize("side", list(Side))
@pytest.mark.parametrize("symbol", ["X", "CRUDEOILM"])
def test_zero_gross_net_reconcile(symbol: str, side: Side) -> None:
    bars = [bar(at(DAY, "10:00"), 2873), bar(at(DAY, "10:05"), 2871),
            bar(at(DAY, "10:10"), 2890, c=2895)]
    signal = Signal(side, D(90), hold_to_close=True)
    result = run(bars, {bars[0].ts: signal}, BacktestConfig(), symbol)
    trade, = result.trades
    qty, rpp = (34, 1) if symbol == "X" else (1, 10)
    assert trade.qty == qty
    assert (trade.raw_entry, trade.raw_exit) == (D(2871), D(2895))
    assert trade.zero_cost_pnl == 24 * side.sign * qty * rpp
    per_unit = (D(2871) + D(2895)) * D("0.0003") if symbol == "X" else D(4)
    assert trade.slippage == per_unit * qty * rpp
    assert trade.gross == trade.zero_cost_pnl - trade.slippage
    assert trade.net == trade.gross - trade.charges
    m = compute_metrics(result.trades, [DAY], D(500000))
    assert m.zero_cost - m.slippage == m.gross and m.gross - m.charges == m.net
    assert m.zero_cost - m.costs == m.net and m.zero_by_year == {2026: m.zero_cost}
    assert m.avg_hold_hours is not None and abs(m.avg_hold_hours - D(1) / 6) < D("1e-9")
    assert m.trades_per_year == D("365.25")
    free = run(bars, {bars[0].ts: signal}, NO_SLIP, symbol).trades[0]
    assert free.zero_cost_pnl == free.gross == trade.zero_cost_pnl


# --- spike guard ----------------------------------------------------------------------------


def test_mcx_spike_guard_skips_whole_session_only_there() -> None:
    plan = {at(d, "10:00"): ride(stop=50, trail=50) for d in (DAY, NEXT)}
    guard = replace(NO_SLIP, max_single_bar_jump_pct=D("0.08"), daily_loss_percent=D(50))
    spiked = [*flat(DAY, "10:00", 4), bar(at(DAY, "10:20"), 100, 108.5, 100, 100),
              *flat(NEXT, "10:00", 4)]
    result = run(spiked, plan, guard, "CRUDEOILM")
    assert [t.entry_ts.date() for t in result.trades] == [NEXT]
    assert result.spike_sessions == {"CRUDEOILM": (DAY,)}
    assert len(run(spiked, plan, NO_SLIP, "CRUDEOILM").trades) == 2  # off by default
    assert len(run(spiked, plan, guard, "X").trades) == 2  # never NSE


def test_spike_definition() -> None:
    def spikes(*bars: Bar) -> frozenset[date]:
        return spike_sessions(SymbolData("C", CRUDE, bars), D("0.08"))

    first = bar(at(DAY, "10:00"))
    assert spikes(first, bar(at(DAY, "10:05"), 100, 108, 100)) == frozenset()  # exactly 8%
    assert spikes(first, bar(at(DAY, "10:05"), 109)) == {DAY}  # gap within the session
    assert spikes(first, bar(at(DAY, "10:05"), 90)) == {DAY}
    assert spikes(first, bar(at(NEXT, "10:00"), 150)) == frozenset()  # overnight gap is fine


# --- hypotheses -----------------------------------------------------------------------------


def us_session(day: date, last: Bar | None = None, box: int = 102) -> list[Bar]:
    """Box 95-105 at 09:00-17:30, then quiet to 18:00 with ``last`` ending that bucket."""
    bars = [bar(b.ts, 100, 105, 95) for b in flat(day, "09:00", 102)][-box:]
    bars += [bar(b.ts, 100, 101, 99) for b in flat(day, "17:30", 6)]
    return [*bars[:-1], last or bars[-1]]


def us_signal(last: Bar, box: int = 102, history: int = 21) -> Signal | None:
    strategy, out = UsSessionBreakout(), None
    days = weekdays(history + 1)
    for day in days:
        strategy.start_session(day, session_times(CRUDE.segment.exchange, day))
        final = replace(last, ts=at(day, "17:55")) if day == days[-1] else None
        for b in us_session(day, final, box if final else 102):
            out = strategy.on_bar(b)
    return out


def test_us_breakout_rules() -> None:
    def brk(c: float, v: float = 100) -> Bar:
        return bar(at(DAY, "17:55"), 100, c=c, v=v)

    long, short = us_signal(brk(106)), us_signal(brk(94))
    assert long is not None and long.side is Side.LONG and long.hold_to_close
    assert short is not None and short.side is Side.SHORT
    assert long.trail_atr_mult == 2 and long.atr is not None
    assert long.stop_distance == min(D(6), D("1.5") * long.atr)  # midpoint is 100
    assert long.valid_until is not None and long.valid_until.time() == time(21, 30)
    assert us_signal(brk(104)) is None  # inside the box
    assert us_signal(brk(106, v=16)) is None  # bucket 36 = 1.2 x 30, not above it
    assert us_signal(brk(106, v=17)) is not None
    assert us_signal(brk(106), box=47) is None
    assert us_signal(brk(106), box=48) is not None
    assert us_signal(brk(106), history=19) is None  # needs 20 prior sessions of volume


def test_us_breakout_box_width_filter() -> None:
    for daily, ok in ((20.0, True), (20.5, False), (4.0, True), (3.9, False)):
        strategy = UsSessionBreakout()
        for day in weekdays(21):
            strategy.start_session(day, session_times(CRUDE.segment.exchange, day))
            for b in us_session(day):
                strategy.on_bar(b)
        strategy.start_session(DAY, session_times(CRUDE.segment.exchange, DAY))
        strategy.daily_atr.value = daily  # box is 10 wide
        bars = us_session(DAY, bar(at(DAY, "17:55"), 100, c=106, v=100))
        assert (([strategy.on_bar(b) for b in bars][-1]) is not None) is ok


def test_donchian_needs_full_intraday_channel_slope_and_adx() -> None:
    def signals(days: list[list[float]]) -> list[tuple[datetime, Signal]]:
        strategy, out = TrendDonchian(), list[tuple[datetime, Signal]]()
        for day, closes in zip(weekdays(len(days)), days, strict=True):
            strategy.start_session(day, session_times(CRUDE.segment.exchange, day))
            for b, c in zip(flat(day, "09:00", len(closes)), closes, strict=True):
                if (s := strategy.on_bar(bar(b.ts, c - 0.1, c + 0.2, c - 0.2, c))) is not None:
                    out.append((b.end, s))
        return out

    up = [100 + i * 0.5 for i in range(170)]
    found = signals([up, up])
    second = [(t, s) for t, s in found if t.date() == weekdays(2)[1]]
    assert second[0][0].time() == time(14, 15)  # 20 prior bars, despite a trending yesterday
    assert all(s.side is Side.LONG and s.hold_to_close for _, s in found)
    assert found[0][1].atr is not None
    assert found[0][1].stop_distance == pytest.approx(2 * found[0][1].atr)
    assert found[0][1].trail_atr_mult == D("2.5")
    assert signals([up, [100.0] * 170])[-1][0].date() == weekdays(2)[0]  # flat: no break
    down = [200 - i * 0.5 for i in range(170)]
    assert {s.side for _, s in signals([down, down])} == {Side.SHORT}
    # an upside break against a falling EMA is refused
    strategy = TrendDonchian()
    strategy.start_session(DAY, session_times(CRUDE.segment.exchange, DAY))
    for b in flat(DAY, "09:00", 60):
        strategy.on_bar(b)
    strategy.adx.value, strategy.ema.value = 100.0, 0.0
    for slope, ok in ((-1.0, False), (1.0, True)):
        strategy.ema.slope = slope
        strategy.adx.value = 100.0
        probe = bar(at(DAY, "14:00"), 100, c=110)
        assert (strategy._on_15m(probe, fresh=True) is not None) is ok
        strategy._bars.pop()
        strategy._bars.appendleft(bar(at(DAY, "09:00")))


def test_rank_sides() -> None:
    def hours(*rows: tuple[float, int]) -> dict[int, OpeningHour]:
        return {i: OpeningHour(*r) for i, r in enumerate(rows)}

    base = [(0.0, 0), (0.02, 1), (-0.01, -1), (0.01, 1), (-0.005, -1)]
    assert rank_sides(hours(*base)) == {1: Side.LONG, 2: Side.SHORT}
    base[1], base[2] = (0.02, -1), (-0.01, 1)  # wrong side of VWAP: no second-best substitute
    assert rank_sides(hours(*base)) == {}
    assert rank_sides(hours(*[(0.01, 1)] * 5)) == {}  # nothing beats the basket


def nse_day(day: date, step: float, count: int = 24) -> list[Bar]:
    """Trends ``step`` per bar for the first hour, then holds, then breaks on the 10:55 bar."""
    out: list[Bar] = []
    for i, b in enumerate(flat(day, "09:15", count)):
        move = step * min(i, 11) + (4 * step if i >= 20 else 0)
        out.append(bar(b.ts, 100 + move, 100.3 + move, 99.7 + move))
    return out


def rs_run(days: dict[date, list[float]]) -> BacktestResult:
    universe = [
        SymbolData(f"S{k}", EQ, [b for d, steps in days.items() for b in nse_day(d, steps[k])])
        for k in range(5)
    ]
    return Backtester(NO_SLIP).run(universe, rs_momentum_factory())


def test_rs_trades_only_leader_and_laggard_on_breakout() -> None:
    steps = [0.1, 0.02, -0.02, -0.1, 0.05]
    days = {d: steps for d in weekdays(2)}  # ATR needs 14 bars: second day trades
    result = rs_run(days)
    got = {(t.symbol, t.side) for t in result.trades}
    assert got == {("S0", Side.LONG), ("S3", Side.SHORT)}
    # the 10:45-11:00 bar breaks; the fill is the next 5m open
    assert {t.entry_ts for t in result.trades} == {at(weekdays(2)[1], "11:00")}


def test_rs_requires_all_five_complete_first_hours() -> None:
    steps = [0.1, 0.02, -0.02, -0.1, 0.05]
    universe = [SymbolData(f"S{k}", EQ, [b for d in weekdays(2) for i, b in
                enumerate(nse_day(d, steps[k])) if not (k == 4 and i == 5)]) for k in range(5)]
    assert Backtester(NO_SLIP).run(universe, rs_momentum_factory()).trades == ()


def test_rank_is_frozen_at_1015_and_independent_of_symbol_order() -> None:
    board = RankBoard()
    members = [RsMomentum(board) for _ in range(5)]
    for s in members:
        s.start_session(DAY, session_times(EQ.segment.exchange, DAY))
    paths = [nse_day(DAY, step) for step in (0.1, 0.02, -0.02, -0.1, 0.05)]
    for i in range(12):
        for k, s in enumerate(members):
            s.on_bar(paths[k][i])
            if i < 11 or k < 4:
                assert all(board.side(DAY, m) is None for m in range(5))  # nothing early
    frozen = [board.side(DAY, m) for m in range(5)]
    assert frozen == [Side.LONG, None, None, Side.SHORT, None]
    # symbol 1 explodes later: the 10:15 ranking must not move
    for i in range(12, 24):
        for k, s in enumerate(members):
            s.on_bar(bar(paths[k][i].ts, 500) if k == 1 else paths[k][i])
    assert [board.side(DAY, m) for m in range(5)] == frozen
    assert board.side(NEXT, 0) is None  # yesterday's rank never leaks into today

    data = [SymbolData(f"S{k}", EQ, noisy(weekdays(20), "09:15", 75, k)) for k in range(5)]
    runs = [Backtester(NO_SLIP).run(u, rs_momentum_factory()).trades for u in (data, data[::-1])]
    assert runs[0]
    assert sorted(runs[0], key=lambda t: (t.entry_ts, t.symbol)) == sorted(
        runs[1], key=lambda t: (t.entry_ts, t.symbol))


# --- no look-ahead, end to end ---------------------------------------------------------------


def decisions(strategies: list[IntradayStrategy], paths: list[list[Bar]], exchange_spec_nse: bool
              ) -> list[list[Signal | None]]:
    exchange = (EQ if exchange_spec_nse else CRUDE).segment.exchange
    out: list[list[Signal | None]] = [[] for _ in strategies]
    day: date | None = None
    for i in range(len(paths[0])):
        for k, s in enumerate(strategies):
            b = paths[k][i]
            if b.ts.date() != day:
                for x in strategies:
                    x.start_session(b.ts.date(), session_times(exchange, b.ts.date()))
                day = b.ts.date()
            out[k].append(s.on_bar(b))
    return out


@pytest.mark.parametrize("name", [*MCX_HYPOTHESES, "nse"])
def test_future_bars_never_change_past_signals(name: str) -> None:
    nse = name == "nse"
    days = weekdays(40)
    count, n = (75, 5) if nse else (170, 1)
    paths = [noisy(days, "09:15" if nse else "09:00", count, k) for k in range(n)]

    def fresh() -> list[IntradayStrategy]:
        factory = rs_momentum_factory() if nse else MCX_HYPOTHESES[name]
        return [factory() for _ in range(n)]

    full = decisions(fresh(), paths, nse)
    assert any(s is not None for path in full for s in path)  # the test must have teeth
    firing = [i for i in range(len(paths[0])) if any(p[i] is not None for p in full)]
    for cut in (firing[0] + 1, firing[len(firing) // 2] + 1, firing[-1] + 1):
        mangled = [p[:cut] + [Bar(b.ts, b.open * 3, b.high * 3, b.low * 3, b.close * 3, 9e6)
                              for b in p[cut:]] for p in paths]
        again = decisions(fresh(), mangled, nse)
        assert [p[:cut] for p in again] == [p[:cut] for p in full]
