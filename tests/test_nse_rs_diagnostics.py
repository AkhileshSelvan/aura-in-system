from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal as D
from pathlib import Path

import pandas as pd
import pytest

import scripts.run_nse_rs_diagnostics as diag
from src.backtest.engine import Backtester
from src.backtest.models import Bar, Side, SymbolData
from src.data.scrip_master import NSE_EQUITIES
from src.risk.indian_costs import calculate_round_trip_cost
from src.risk.market_config import Broker
from src.risk.session_calendar import session_times
from src.strategy.hypotheses import (
    OpeningHour,
    RankBoard,
    RsMomentum,
    RsRules,
    rank_sides,
    rs_momentum_factory,
)
from tests.test_backtest_engine import DAY, EQ, NO_SLIP, SPECS, at, bar, flat
from tests.test_hypotheses import noisy, weekdays

DAYS = weekdays(22)
FILTER = diag.FILTERED
STEPS = [0.2, 0.02, -0.02, -0.2, 0.05]


def hour_bars(day: date, step: float, volume: float, after: float | None = None) -> list[Bar]:
    """First hour trending ``step`` a bar; optional later bars at ``after`` with huge volume."""
    out = [bar(b.ts, 100 + step * i, v=volume) for i, b in enumerate(flat(day, "09:15", 12))]
    if after is not None:
        out += [bar(b.ts, after, v=1e9) for b in flat(day, "10:15", 60)]
    return out


class Spy(RankBoard):
    def __init__(self, size: int = 5, rules: RsRules = FILTER) -> None:
        super().__init__(size, rules)
        self.posts: dict[tuple[date, int], OpeningHour] = {}

    def post(self, day: date, member: int, hour: OpeningHour) -> None:
        self.posts[day, member] = hour
        super().post(day, member, hour)


def feed(strategy: RsMomentum, bars: dict[date, list[Bar]]) -> None:
    for day, items in bars.items():
        strategy.start_session(day, session_times(EQ.segment.exchange, day))
        for b in items:
            strategy.on_bar(b)


def rel_volumes(bars: dict[date, list[Bar]]) -> list[float | None]:
    board = Spy()
    feed(RsMomentum(board), bars)
    return [board.posts[d, 0].rel_volume for d in bars if (d, 0) in board.posts]


# --- selection rules ------------------------------------------------------------------------


def hours(*rows: tuple[float, int, float | None]) -> dict[int, OpeningHour]:
    return {i: OpeningHour(*r) for i, r in enumerate(rows)}


def test_top_two_and_direction_filters() -> None:
    h = hours((0.03, 1, None), (0.02, 1, None), (0.0, 1, None), (-0.02, -1, None),
              (-0.03, -1, None), (0.0, -1, None))
    assert rank_sides(h, diag.TOP1) == {0: Side.LONG, 4: Side.SHORT}
    assert rank_sides(h, diag.TOP2) == {
        0: Side.LONG, 1: Side.LONG, 3: Side.SHORT, 4: Side.SHORT}
    assert rank_sides(h, diag.LONG) == {0: Side.LONG}
    assert rank_sides(h, diag.SHORT) == {4: Side.SHORT}


def test_filter_needs_both_conditions_without_substitution() -> None:
    def sides(ret: float, rvol: float | None) -> dict[int, Side]:
        return rank_sides(hours((ret, 1, rvol), (0.015, 1, 9.0), (0.0, 0, 9.0),
                                (-0.015, -1, 9.0), (-ret, -1, 9.0)), FILTER)

    assert sides(0.02, 1.3) == {0: Side.LONG, 4: Side.SHORT}
    assert sides(0.02, 1.29) == {4: Side.SHORT}  # the runner-up never steps in
    assert sides(0.02, None) == {4: Side.SHORT}  # no 20-session history yet
    tight = hours((0.009, 1, 9.0), (0.0, 0, 9.0), (-0.009, -1, 9.0))
    assert rank_sides(tight, FILTER) == {}
    assert rank_sides(tight) == {0: Side.LONG, 2: Side.SHORT}


def test_filter_thresholds_are_the_specified_ones() -> None:
    assert RsRules(min_excess=0.01, min_rel_volume=1.3) == FILTER
    assert (RsMomentum.VOLUME_SESSIONS, RsMomentum.RANK_AT.isoformat()) == (20, "10:15:00")


def test_quorum_is_ninety_percent() -> None:
    assert [RankBoard(n).quorum for n in (5, 10, 20)] == [5, 9, 18]
    board = RankBoard(20)
    for k in range(18):
        assert board.side(DAY, 0) is None
        board.post(DAY, k, OpeningHour(-k / 100, 1 if k == 0 else -1))
    assert (board.side(DAY, 0), board.side(DAY, 17)) == (Side.LONG, Side.SHORT)
    assert board.side(DAY, 19) is None


# --- causality ------------------------------------------------------------------------------


def test_relative_volume_uses_previous_twenty_first_hours_only() -> None:
    volumes = [float(v) for v in range(100, 100 + len(DAYS))]
    got = rel_volumes({d: hour_bars(d, 0.1, v) for d, v in zip(DAYS, volumes, strict=True)})
    assert got[:20] == [None] * 20
    assert got[20] == pytest.approx(120 / 109.5)  # median of 100..119, today excluded
    assert got[21] == pytest.approx(121 / 110.5)  # rolled on by exactly one session


def test_relative_volume_ignores_after_hour_and_future_bars() -> None:
    plain = {d: hour_bars(d, 0.1, 100) for d in DAYS}
    busy = {d: hour_bars(d, 0.1, 100, after=500) for d in DAYS}
    assert rel_volumes(plain) == rel_volumes(busy)
    spiked = plain | {DAYS[-1]: hour_bars(DAYS[-1], 0.1, 10_000)}
    assert rel_volumes(spiked)[:-1] == rel_volumes(plain)[:-1]
    assert rel_volumes(spiked)[-1] == pytest.approx(100)


def test_incomplete_first_hour_neither_ranks_nor_joins_the_history() -> None:
    bars = {d: hour_bars(d, 0.1, 100) for d in DAYS}
    bars[DAYS[3]] = bars[DAYS[3]][1:]
    got = rel_volumes(bars)
    assert len(got) == len(DAYS) - 1
    assert got == [None] * 20 + [1.0]


def test_dispersion_is_frozen_at_1015_and_never_crosses_sessions() -> None:
    board = Spy()
    members = [RsMomentum(board) for _ in range(5)]
    for day in DAYS:
        loud = day == DAYS[-1]
        paths = [hour_bars(day, s, 200 if loud else 100, after=100) for s in STEPS]
        for s in members:
            s.start_session(day, session_times(EQ.segment.exchange, day))
        for i in range(len(paths[0])):
            for k, s in enumerate(members):
                early = i < 11 or (i == 11 and k < 4)
                # a huge late move in another name must not touch today's mean or rank
                b = paths[k][i]
                s.on_bar(bar(b.ts, 900, v=1e9) if i >= 12 and k == 1 else b)
                if early or not loud:
                    assert all(board.side(day, m) is None for m in range(5))
                else:
                    assert [board.side(day, m) for m in range(5)] == [
                        Side.LONG, None, None, Side.SHORT, None]
    assert board.side(DAYS[-1] + timedelta(days=1), 0) is None


def test_trades_before_a_point_do_not_depend_on_later_data() -> None:
    days = weekdays(60)
    cut = days[45]
    full = [SymbolData(f"S{k}", EQ, noisy(days, "09:15", 75, k)) for k in range(5)]
    short = [replace(d, bars=[b for b in d.bars if b.ts.date() <= cut]) for d in full]
    rules = RsRules(min_excess=0.001, min_rel_volume=1.0)  # loose, so noise trades
    runs = [Backtester(NO_SLIP).run(u, rs_momentum_factory(5, rules)).trades
            for u in (full, short)]
    assert runs[1]
    assert tuple(t for t in runs[0] if t.entry_ts.date() <= cut) == runs[1]
    assert min(t.entry_ts for t in runs[1]).date() >= days[20]
    assert all(t.entry_ts.time() >= at(DAY, "10:30").time() for t in runs[1])


def test_filtered_trades_are_a_subset_of_the_signals() -> None:
    data = [SymbolData(f"S{k}", EQ, noisy(weekdays(60), "09:15", 75, k)) for k in range(5)]
    def keys(rules: RsRules) -> set[tuple[str, object]]:
        out = Backtester(NO_SLIP).run(data, rs_momentum_factory(5, rules))
        assert not out.breaker_days
        return {(t.symbol, t.entry_ts) for t in out.trades}

    loose = RsRules(min_excess=0.001, min_rel_volume=1.0)
    assert keys(loose) < keys(RsRules())
    assert keys(diag.LONG) | keys(diag.SHORT) == keys(RsRules())


# --- runner ---------------------------------------------------------------------------------


def write_dev(dev: Path, symbol: str) -> Path:
    dev.mkdir(parents=True, exist_ok=True)
    bars = hour_bars(DAY, 0.1, 100)
    frame = pd.DataFrame({
        "timestamp": pd.DatetimeIndex([b.ts for b in bars]).tz_convert("Asia/Kolkata"),
        **{c: [getattr(b, c) for b in bars] for c in ("open", "high", "low", "close")},
        "volume": [100] * len(bars),
    })
    path = dev / f"NSE_{symbol}_FIVE_MINUTE.parquet"
    frame.to_parquet(path, index=False)
    return path


def test_runner_loads_every_nse_dev_file_baseline_first(tmp_path: Path) -> None:
    dev = tmp_path / "dev"
    with pytest.raises(SystemExit, match="missing dev files"):
        diag.load_universe(dev)
    for s in ("TCS-EQ", *NSE_EQUITIES):
        write_dev(dev, s)
    (dev / "MCX_GOLDM05JAN27FUT_FIVE_MINUTE.parquet").write_bytes(b"not read")
    assert [d.symbol for d in diag.load_universe(dev)] == [*NSE_EQUITIES, "TCS-EQ"]


def test_runner_refuses_the_vault_directly_and_through_links(tmp_path: Path) -> None:
    vault, dev = tmp_path / "sealed_vault", tmp_path / "dev"
    for s in NSE_EQUITIES:
        write_dev(dev, s)
    hidden = write_dev(vault, "TCS-EQ")
    with pytest.raises(PermissionError):
        diag.load_universe(vault)
    (tmp_path / "alias").symlink_to(vault)
    with pytest.raises(PermissionError):
        diag.load_universe(tmp_path / "alias")
    (dev / hidden.name).symlink_to(hidden)
    with pytest.raises(PermissionError):
        diag.load_universe(dev)


def test_best_variant_rule_and_execution_grid() -> None:
    data = [SymbolData(f"S{k}", EQ, noisy(weekdays(60), "09:15", 75, k)) for k in range(5)]
    base = diag.evaluate("a", data, diag.TOP1)
    good = replace(base, metrics=replace(base.metrics, trades=200, pf_net=D("1.1")))
    few = replace(base, metrics=replace(base.metrics, trades=199, pf_net=D(9)))
    worse = replace(good, metrics=replace(good.metrics, pf_net=D("0.9")))
    assert diag.best_variant([worse, few, good]) is good
    assert diag.best_variant([few]) is None
    big = diag.execution(3, D("1.5"))
    assert (big.equity_notional, big.starting_equity, big.slippage_bps) == (
        D(300000), D(1500000), D("1.5"))
    assert diag.execution() == diag.BASE


def test_silverm_is_five_silvermics_with_one_flat_brokerage() -> None:
    mic = SPECS["SILVERMIC"]
    mini = diag.silverm_spec(mic)
    assert (mini.lot_size, mini.rupee_per_point, mini.tick_size) == (D(5), D(5), mic.tick_size)
    one, five = (calculate_round_trip_cost(mic.segment, Broker.ANGEL_ONE, D(90000), D(90500), 1, s)
                 for s in (mic, mini))
    assert one.brokerage == five.brokerage == D(40)
    assert five.gross_pnl == 5 * one.gross_pnl
    assert five.exchange_txn == 5 * one.exchange_txn
    assert five.stt_ctt == 45 and one.stt_ctt == 9  # CTT is rounded per order
