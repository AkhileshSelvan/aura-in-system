from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from decimal import Decimal
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtest.swing_engine import (
    Entry,
    Holding,
    Orders,
    Session,
    StopRule,
    SwingBacktester,
    SwingConfig,
    SwingExit,
    SwingResult,
    SwingStrategy,
    affordable_qty,
    compute_swing_metrics,
    load_swing_universe,
)
from src.data.daily_resampler import load_daily, resample_daily, sanitize_daily
from src.risk.indian_costs import calculate_leg_cost, calculate_round_trip_cost
from src.risk.market_config import Broker, Segment, load_market_config
from src.strategy.swing_baselines import (
    STRATEGIES,
    DonchianBreakout,
    EqualWeightHold,
    MomentumRotation,
    Rsi2Pullback,
    rsi,
)

D = Decimal
CNC = Segment.NSE_EQUITY_DELIVERY
SPEC = load_market_config().instruments["NSE_EQ_DELIVERY"]
FREE = SwingConfig(slippage_bps=D(0))


def weekdays(n: int, start: date = date(2020, 1, 6)) -> list[date]:
    return [d for i in range(n * 2) if (d := start + timedelta(i)).weekday() < 5][:n]


def frame(rows: Sequence[Sequence[float | None]], days: Sequence[date] | None = None
          ) -> pd.DataFrame:
    """open, high, low, close, exec"""
    out = pd.DataFrame(rows, columns=["open", "high", "low", "close", "exec_open_0920"],
                       index=list(days or weekdays(len(rows))), dtype=float)
    out["volume"] = 1000.0
    return out


def flat(prices: Sequence[float]) -> pd.DataFrame:
    return frame([[p, p, p, p, p] for p in prices])


def walk(seed: int, n: int = 420) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 500 * np.exp(np.cumsum(rng.normal(0.0008, 0.018, n)))
    open_ = close * np.exp(rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * 1.006
    low = np.minimum(open_, close) * 0.994
    rows = np.round(np.column_stack([open_, high, low, close, open_ * 1.001]), 2)
    return frame(rows.tolist())


class Script:
    """Replays fixed orders by session index."""

    name = "script"

    def __init__(self, plan: Mapping[int, Orders], max_slots: int = 4,
                 atr: Decimal | None = None) -> None:
        self.plan, self.max_slots, self._atr = plan, max_slots, atr
        self.seen: list[tuple[int, Mapping[str, Holding]]] = []

    def on_close(self, session: Session, holdings: Mapping[str, Holding]) -> Orders:
        self.seen.append((session.index, holdings))
        return self.plan.get(session.index, Orders())

    def atr(self, symbol: str, day: date) -> Decimal | None:
        return self._atr


def run(frames: Mapping[str, pd.DataFrame], strategy: SwingStrategy,
        config: SwingConfig = FREE) -> SwingResult:
    first = min(f.index[0] for f in frames.values())
    return SwingBacktester(config).run(frames, strategy, first)


def enter(*symbols: str, stop: StopRule | None = None) -> Orders:
    return Orders(entries=[Entry(s, stop) for s in symbols])


# --- vault ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["sealed_vault", "SEALED_VAULT"])
def test_vault_paths_rejected(tmp_path: Path, name: str) -> None:
    with pytest.raises(PermissionError):
        load_swing_universe(tmp_path / name, ["X"])
    with pytest.raises(PermissionError):
        load_daily("X", tmp_path / name / "NSE_X_FIVE_MINUTE.parquet")


def test_vault_symlinks_rejected(tmp_path: Path) -> None:
    vault, dev = tmp_path / "sealed_vault", tmp_path / "dev"
    vault.mkdir()
    dev.mkdir()
    (tmp_path / "link").symlink_to(vault)
    with pytest.raises(PermissionError):
        load_swing_universe(tmp_path / "link", ["X"])
    name = "NSE_X_FIVE_MINUTE.parquet"
    (dev / name).symlink_to(vault / name)
    with pytest.raises(PermissionError):
        load_swing_universe(dev, ["X"])


# --- resampling and sanitizer --------------------------------------------------------------


def candles(stamps: Sequence[str], opens: Sequence[float]) -> pd.DataFrame:
    o = np.array(opens, dtype=float)
    return pd.DataFrame({
        "timestamp": pd.to_datetime(list(stamps)).tz_localize("Asia/Kolkata"),
        "open": o, "high": o + 2, "low": o - 2, "close": o + 1,
        "volume": np.arange(1, len(o) + 1, dtype="int64"),
    })


def test_resample_daily() -> None:
    daily = resample_daily(candles(
        ["2020-01-06 09:10", "2020-01-06 09:15", "2020-01-06 09:20", "2020-01-06 15:25",
         "2020-01-07 12:30", "2020-01-07 15:25",  # no 09:20 bar
         "2020-01-08 18:15", "2020-01-08 18:20"],  # Muhurat
        [50, 100, 103, 101, 110, 111, 120, 121]))
    assert list(daily.index) == [date(2020, 1, 6), date(2020, 1, 7)]
    first = daily.loc[date(2020, 1, 6)]
    assert list(first) == [100, 105, 98, 102, 2 + 3 + 4, 103]
    assert np.isnan(daily.loc[date(2020, 1, 7), "exec_open_0920"])


def test_synthetic_ten_for_one_split(caplog: pytest.LogCaptureFixture) -> None:
    raw = frame([[1000, 1010, 990, 1000, 1002], [1005, 1015, 995, 1010, 1006],
                 [103, 104, 100, 102, 102.5]])
    before = raw.copy(deep=True)
    with caplog.at_level(logging.WARNING):
        out, jumps = sanitize_daily("XYZ", raw)
    pd.testing.assert_frame_equal(raw, before)
    assert [(j.day, j.factor) for j in jumps] == [(raw.index[2], 0.1)]
    assert "XYZ" in caplog.text and str(raw.index[2]) in caplog.text and "0.1020" in caplog.text
    assert out.iloc[0][["open", "high", "low", "close", "exec_open_0920"]].tolist() == [
        100, 101, 99, 100, 100.2]
    assert out["volume"].tolist() == pytest.approx([10000, 10000, 1000])
    assert out["open"].iloc[2] / out["close"].iloc[1] == pytest.approx(103 / 101)  # real gap kept


def test_chained_jumps_like_tatasteel() -> None:
    out, jumps = sanitize_daily("T", flat([352, 35.4, 36, 364, 362, 36.5]))
    assert [j.factor for j in jumps] == [0.1, 10, 0.1]
    assert out["close"].tolist() == pytest.approx([35.2, 35.4, 36, 36.4, 36.2, 36.5])
    assert sanitize_daily("T", out)[1] == []


@pytest.mark.parametrize(("price", "found"), [(250, 0), (251, 1), (40, 0), (39, 1)])
def test_jump_thresholds(price: float, found: int) -> None:
    assert len(sanitize_daily("X", flat([100, price]))[1]) == found


# --- fill ordering -------------------------------------------------------------------------


def test_signal_at_close_fills_next_day_0920_with_adverse_slippage() -> None:
    f = frame([[100, 101, 99, 100, 100], [110, 120, 109, 115, 112], [130, 131, 129, 130, 128],
               [140, 141, 139, 140, 139]])
    plan = {0: enter("A"), 1: Orders(exits={"A": SwingExit.SIGNAL})}
    r = run({"A": f}, Script(plan), SwingConfig())
    buy, sell = r.fills
    assert (buy.day, buy.raw, buy.price) == (f.index[1], D(112), D("112.0560"))
    assert (sell.day, sell.raw, sell.price) == (f.index[2], D(128), D("127.9360"))
    assert r.trades[0].hold_days == 1


def test_missing_0920_bar_cancels_entry_and_defers_exit() -> None:
    f = frame([[100] * 5, [100, 100, 100, 100, None], [100] * 5, [100, 100, 100, 100, None],
               [105] * 5, [106] * 5])
    plan = {0: enter("A"), 1: enter("A"), 2: Orders(exits={"A": SwingExit.SIGNAL})}
    r = run({"A": f}, Script(plan))
    assert [x.day for x in r.fills] == [f.index[2], f.index[4]]
    assert r.trades[0].reason is SwingExit.SIGNAL


def key(r: SwingResult, until: date) -> list[tuple[object, ...]]:
    return [(f.day, f.symbol, f.is_buy, f.qty, f.price) for f in r.fills if f.day <= until]


@pytest.mark.parametrize("name", [*STRATEGIES, EqualWeightHold.name])
def test_no_look_ahead(name: str) -> None:
    """Rewriting every bar after D changes nothing decided or filled up to D."""
    make = STRATEGIES.get(name, EqualWeightHold)
    frames = {f"S{i}": walk(i) for i in range(8)}
    days = list(frames["S0"].index)
    cut = days[330]
    start = days[199]
    garbled = {}
    for s, f in frames.items():
        g = f.copy()
        g.loc[g.index > cut, ["open", "high", "low", "close", "exec_open_0920"]] *= 1.7
        garbled[s] = g
    engine = SwingBacktester(SwingConfig())
    a, b = engine.run(frames, make(frames), start), engine.run(garbled, make(garbled), start)
    assert len(key(a, cut)) > 5
    assert key(a, cut) == key(b, cut)
    assert a.fills != b.fills
    assert [c for c in a.curve if c[0] <= cut] == [c for c in b.curve if c[0] <= cut]
    # next-day fills: each uses that day's 09:20 print or, for stops only, another level
    for fill in a.fills:
        if fill.is_buy:
            assert fill.raw == D(str(frames[fill.symbol].loc[fill.day, "exec_open_0920"]))


# --- stops ---------------------------------------------------------------------------------


def test_hard_stop_on_daily_low_and_gap() -> None:
    stop = StopRule(D(3), D(2))
    f = frame([[100] * 5, [100, 101, 94, 100, 100], [100] * 5, [100] * 5])
    r = run({"A": f}, Script({0: enter("A", stop=stop)}))
    assert [(x.day, x.raw) for x in r.fills] == [(f.index[1], D(100)), (f.index[1], D(94))]
    gap = frame([[100] * 5, [100, 101, 95, 100, 100], [90, 92, 89, 91, 91], [100] * 5])
    r = run({"A": gap}, Script({0: enter("A", stop=stop)}))
    assert (r.fills[-1].raw, r.trades[0].reason) == (D(90), SwingExit.STOP)


def test_trailing_stop_uses_prior_closes_and_never_loosens() -> None:
    stop = StopRule(D("2.5"), D(4), trailing=True)
    # entry 100 -> stop 90; close 120 -> stop 110 from the next day only
    f = frame([[100] * 5, [100, 121, 99, 120, 100], [118, 119, 111, 112, 118],
               [112, 113, 105, 106, 112], [106] * 5])
    r = run({"A": f}, Script({0: enter("A", stop=stop)}, atr=D(4)))
    assert (r.fills[1].day, r.fills[1].raw) == (f.index[3], D(110))


# --- costs and accounting ------------------------------------------------------------------


@pytest.mark.parametrize(("broker", "total"), [
    (Broker.ANGEL_ONE, "293.2812"), (Broker.ZERODHA, "237.8212")])
def test_exact_cnc_costs(broker: Broker, total: str) -> None:
    config = SwingConfig(starting_equity=D(200000), slippage_bps=D(0), broker=broker)
    r = run({"A": flat([1000] * 4)}, Script(
        {0: enter("A"), 1: Orders(exits={"A": SwingExit.SIGNAL})}, max_slots=2), config)
    trade, = r.trades
    assert (trade.qty, trade.gross, trade.charges) == (100, D(0), D(total))
    assert r.curve[-1][1] == D(200000) - D(total)
    assert all(isinstance(x, Decimal) for x in (trade.net, *(v for _, v in r.curve)))
    assert trade.charges == calculate_round_trip_cost(
        CNC, broker, D(1000), D(1000), 100, SPEC).total_charges


@pytest.mark.parametrize("broker", list(Broker))
@pytest.mark.parametrize("name", [*STRATEGIES, EqualWeightHold.name])
def test_books_reconcile_and_stay_cash_only(name: str, broker: Broker) -> None:
    make = STRATEGIES.get(name, EqualWeightHold)
    frames = {f"S{i}": walk(i) for i in range(8)}
    config = SwingConfig(broker=broker)
    strategy = make(frames)
    r = SwingBacktester(config).run(frames, strategy, frames["S0"].index[199])
    cash, held = config.starting_equity, dict.fromkeys(frames, 0)
    for f in r.fills:
        leg = calculate_leg_cost(CNC, broker, f.price * f.qty, is_buy=f.is_buy)
        assert f.cost == leg
        sign = 1 if f.is_buy else -1
        cash -= sign * f.price * f.qty + leg.total
        held[f.symbol] += sign * f.qty
        assert cash == f.cash_after >= 0
        assert held[f.symbol] >= 0  # never short
    assert not any(held.values())
    assert cash == r.curve[-1][1]
    net = sum((t.net for t in r.trades), D(0))
    assert abs(net - (cash - config.starting_equity)) < D("1e-15")
    assert 0 < r.max_positions <= strategy.max_slots
    assert all(0 <= e <= 1 for e in r.exposure)
    m = compute_swing_metrics(r)
    assert abs(m.zero_cost - m.costs - m.net) < D("1e-15")


def test_slots_and_equal_weight_sizing() -> None:
    frames = {s: flat([100] * 4) for s in "ABCDEF"}
    r = run(frames, Script({0: enter(*"ABCDEF")}))
    buys = [f for f in r.fills if f.is_buy]
    assert [f.symbol for f in buys] == list("ABCD")
    assert [f.qty for f in buys[:3]] == [1250] * 3
    assert buys[3].qty == 1243  # 4 x Rs 171.9 charges leave Rs 124,312 for the last slot
    assert buys[3].cash_after >= 0
    assert r.max_positions == 4


def test_affordable_qty_is_maximal() -> None:
    for cash in ("99", "105", "1000", "100150", "499999.37"):
        qty = affordable_qty(D(cash), D(10**9), D(100), Broker.ANGEL_ONE)

        def need(q: int) -> Decimal:
            value = D(100) * q
            return value + calculate_leg_cost(CNC, Broker.ANGEL_ONE, value, is_buy=True).total

        assert qty == 0 or need(qty) <= D(cash)
        assert need(qty + 1) > D(cash)


def test_overweight_and_bad_config_rejected() -> None:
    plan = {0: Orders(weights={"A": D("0.6"), "B": D("0.5")})}
    with pytest.raises(ValueError, match="at most 1"):
        run({"A": flat([100] * 3), "B": flat([100] * 3)}, Script(plan))
    with pytest.raises(ValueError):
        SwingConfig(starting_equity=D(0))
    with pytest.raises(TypeError):
        SwingConfig(slippage_bps=5.0)  # type: ignore[arg-type]


def test_partial_sell_splits_basis() -> None:
    r = run({"A": flat([100, 100, 150, 150])}, Script(
        {0: Orders(weights={"A": D("0.5")}), 1: Orders(weights={"A": D("0.25")})}))
    trim, final = r.trades
    assert trim.reason is SwingExit.REBALANCE and final.reason is SwingExit.END_OF_DATA
    assert trim.gross == D(50) * trim.qty and final.gross == D(50) * final.qty
    assert trim.qty + final.qty == 2500


# --- metrics -------------------------------------------------------------------------------


def test_metrics_by_hand() -> None:
    f = flat([100, 100, 120, 90, 110])
    r = run({"A": f}, Script({0: enter("A")}, max_slots=1))
    m = compute_swing_metrics(r)
    values = [v for _, v in r.curve]
    assert m.max_drawdown_pct == (values[2] - values[3]) / values[2] * 100
    assert m.net == values[-1] - D(500000) == r.trades[0].net
    assert m.by_year[2020][0] == (values[-1] / values[0] - 1) * 100
    assert m.calmar is not None and m.calmar == m.cagr_pct / m.max_drawdown_pct
    daily = np.array([float(b / a - 1) for a, b in pairwise(values)])
    assert m.sharpe is not None and m.sortino is not None
    assert float(m.sharpe) == pytest.approx(daily.mean() / daily.std(ddof=1) * 252**0.5)
    downside = np.sqrt((np.minimum(daily, 0) ** 2).mean())
    assert float(m.sortino) == pytest.approx(daily.mean() / downside * 252**0.5)


# --- strategy rules ------------------------------------------------------------------------


def session(f: pd.DataFrame, i: int) -> Session:
    return Session(f.index[i], f.index[i + 1] if i + 1 < len(f) else None, i)


def test_rsi_wilder() -> None:
    # gains 2,0,1 / losses 0,1,0 -> up .5,.75 ; first value needs two changes
    out = rsi(pd.Series([10.0, 12.0, 11.0, 12.0]), 2)
    assert out.isna().tolist() == [True, True, False, False]
    assert out.iloc[2] == pytest.approx(100 * 1 / 1.5)
    assert out.iloc[3] == pytest.approx(100 * 1 / 1.25)


def test_rsi2_ranks_most_oversold_and_exits() -> None:
    up = list(np.linspace(100, 200, 210))
    frames = {"A": flat([*up, 198, 196, 195]), "B": flat([*up, 198, 196, 180]), "C": flat([*up,
              202, 203, 204])}
    s = Rsi2Pullback(frames)
    orders = s.on_close(session(frames["A"], 212), {})
    assert [e.symbol for e in orders.entries] == ["B", "A"]
    assert orders.entries[0].stop is not None and orders.entries[0].stop.mult == 3
    held = {"C": Holding(1, 211), "A": Holding(1, 203), "B": Holding(1, 204)}
    exits = s.on_close(session(frames["A"], 212), held).exits
    assert exits == {"C": SwingExit.SIGNAL, "A": SwingExit.MAX_HOLD}


def test_momentum_weekly_hysteresis_and_trend_filter() -> None:
    n = 130
    frames = {}
    for i in range(8):
        steps = np.where(np.arange(n) % 2, 0.012, -0.008) + 0.0004 * (8 - i)
        frames[f"S{i}"] = flat(np.round(100 * np.cumprod(1 + steps), 4).tolist())
    frames["DOWN"] = flat(list(np.linspace(300, 100, n)))
    s = MomentumRotation(frames)
    friday = next(i for i in range(120, n) if frames["S0"].index[i].weekday() == 4)
    assert s.on_close(session(frames["S0"], friday - 1), {"DOWN": Holding(1, 0)}) == Orders()
    orders = s.on_close(session(frames["S0"], friday), {})
    assert [e.symbol for e in orders.entries] == ["S0", "S1", "S2", "S3"]
    held = {x: Holding(1, 0) for x in ("S0", "S5", "S6", "DOWN")}
    orders = s.on_close(session(frames["S0"], friday), held)
    assert set(orders.exits) == {"S6", "DOWN"}  # S5 is rank 6: kept
    assert [e.symbol for e in orders.entries] == ["S1", "S2"]


def test_donchian_needs_quiet_breakout() -> None:
    def build(quiet: bool) -> pd.DataFrame:
        base = np.linspace(100, 130, 150)
        width = np.where(np.arange(150) < 110, 3.0, 0.5 if quiet else 6.0)
        rows = [[c, c + w, c - w, c, c] for c, w in zip(base, width, strict=True)]
        rows.append([138, 139, 137, 138.5, 138])
        return frame(rows)

    frames = {"Q": build(True), "N": build(False)}
    s = DonchianBreakout(frames)
    orders = s.on_close(session(frames["Q"], 150), {})
    assert [e.symbol for e in orders.entries] == ["Q"]
    rule = orders.entries[0].stop
    assert rule is not None and rule.trailing and rule.mult == D("2.5")
    assert s.on_close(session(frames["Q"], 149), {}).entries == []  # below the 20-day high


def test_benchmark_rebalances_at_quarter_ends_only() -> None:
    frames = {"A": flat([100] * 140), "B": flat([50] * 140)}
    s = EqualWeightHold(frames)
    days = list(frames["A"].index)
    hits = [days[i] for i in range(140) if s.on_close(session(frames["A"], i), {}).weights]
    assert hits == [date(2020, 1, 6), date(2020, 3, 31), date(2020, 6, 30)]
