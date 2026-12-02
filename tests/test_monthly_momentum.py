from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtest.swing_engine import (
    Fill,
    Holding,
    Orders,
    Session,
    SwingBacktester,
    SwingConfig,
    SwingExit,
    SwingResult,
    TaxLedger,
    affordable_qty,
    compute_swing_metrics,
    estimate_post_tax,
    load_swing_universe,
    realized_gains,
)
from src.risk.indian_costs import LegCost
from src.strategy.swing_baselines import (
    MONTHLY_STRATEGIES,
    MonthlyMomentum,
    MonthlyMomentumRegime,
)
from tests.test_swing_engine import FREE, Script, enter, flat, key, run, session, walk

D = Decimal
NO_COST = LegCost(*[D(0)] * 8)


@pytest.mark.parametrize("name", ["sealed_vault", "SEALED_VAULT"])
def test_vault_paths_rejected(tmp_path: Path, name: str) -> None:
    with pytest.raises(PermissionError):
        load_swing_universe(tmp_path / name, ["X"])
    (tmp_path / name).mkdir()
    (tmp_path / "link").symlink_to(tmp_path / name)
    with pytest.raises(PermissionError):
        load_swing_universe(tmp_path / "link", ["X"])


# --- strategies ----------------------------------------------------------------------------


def universe(n: int = 600) -> dict[str, pd.DataFrame]:
    return {f"S{i:02}": walk(i, n) for i in range(16)}


@pytest.mark.parametrize("name", list(MONTHLY_STRATEGIES))
def test_month_end_signal_fills_next_session_0920_without_look_ahead(name: str) -> None:
    make, frames = MONTHLY_STRATEGIES[name], universe()
    days = list(frames["S00"].index)
    ends = [a for a, b in pairwise(days) if a.month != b.month and a > days[400]]
    cut = ends[2]  # a month-end decision made exactly at the cut
    garbled = {}
    for i, (s, f) in enumerate(frames.items()):
        g = f.copy()
        g.loc[g.index > cut, ["open", "high", "low", "close"]] *= 0.4 + 0.1 * i
        garbled[s] = g
    engine = SwingBacktester(SwingConfig())
    a = engine.run(frames, make(frames), days[251])
    b = engine.run(garbled, make(garbled), days[251])
    after = days[days.index(cut) + 1]
    # the 09:20 print of the next session is untouched, so its fills match too
    assert len(key(a, after)) > 20 and any(f.day == after for f in a.fills)
    assert key(a, after) == key(b, after)
    assert a.fills != b.fills
    previous = {y: x for x, y in pairwise(days)}
    for fill in a.fills:
        if fill.day == days[-1] and not fill.is_buy:
            continue  # liquidation at the end of the data
        assert previous[fill.day].month != fill.day.month
        assert fill.raw == D(str(frames[fill.symbol].loc[fill.day, "exec_open_0920"]))
    assert a.max_positions <= 6


def test_needs_252_sessions_of_returns() -> None:
    frames = universe()
    days = list(frames["S00"].index)
    s = MonthlyMomentum(frames)
    assert s.scores(days[251]) == {}
    assert len(s.scores(days[252])) == 16


def test_score_is_mean_of_vol_adjusted_zscores() -> None:
    frames = universe()
    day = frames["S00"].index[400]
    parts = []
    for n in (126, 252):
        raw = []
        for f in frames.values():
            c = f["close"].to_numpy()[:401]
            rets = (c[1:] / c[:-1] - 1)[-n:]
            raw.append((c[-1] / c[-1 - n] - 1) / rets.std(ddof=1))
        values = np.array(raw)
        parts.append((values - values.mean()) / values.std())
    expected = (parts[0] + parts[1]) / 2
    assert list(MonthlyMomentum(frames).scores(day).values()) == pytest.approx(expected)


class Fixed(MonthlyMomentum):
    """Month-end ranking S00 > S01 > ..."""

    def scores(self, day: date) -> dict[str, float]:
        return {s: -float(i) for i, s in enumerate(self.symbols)}


def month_end(f: pd.DataFrame) -> Session:
    days = list(f.index)
    i = next(i for i in range(300, len(days)) if days[i].month != days[i + 1].month)
    return session(f, i)


def test_buffer_boundaries_and_weights() -> None:
    frames = universe()
    s, end = Fixed(frames), month_end(frames["S00"])
    assert s.on_close(session(frames["S00"], end.index - 1), {}) == Orders()
    top = s.on_close(end, {}).weights
    assert top is not None and list(top) == [f"S{i:02}" for i in range(6)]
    assert D("0.9999") < sum(top.values()) <= 1
    held = {x: Holding(1, 0) for x in ("S08", "S09")}  # ranks 9 and 10
    kept = s.on_close(end, held).weights
    assert kept is not None and list(kept) == ["S00", "S01", "S02", "S03", "S04", "S08"]


def test_buffer_reduces_churn() -> None:
    class Unbuffered(MonthlyMomentum):
        keep_rank = 6

    frames = universe(900)
    start = frames["S00"].index[251]
    results = [SwingBacktester(SwingConfig()).run(frames, make(frames), start)
               for make in (MonthlyMomentum, Unbuffered)]

    def opened(r: SwingResult) -> int:
        held, count = dict.fromkeys(frames, 0), 0
        for f in r.fills:
            count += f.is_buy and held[f.symbol] == 0
            held[f.symbol] += f.qty if f.is_buy else -f.qty
        return count

    assert 6 < opened(results[0]) < opened(results[1])
    buffered, plain = (compute_swing_metrics(r) for r in results)
    assert buffered.turnover < plain.turnover


def test_regime_trend_filter_and_half_exposure() -> None:
    class FixedRegime(MonthlyMomentumRegime):
        scores = Fixed.scores

    frames = universe()
    s, end = FixedRegime(frames), month_end(frames["S00"])
    recent = slice(end.index - 149, end.index + 1)
    trending = [x for x in s.symbols
                if s.close[x][end.day] > frames[x]["close"].iloc[recent].mean()]
    assert 6 < len(trending) < 16
    s.risk_off[end.day] = False
    full = s.on_close(end, {}).weights
    assert full is not None and list(full) == trending[:6]
    s.risk_off[end.day] = True
    half = s.on_close(end, {}).weights
    assert half is not None and list(half) == trending[:3]
    assert D("0.4999") < sum(half.values()) <= D("0.5")


def test_regime_index_against_sma200_and_empty_book() -> None:
    n = 400
    up = np.linspace(100, 300, n)
    down = np.concatenate([np.linspace(100, 300, 300), np.linspace(298, 120, 100)])
    rising = MonthlyMomentumRegime({"A": flat(up.tolist()), "B": flat((up * 2).tolist())})
    frames = {"A": flat(down.tolist()), "B": flat((down * 2).tolist())}
    falling = MonthlyMomentumRegime(frames)
    last = frames["A"].index[-1]
    assert not rising.risk_off[last] and falling.risk_off[last]
    day = next(i for i in range(n - 2, 0, -1)
               if frames["A"].index[i].month != frames["A"].index[i + 1].month)
    # nothing is above its SMA(150): an explicit all-cash rebalance, not "no orders"
    assert falling.on_close(session(frames["A"], day), {}).weights == {}


# --- cash yield ----------------------------------------------------------------------------


def test_daily_cash_accrual() -> None:
    config = SwingConfig(slippage_bps=D(0), cash_annual_yield=D("0.06"))
    r = run({"A": flat([100] * 4)}, Script({}), config)
    value, total = D(500000), D(0)
    for _, equity in r.curve[1:]:
        total += value * D("0.06") / 252
        value += value * D("0.06") / 252
        assert equity == value
    assert r.interest == total and isinstance(r.interest, Decimal)
    assert run({"A": flat([100] * 4)}, Script({}), FREE).interest == 0


def test_only_uninvested_cash_accrues() -> None:
    config = SwingConfig(slippage_bps=D(0), cash_annual_yield=D("0.06"))
    r = run({"A": flat([100] * 5)}, Script({0: enter("A")}, max_slots=2), config)
    buy = r.fills[0]
    first = D(500000) * D("0.06") / 252
    assert buy.qty == affordable_qty(D(500000) + first, D(250000), D(100), config.broker)
    second = r.curve[2][1] - r.curve[1][1]
    assert abs(second - buy.cash_after * D("0.06") / 252) < D("1e-20")  # 28-digit context


@pytest.mark.parametrize(("bad", "error"), [(0.06, TypeError), (D("-0.01"), ValueError)])
def test_yield_must_be_non_negative_decimal(bad: Decimal, error: type[Exception]) -> None:
    with pytest.raises(error):
        SwingConfig(cash_annual_yield=bad)


# --- tax -----------------------------------------------------------------------------------


def fill(day: date, is_buy: bool, qty: int, price: int, cost: LegCost = NO_COST) -> Fill:
    return Fill(day, "A", is_buy, qty, D(price), D(price), cost, D(0))


def result(fills: list[Fill], curve: list[tuple[date, int]]) -> SwingResult:
    return SwingResult("x", FREE, [], fills, [(d, D(v)) for d, v in curve], [D(1)], 1)


def test_365_days_is_short_term_and_366_is_long() -> None:
    day = date(2021, 1, 4)
    for held, long_term in ((365, False), (366, True)):
        gain, = realized_gains([fill(day, True, 1, 100),
                                fill(day + timedelta(held), False, 1, 150)])
        assert (gain.amount, gain.long_term) == (D(50), long_term)


def test_fifo_lots_and_stt_not_deductible() -> None:
    day = date(2021, 1, 4)
    cost = LegCost(D(10), D(99), *[D(0)] * 6)  # Rs 10 brokerage, Rs 99 STT
    gains = realized_gains([
        fill(day, True, 10, 100, cost), fill(day + timedelta(300), True, 10, 200),
        fill(day + timedelta(400), False, 15, 300),
    ])
    assert [(g.amount, g.long_term) for g in gains] == [(D(1990), True), (D(500), False)]


def test_rates_exemption_and_set_off() -> None:
    assert TaxLedger().assess(2020, D(100000), D(0)) == D(20000)
    assert TaxLedger().assess(2020, D(0), D(125000)) == 0
    assert TaxLedger().assess(2020, D(0), D(225000)) == D(12500)
    # a short-term loss offsets LTCG; a long-term loss never offsets STCG
    assert TaxLedger().assess(2020, D(-100000), D(325000)) == D(12500)
    assert TaxLedger().assess(2020, D(100000), D(-50000)) == D(20000)


def test_loss_carry_forward_and_expiry() -> None:
    ledger = TaxLedger()
    assert ledger.assess(2010, D(-100000), D(-40000)) == 0
    assert ledger.assess(2011, D(60000), D(0)) == 0  # Rs 40,000 short and long loss left
    assert ledger.assess(2018, D(50000), D(225000)) == D(50000 - 40000) / 5 + D(60000) / 8
    late = TaxLedger()
    late.assess(2010, D(-100000), D(0))
    assert late.assess(2019, D(100000), D(0)) == D(20000)


def test_post_tax_equity_by_hand() -> None:
    buy, sell, end = date(2021, 5, 3), date(2021, 9, 1), date(2022, 3, 31)
    final = date(2022, 12, 30)
    r = result([fill(buy, True, 1000, 100), fill(sell, False, 1000, 200),
                fill(date(2022, 4, 4), True, 1000, 200), fill(final, False, 1000, 300)],
               [(date(2021, 5, 1), 100000), (end, 200000), (final, 300000)])
    # FY21: 20% of 1,00,000 -> 90% of the book is left; FY22: 20% of 90% of 1,00,000
    equity, paid = estimate_post_tax(r)
    assert (equity, paid) == (D(252000), D(38000))
    assert isinstance(equity, Decimal) and isinstance(paid, Decimal)


def test_metrics_report_post_tax_cagr() -> None:
    n = 420
    frames = {"A": flat(np.linspace(100, 200, n).round(2).tolist())}
    for leave, long_term in ((100, False), (n, True)):
        plan = {0: enter("A"), leave: Orders(exits={"A": SwingExit.SIGNAL})}
        r = run(frames, Script(plan, max_slots=1))
        assert all(g.long_term is long_term for g in realized_gains(r.fills))
        m, (equity, paid) = compute_swing_metrics(r), estimate_post_tax(r)
        span = D((r.curve[-1][0] - r.curve[0][0]).days) / D("365.25")
        assert m.taxes == paid > 0
        assert m.post_tax_cagr_pct == ((equity / 500000) ** (1 / span) - 1) * 100 < m.cagr_pct
        rate = D("0.125") if long_term else D("0.2")
        gain = sum((g.amount for g in realized_gains(r.fills)), D(0))
        assert paid == (gain - (D(125000) if long_term else 0)) * rate
