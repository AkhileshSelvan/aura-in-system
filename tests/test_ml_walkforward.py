from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal as D
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

import src.ml.walk_forward as wf
from src.backtest.engine import Backtester
from src.backtest.models import BacktestConfig, Bar, Side, SymbolData
from src.ml.features import (
    FEATURES,
    TOP2_BOTH,
    WINDOW,
    Candidate,
    Key,
    _Stock,
    candidate_trades,
    extract_features,
    load_dev_universe,
    session_paths,
    sized,
    to_candidates,
)
from src.strategy.hypotheses import RsMomentum, rs_momentum_factory
from tests.test_backtest_engine import EQ
from tests.test_hypotheses import noisy, weekdays

DAYS = weekdays(45)
UNIVERSE = [SymbolData(f"S{k}", EQ, noisy(DAYS, "09:15", 75, k)) for k in range(6)]
CONFIG = sized(1, D(3))
TRADES = candidate_trades(UNIVERSE, CONFIG)
PATHS = session_paths(UNIVERSE, set(TRADES))
CANDS = to_candidates(TRADES, PATHS)
ROWS = extract_features(UNIVERSE, CANDS)
COL = {f: i for i, f in enumerate(FEATURES)}


def wreck(bar: Bar) -> Bar:
    return Bar(bar.ts, bar.open * 3, bar.high * 5, bar.low / 4, bar.close * 2, bar.volume * 99 + 7)


# --- vault ----------------------------------------------------------------------------------


def test_vault_paths_are_rejected(tmp_path: Path) -> None:
    vault = tmp_path / "sealed_vault"
    vault.mkdir()
    (tmp_path / "dev").symlink_to(vault)
    for path in (vault, vault / "dev", tmp_path / "SEALED_VAULT", tmp_path / "dev"):
        with pytest.raises(PermissionError):
            load_dev_universe(path)
    with pytest.raises(PermissionError):
        load_dev_universe(tmp_path)  # any folder other than dev


def test_dev_file_linked_into_the_vault_is_rejected(tmp_path: Path) -> None:
    vault, dev = tmp_path / "sealed_vault", tmp_path / "dev"
    vault.mkdir()
    dev.mkdir()
    name = "NSE_RELIANCE-EQ_FIVE_MINUTE.parquet"
    (vault / name).write_bytes(b"never read")
    (dev / name).symlink_to(vault / name)
    with pytest.raises(PermissionError):
        load_dev_universe(dev)


def test_sessions_after_the_dev_silo_are_rejected() -> None:
    with pytest.raises(PermissionError):
        wf.make_folds([], [date(2024, 11, 19), date(2024, 11, 20)], [2024])


# --- feature causality ----------------------------------------------------------------------


def test_there_are_enough_candidates() -> None:
    assert len(CANDS) > 40
    assert {c.side for c in CANDS} == set(Side)
    assert all(c.decided <= c.entry_ts for c in CANDS)


@pytest.mark.parametrize("n", range(0, len(CANDS), 7))
def test_mutating_bars_after_the_signal_never_changes_a_feature(n: int) -> None:
    t = CANDS[n].decided
    mutated = [replace(d, bars=[wreck(b) if b.end > t else b for b in d.bars]) for d in UNIVERSE]
    assert not np.array_equal(
        [b.close for b in mutated[0].bars], [b.close for b in UNIVERSE[0].bars])
    same = [i for i, c in enumerate(CANDS) if c.decided <= t]
    got = extract_features(mutated, [CANDS[i] for i in same])
    np.testing.assert_array_equal(got, [ROWS[i] for i in same])


def test_mutating_the_signal_bar_itself_is_visible() -> None:
    c = CANDS[-1]
    moved = [replace(d, bars=[wreck(b) if b.end == c.decided else b for b in d.bars])
             for d in UNIVERSE]
    assert extract_features(moved, [c])[0] != ROWS[-1]


def test_features_match_a_direct_calculation() -> None:
    c, row = CANDS[-1], ROWS[-1]
    day, sign = c.decided.date(), c.side.sign
    today = {d.symbol: [b for b in d.bars if b.ts.date() == day and b.end <= c.decided]
             for d in UNIVERSE}
    rets = {s: bs[11].close / bs[0].open - 1 for s, bs in today.items()}
    mean = sum(rets.values()) / len(rets)
    above: dict[str, bool] = {}
    for s, bs in today.items():
        vol = sum(b.volume for b in bs)
        vwap = sum((b.high + b.low + b.close) / 3 * b.volume for b in bs) / vol
        above[s] = bs[-1].close > vwap
    breadth = sum(above.values()) / len(above)
    data = next(d for d in UNIVERSE if d.symbol == c.symbol)
    early = [b for b in data.bars if b.ts.time() < RsMomentum.RANK_AT]
    hours = [sum(b.volume for b in early if b.ts.date() == d) for d in DAYS if d <= day]
    expected = {
        "direction": sign, "stock_ret_1h": rets[c.symbol], "basket_ret_1h": mean,
        "excess_ret_1h": rets[c.symbol] - mean, "dir_x_basket_ret": sign * mean,
        "basket_breadth": breadth, "dir_x_breadth": sign * (breadth - 0.5),
        "rvol_1h": hours[-1] / float(np.median(hours[-1 - WINDOW:-1])),
    }
    for name, value in expected.items():
        assert row[COL[name]] == pytest.approx(value), name

    def closes(sym: SymbolData) -> list[float]:
        return [[b.close for b in sym.bars if b.ts.date() == d][-1] for d in DAYS if d < day]

    per_stock = [[b / a - 1 for a, b in pairwise(closes(d))] for d in UNIVERSE]
    basket = np.mean(per_stock, axis=0)[-WINDOW:]
    assert row[COL["basket_vol_20d"]] == pytest.approx(np.std(basket, ddof=1) * 252**0.5)

    past = [d for d in DAYS if d < day][-WINDOW - 1:]
    ohlc = [[b for b in data.bars if b.ts.date() == d] for d in past]
    tr = [max(max(b.high for b in cur), prev[-1].close) - min(min(b.low for b in cur),
                                                              prev[-1].close)
          for prev, cur in pairwise(ohlc)]
    hour = today[c.symbol][:12]
    span = max(b.high for b in hour) - min(b.low for b in hour)
    assert row[COL["range_compression"]] == pytest.approx(span / np.mean(tr))
    assert row[COL["vwap_dist_atr"]] > 0 and row[COL["atr_pct"]] > 0


def test_price_scale_break_is_not_a_return_and_rescales_the_daily_atr() -> None:
    def day_bars(day: date, scale: float) -> list[Bar]:
        return [Bar(b.ts, 100 * scale, 102 * scale, 99 * scale, 100 * scale, 10)
                for b in noisy([day], "09:15", 75, 1)]

    stock = _Stock()
    rets = []
    for i, day in enumerate(DAYS[:22]):
        rets.append(stock.finish_session())
        bars = day_bars(day, 10.0 if i == 21 else 1.0)
        stock.start_session(day, bars[0])
        for b in bars:
            stock.update(b)
    assert stock.daily_atr() == pytest.approx(30)  # 3 points, in the new scale
    assert stock.finish_session() is None
    assert all(r is not None and r[1] == 0 for r in rets[2:])


# --- folds ----------------------------------------------------------------------------------


def calendar() -> list[date]:
    day, out = date(2016, 10, 3), []
    while day <= wf.DEV_END:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


SESSIONS = calendar()


def test_walk_forward_is_purged_expanding_and_ordered() -> None:
    days = [d for d in SESSIONS for _ in range(2)]
    folds = wf.make_folds(days, SESSIONS)
    assert [f.year for f in folds] == [2019, 2020, 2021, 2022, 2023, 2024]
    for f in folds:
        start = next(d for d in SESSIONS if d.year == f.year)
        boundary = SESSIONS[SESSIONS.index(start) - 5]
        train = [days[i] for i in f.train]
        assert f.test_start == start
        assert max(train) < boundary  # strictly before test_start - 5 trading days
        assert SESSIONS.index(start) - SESSIONS.index(max(train)) == 6  # exactly five dropped
        assert min(train) == SESSIONS[0]
        assert {days[i].year for i in f.test} == {f.year}
    assert all(set(a.train) < set(b.train) for a, b in pairwise(folds))
    stitched = np.concatenate([f.test for f in folds])
    assert len(set(stitched)) == len(stitched)
    assert days[stitched[-1]] == wf.DEV_END


def test_inner_split_is_the_chronological_tail_without_straddling_a_session() -> None:
    days = [d for d in SESSIONS[:100] for _ in range(3)]
    fit, val = wf.inner_split(days)
    assert np.array_equal(np.concatenate([fit, val]), np.arange(300))
    assert days[fit[-1]] < days[val[0]]
    assert 45 <= len(val) < 48
    with pytest.raises(ValueError, match="chronological"):
        wf.inner_split(days[::-1])


# --- training -------------------------------------------------------------------------------

RNG = np.random.default_rng(0)
ML_DAYS = SESSIONS[::2]
X = RNG.normal(size=(len(ML_DAYS), len(FEATURES)))
Y = (X[:, 0] + RNG.normal(size=len(ML_DAYS)) > 0).astype(np.int64)


def test_calibration_is_fitted_only_on_the_inner_validation_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[wf.Floats, wf.Ints]] = []
    real = wf.fit_platt

    def spy(margin: wf.Floats, y: wf.Ints) -> object:
        calls.append((margin, y))
        return real(margin, y)

    monkeypatch.setattr(wf, "fit_platt", spy)
    oof = wf.walk_forward(X, Y, ML_DAYS, SESSIONS)
    assert len(calls) == 6
    for (margin, y), r in zip(calls, oof.reports, strict=True):
        val = r.fold.train[r.model.val_rows]
        np.testing.assert_array_equal(y, Y[val])
        np.testing.assert_array_equal(margin, r.model.margin(X[val]))
        assert not set(val) & set(r.fold.test)
        assert not set(val) & set(r.fold.train[r.model.fit_rows])
        assert max(ML_DAYS[i] for i in val) < r.fold.purge_from
        again = real(margin, y)
        assert r.model.slope == float(again.coef_[0, 0])


def test_test_fold_and_purged_rows_cannot_influence_a_model() -> None:
    base = wf.walk_forward(X, Y, ML_DAYS, SESSIONS, [2021])
    fold = base.reports[0].fold
    x2, y2 = X.copy(), Y.copy()
    outside = np.setdiff1d(np.arange(len(Y)), fold.train)  # purged, test and later rows
    assert len(outside) > len(fold.test)
    y2[outside] = 1 - y2[outside]
    changed = np.setdiff1d(outside, fold.test)
    x2[changed] = 50.0
    other = wf.walk_forward(x2, y2, ML_DAYS, SESSIONS, [2021])
    np.testing.assert_array_equal(base.proba, other.proba)
    assert base.reports[0].model.slope == other.reports[0].model.slope


def test_probabilities_rank_and_calibrate_a_real_signal() -> None:
    oof = wf.walk_forward(X, Y, ML_DAYS, SESSIONS)
    y = Y[oof.rows]
    score, base = wf.brier(oof.proba, y), wf.brier(oof.train_base, y)
    area = wf.auc(oof.proba, y)
    assert score is not None and base is not None and area is not None
    assert score < base and area > 0.7
    assert oof.importances()[0][0] == FEATURES[0]


def test_parameters_are_the_pre_registered_ones() -> None:
    spec = {"max_depth": 3, "num_leaves": 7, "min_child_samples": 40, "colsample_bytree": 0.7,
            "subsample": 0.8, "learning_rate": 0.03, "reg_lambda": 5.0, "n_estimators": 400,
            "random_state": 42}
    assert {k: wf.PARAMS[k] for k in spec} == spec
    assert wf.PARAMS["subsample_freq"] == 1  # otherwise subsample is silently ignored
    assert (wf.CUTOFFS, wf.MAX_OPEN, wf.PURGE_SESSIONS) == ((0.45, 0.50, 0.55), 2, 5)


# --- portfolio replay -----------------------------------------------------------------------


@pytest.mark.parametrize("percent", ["2.0", "0.001"])
def test_uncapped_replay_reproduces_the_engine_including_its_breaker(percent: str) -> None:
    config = replace(CONFIG, daily_loss_percent=D(percent))
    result = Backtester(config).run(UNIVERSE, rs_momentum_factory(len(UNIVERSE), TOP2_BOTH))
    out = wf.replay(CANDS, [1.0] * len(CANDS), TRADES, PATHS, config, 0.5, max_open=99)
    assert set(out.trades) == set(result.trades)
    if percent == "0.001":
        assert result.breaker_days
        assert out.skipped_halt > 0
        assert len(out.trades) + out.skipped_halt == len(CANDS)


def test_replay_cap_prefers_probability_on_the_same_bar_only() -> None:
    day = DAYS[30]
    pool = list(TRADES.values())[:4]
    ten = CANDS[0].entry_ts.replace(year=day.year, month=day.month, day=day.day,
                                    hour=10, minute=30)
    cands: list[Candidate] = []
    trades: dict[Key, object] = {}
    starts = [ten, ten, ten, ten + timedelta(minutes=30)]
    for i, (t, at) in enumerate(zip(pool, starts, strict=True)):
        cands.append(Candidate(f"S{i}", t.side, at, at))
        trades[f"S{i}", day] = replace(t, symbol=f"S{i}", entry_ts=at,
                                       exit_ts=at + timedelta(minutes=30))
    paths: dict[Key, tuple[Bar, ...]] = {c.key: () for c in cands}
    loose = BacktestConfig(daily_loss_percent=D(100))

    def names(proba: list[float], cut: float = 0.5) -> list[str]:
        got = wf.replay(cands, proba, trades, paths, loose, cut)  # type: ignore[arg-type]
        return [t.symbol for t in got.trades]

    assert names([0.6, 0.9, 0.7, 0.55]) == ["S1", "S2", "S3"]  # slots free at the exit close
    assert names([0.6, 0.6, 0.7, 0.4]) == ["S0", "S2"]  # tie broken by symbol, not outcome
    assert names([0.49, 0.5, 0.3, 0.99]) == ["S1", "S3"]
    assert names([0.4] * 4) == []
