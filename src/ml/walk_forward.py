"""Purged expanding walk-forward meta-labelling and a causal portfolio replay.

Each test year is scored by a model fitted only on earlier sessions, minus a five-session purge.
Cutoffs are fixed in advance; nothing is chosen on a test fold.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from itertools import groupby, pairwise
from typing import Any

import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.backtest.models import BacktestConfig, Bar, Trade, to_decimal
from src.ml.features import FEATURES, Candidate, Key

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

TEST_YEARS = (2019, 2020, 2021, 2022, 2023, 2024)
DEV_END = date(2024, 11, 19)
PURGE_SESSIONS = 5
INNER_FRACTION = 0.15
EARLY_STOPPING = 50
CUTOFFS = (0.45, 0.50, 0.55)
MAX_OPEN = 2
PARAMS: dict[str, Any] = {
    "max_depth": 3, "num_leaves": 7, "min_child_samples": 40, "colsample_bytree": 0.7,
    "subsample": 0.8, "learning_rate": 0.03, "reg_lambda": 5.0, "n_estimators": 400,
    "random_state": 42,
    # LightGBM ignores subsample unless a bagging frequency is set; the rest is reproducibility
    "subsample_freq": 1, "n_jobs": 1, "deterministic": True, "force_row_wise": True,
    "verbosity": -1,
}


@dataclass(frozen=True, slots=True)
class Fold:
    year: int
    train: Ints  # row indices
    test: Ints
    test_start: date  # first session of the test year
    purge_from: date  # train days are strictly earlier than this session


def make_folds(
    days: Sequence[date], sessions: Sequence[date], years: Sequence[int] = TEST_YEARS
) -> list[Fold]:
    """``days`` is each row's session; ``sessions`` is the full sorted trading calendar."""
    calendar = sorted(set(sessions))
    if calendar[-1] > DEV_END:
        raise PermissionError("sessions beyond the dev silo")
    folds: list[Fold] = []
    for year in years:
        first = next(i for i, d in enumerate(calendar) if d.year == year)
        if first < PURGE_SESSIONS:
            raise ValueError(f"no training sessions before {year}")
        cut = calendar[first - PURGE_SESSIONS]
        train = np.array([i for i, d in enumerate(days) if d < cut], dtype=np.int64)
        test = np.array([i for i, d in enumerate(days) if d.year == year], dtype=np.int64)
        folds.append(Fold(year, train, test, calendar[first], cut))
    return folds


def inner_split(days: Sequence[date]) -> tuple[Ints, Ints]:
    """Chronological fit / validation rows: the last 15%, rounded so no session straddles."""
    if any(a > b for a, b in pairwise(days)):
        raise ValueError("training rows must be chronological")
    at = int(len(days) * (1 - INNER_FRACTION))
    while at > 0 and days[at - 1] == days[at]:
        at -= 1
    if at == 0:
        raise ValueError("training fold is too small to split")
    return np.arange(at, dtype=np.int64), np.arange(at, len(days), dtype=np.int64)


def fit_platt(margin: Floats, y: Ints) -> LogisticRegression:
    """Unregularised logistic regression on raw logits."""
    return LogisticRegression(C=np.inf).fit(margin.reshape(-1, 1), y)


@dataclass(frozen=True, slots=True)
class MetaModel:
    booster: lgb.Booster
    rounds: int
    platt: LogisticRegression
    fit_rows: Ints
    val_rows: Ints

    def margin(self, x: Floats) -> Floats:
        raw = self.booster.predict(x, raw_score=True, num_iteration=self.rounds)
        return np.asarray(raw, dtype=np.float64)

    def predict(self, x: Floats) -> Floats:
        proba = self.platt.predict_proba(self.margin(x).reshape(-1, 1))
        return np.asarray(proba[:, 1], dtype=np.float64)

    @property
    def slope(self) -> float:
        return float(self.platt.coef_[0, 0])

    def gain(self) -> Floats:
        out = self.booster.feature_importance("gain", iteration=self.rounds)
        return np.asarray(out, dtype=np.float64)


def fit_fold(x: Floats, y: Ints, days: Sequence[date]) -> MetaModel:
    """Takes training rows only: the trees see the fit part, early stopping and Platt the
    validation part. Test rows are never passed in."""
    fit, val = inner_split(days)
    model = lgb.LGBMClassifier(**PARAMS)
    model.fit(
        x[fit], y[fit], eval_X=x[val], eval_y=y[val], eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
    )
    booster, rounds = model.booster_, int(model.best_iteration_)
    raw = booster.predict(x[val], raw_score=True, num_iteration=rounds)
    platt = fit_platt(np.asarray(raw, dtype=np.float64), y[val])
    return MetaModel(booster, rounds, platt, fit, val)


@dataclass(frozen=True, slots=True)
class FoldReport:
    fold: Fold
    model: MetaModel
    train_base: float  # positive rate of the training fold


@dataclass(frozen=True, slots=True)
class OutOfFold:
    rows: Ints  # stitched test rows, chronological
    proba: Floats
    train_base: Floats  # what a constant forecaster would have said, per row
    reports: tuple[FoldReport, ...]

    def importances(self) -> list[tuple[str, float]]:
        mean = np.mean([r.model.gain() for r in self.reports], axis=0)
        pairs = [(f, float(g)) for f, g in zip(FEATURES, mean, strict=True)]
        return sorted(pairs, key=lambda p: -p[1])


def walk_forward(
    x: Floats, y: Ints, days: Sequence[date], sessions: Sequence[date],
    years: Sequence[int] = TEST_YEARS,
) -> OutOfFold:
    reports: list[FoldReport] = []
    probas: list[Floats] = []
    bases: list[Floats] = []
    for fold in make_folds(days, sessions, years):
        train = fold.train
        model = fit_fold(x[train], y[train], [days[i] for i in train])
        base = float(y[train].mean())
        reports.append(FoldReport(fold, model, base))
        probas.append(model.predict(x[fold.test]))
        bases.append(np.full(len(fold.test), base))
    rows = np.concatenate([r.fold.test for r in reports])
    return OutOfFold(rows, np.concatenate(probas), np.concatenate(bases), tuple(reports))


def brier(p: Floats, y: Ints) -> float | None:
    return float(np.mean((p - y) ** 2)) if len(y) else None


def auc(p: Floats, y: Ints) -> float | None:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None


@dataclass(frozen=True, slots=True)
class Replay:
    trades: tuple[Trade, ...]  # in exit order
    skipped_cap: int
    skipped_halt: int


def replay(
    candidates: Sequence[Candidate],
    proba: Sequence[float],
    trades: Mapping[Key, Trade],
    paths: Mapping[Key, Sequence[Bar]],
    config: BacktestConfig,
    cutoff: float,
    max_open: int = MAX_OPEN,
) -> Replay:
    """Take candidates with ``p >= cutoff`` in time order, highest probability first on a tie.

    A slot frees once its exit bar has closed at or before the new entry. The breaker is the
    engine's: realised net plus open mark-to-market at each 5m close halts new entries for the
    day. Fixed notional makes each trade's own outcome independent of the portfolio. A refused
    candidate is never retried that session.
    """
    limit = config.starting_equity * config.daily_loss_percent / 100
    chosen = sorted(
        ((c, p) for c, p in zip(candidates, proba, strict=True) if p >= cutoff),
        key=lambda cp: (cp[0].entry_ts, -cp[1], cp[0].symbol),
    )
    taken: list[Trade] = []
    capped = halted_out = 0
    for _, group in groupby(chosen, key=lambda cp: cp[0].entry_ts.date()):
        today: list[tuple[Trade, dict[datetime, Decimal]]] = []
        halted = False
        marks_done: set[datetime] = set()
        for c, _p in group:
            trade = trades[c.key]
            if not halted:
                ends = {e for t, m in today for e in m if t.entry_ts < e <= c.entry_ts}
                for end in sorted(ends - marks_done):
                    marks_done.add(end)
                    if _day_pnl(today, end) <= -limit:
                        halted = True
                        break
            if halted:
                halted_out += 1
            elif sum(t.exit_ts > c.entry_ts for t, _ in today) >= max_open:
                capped += 1
            else:
                marks = {b.end: to_decimal(b.close) for b in paths[c.key]
                         if trade.entry_ts <= b.ts and b.end <= trade.exit_ts}
                today.append((trade, marks))
        taken += [t for t, _ in today]
    taken.sort(key=lambda t: (t.exit_ts, t.symbol))
    return Replay(tuple(taken), capped, halted_out)


def _day_pnl(today: Sequence[tuple[Trade, Mapping[datetime, Decimal]]], at: datetime) -> Decimal:
    """Realised net plus open mark-to-market (entry slippage in, exit costs not) at a close."""
    total = Decimal(0)
    for trade, marks in today:
        if trade.exit_ts <= at:
            total += trade.net
        elif seen := [e for e in marks if e <= at]:
            total += (marks[max(seen)] - trade.entry_price) * trade.side.sign * trade.qty
    return total
