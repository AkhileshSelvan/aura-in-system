"""Stage 5: purged walk-forward LightGBM meta-labelling of nse_rs_momentum_15m, data/dev only.

Every cutoff, size, parameter and promotion gate is fixed here; none is tuned on a test fold.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.backtest.engine import Backtester
from src.backtest.metrics import Metrics, compute_metrics, profit_factor
from src.backtest.models import BacktestConfig, Bar, Side, SymbolData, Trade
from src.data.common import DATA_DIR
from src.ml.features import (
    TOP2_BOTH,
    Candidate,
    Key,
    candidate_trades,
    extract_features,
    load_dev_universe,
    session_paths,
    sized,
    to_candidates,
)
from src.ml.walk_forward import (
    CUTOFFS,
    DEV_END,
    TEST_YEARS,
    Ints,
    OutOfFold,
    Replay,
    auc,
    brier,
    replay,
    walk_forward,
)
from src.strategy.hypotheses import NSE_HYPOTHESIS, RsRules, rs_momentum_factory

START = date(TEST_YEARS[0], 1, 1)
SMALL, MAIN, LIMIT = "1L/3", "3L/3", "3L/1.5"
CONFIGS: dict[str, BacktestConfig] = {
    SMALL: sized(1, Decimal(3)), MAIN: sized(3, Decimal(3)), LIMIT: sized(3, Decimal("1.5")),
}
LONG_ONLY = frozenset({Side.LONG})
BENCHMARKS: dict[str, RsRules] = {
    "Top-1 Unfiltered": RsRules(),
    "Top-2 Unfiltered": TOP2_BOTH,
    "Top-1 Long-Only+Catalyst": RsRules(1, LONG_ONLY, 0.01, 1.3),
    "Top-2 Long-Only+Catalyst": RsRules(2, LONG_ONLY, 0.01, 1.3),
}
MIN_TRADES, MIN_PF_MAIN, MIN_PF_SMALL, MIN_YEARS = 300, Decimal("1.25"), Decimal("1.05"), 4


def num(value: Decimal | float | None, places: int = 0) -> str:
    return "n/a" if value is None else f"{value:,.{places}f}"


def window_metrics(
    trades: Sequence[Trade], sessions: Sequence[date], config: BacktestConfig
) -> Metrics:
    return compute_metrics([t for t in trades if t.entry_ts.date() >= START],
                           [d for d in sessions if d >= START], config.starting_equity)


def benchmarks(universe: Sequence[SymbolData], sessions: Sequence[date]) -> None:
    print("\nA. NON-ML BENCHMARK (2019 -> 2024-11-19; engine rules, no position cap)")
    head = (f"{'':<27}{'Size':>10}{'Trades':>8}{'Win%':>7}{'ZeroPF':>8}{'GrossPF':>9}{'NetPF':>7}"
            f"{'Net PnL':>13}{'MaxDD':>12}{'Sharpe':>8}")
    print(f"{head}\n{'-' * len(head)}")
    for label, rules in BENCHMARKS.items():
        for name, size in ((SMALL, "1L/3bps"), (MAIN, "3L/3bps")):
            config = CONFIGS[name]
            result = Backtester(config).run(universe, rs_momentum_factory(len(universe), rules))
            m = window_metrics(result.trades, sessions, config)
            print(f"{label:<27}{size:>10}{m.trades:>8,}{num(m.win_rate, 1):>7}"
                  f"{num(m.pf_zero, 2):>8}{num(m.pf_gross, 2):>9}{num(m.pf_net, 2):>7}"
                  f"{num(m.net):>13}{num(m.max_drawdown):>12}{num(m.sharpe, 2):>8}", flush=True)


@dataclass(frozen=True, slots=True)
class Cell:
    cutoff: float
    replays: dict[str, Replay]
    metrics: dict[str, Metrics]


def evaluate(
    cutoff: float, candidates: Sequence[Candidate], proba: Sequence[float],
    trades: dict[str, dict[Key, Trade]], paths: dict[Key, tuple[Bar, ...]],
    sessions: Sequence[date],
) -> Cell:
    replays = {n: replay(candidates, proba, trades[n], paths, c, cutoff)
               for n, c in CONFIGS.items()}
    return Cell(cutoff, replays, {n: window_metrics(r.trades, sessions, CONFIGS[n])
                                  for n, r in replays.items()})


def oof_table(cells: Sequence[Cell], oof: OutOfFold, y: Ints) -> tuple[float, float]:
    """Prints section B; returns the model's and the toughest constant's pooled Brier score."""
    labels = y[oof.rows]
    model, train_base = brier(oof.proba, labels), brier(oof.train_base, labels)
    rate = float(labels.mean())
    oof_base = rate * (1 - rate)
    assert model is not None and train_base is not None
    print(f"\nB. STITCHED WALK-FORWARD ML OOF (2019 -> 2024-11-19; {len(labels):,} candidates, "
          f"{rate:.1%} net winners)")
    print(f"All OOF candidates: Brier {model:.4f} vs base-rate {oof_base:.4f} (OOF prevalence) / "
          f"{train_base:.4f} (train-fold rate); ROC-AUC {num(auc(oof.proba, labels), 3)}; "
          f"p range {oof.proba.min():.3f}-{oof.proba.max():.3f}")
    head = (f"{'cutoff':<9}{'Cands':>6}{'Trades':>7}{'Win%':>6}{'Brier':>8}{'BaseBr':>8}{'AUC':>7}"
            f"{'ZeroPF':>8}{'GrossPF':>8}{'Net1L3':>8}{'Net3L3':>8}{'Net3L1.5':>9}"
            f"{'Net PnL':>12}{'MaxDD':>11}{'Sharpe':>8}")
    print(f"{head}\n{'-' * len(head)}")
    for cell in cells:
        pick = oof.proba >= cell.cutoff
        p, ys = oof.proba[pick], labels[pick]
        m = cell.metrics[MAIN]
        print(f"p>={cell.cutoff:<6.2f}{int(pick.sum()):>6,}{m.trades:>7,}{num(m.win_rate, 1):>6}"
              f"{num(brier(p, ys), 4):>8}{num(brier(oof.train_base[pick], ys), 4):>8}"
              f"{num(auc(p, ys), 3):>7}{num(m.pf_zero, 2):>8}{num(m.pf_gross, 2):>8}"
              f"{num(cell.metrics[SMALL].pf_net, 2):>8}{num(m.pf_net, 2):>8}"
              f"{num(cell.metrics[LIMIT].pf_net, 2):>9}{num(m.net):>12}"
              f"{num(m.max_drawdown):>11}{num(m.sharpe, 2):>8}")
        r = cell.replays[MAIN]
        print(f"{'':<9}refused: {r.skipped_cap} by the 2-position cap, {r.skipped_halt} by the "
              "2% daily breaker")
    print("Cands/Brier/BaseBr/AUC are on candidates at or above the cutoff (BaseBr = train-fold "
          "rate); Trades onward\nare after the cap and breaker. ZeroPF, GrossPF, Win%, PnL, MaxDD "
          "and Sharpe are at Rs 3L / 3 bps.")
    return model, oof_base


def breakdown(cell: Cell, oof: OutOfFold, y: Ints) -> None:
    print(f"\nC. FOLD-BY-FOLD, p >= {cell.cutoff:.2f} (0.55 if it has >= {MIN_TRADES} trades, "
          "else 0.50), Rs 3L / 3 bps")
    head = (f"{'Test':<6}{'Train':>7}{'Test n':>8}{'Base%':>7}{'Trees':>7}{'Slope':>8}{'AUC':>7}"
            f"{'Brier':>8}{'BaseBr':>8}{'Trades':>8}{'Win%':>7}{'NetPF':>7}{'Net PnL':>13}")
    print(f"{head}\n{'-' * len(head)}")
    at = 0
    for r in oof.reports:
        n = len(r.fold.test)
        p, base = oof.proba[at:at + n], oof.train_base[at:at + n]
        labels = y[r.fold.test]
        at += n
        nets = [t.net for t in cell.replays[MAIN].trades if t.exit_ts.year == r.fold.year]
        win = 100 * sum(v > 0 for v in nets) / len(nets) if nets else None
        print(f"{r.fold.year:<6}{len(r.fold.train):>7,}{n:>8,}{100 * r.train_base:>7.1f}"
              f"{r.model.rounds:>7}{r.model.slope:>8.2f}{num(auc(p, labels), 3):>7}"
              f"{num(brier(p, labels), 4):>8}{num(brier(base, labels), 4):>8}{len(nets):>8,}"
              f"{num(win, 1):>7}{num(profit_factor(nets), 2):>7}"
              f"{num(sum(nets, Decimal(0))):>13}")
    print("Slope is the Platt slope on the inner validation split (negative = ranking reversed "
          "there).")
    print("\nTop 8 features (mean gain across folds)")
    total = sum(g for _, g in oof.importances()) or 1.0
    for name, gain in oof.importances()[:8]:
        print(f"  {name:<20}{gain:>10.1f}{gain / total:>8.1%}")


def gates(cell: Cell, model: float, base: float) -> list[tuple[str, bool, str]]:
    main, small = cell.metrics[MAIN], cell.metrics[SMALL]
    positive = sum(main.net_by_year.get(y, Decimal(0)) > 0 for y in TEST_YEARS)
    return [
        (f"OOF trades >= {MIN_TRADES}", main.trades >= MIN_TRADES, f"{main.trades:,}"),
        (f"OOF Net PF >= {MIN_PF_MAIN} at Rs 3L / 3 bps",
         main.pf_net is not None and main.pf_net >= MIN_PF_MAIN, num(main.pf_net, 3)),
        (f"OOF Net PF > {MIN_PF_SMALL} at Rs 1L / 3 bps",
         small.pf_net is not None and small.pf_net > MIN_PF_SMALL, num(small.pf_net, 3)),
        (f"Positive Net PnL in >= {MIN_YEARS} of 6 years", positive >= MIN_YEARS,
         f"{positive} of 6"),
        ("OOF Brier < base-rate Brier", model < base, f"{model:.4f} vs {base:.4f}"),
    ]


def main() -> int:
    universe = load_dev_universe(DATA_DIR / "dev")
    sessions = sorted({b.ts.date() for d in universe for b in d.bars if b.ts.weekday() < 5})
    if sessions[-1] > DEV_END:
        raise PermissionError("dev files run past the dev silo")
    print(f"STAGE 5 PURGED WALK-FORWARD META-LABELLING: {NSE_HYPOTHESIS} ({len(universe)} NSE "
          f"stocks, data/dev only, {sessions[0]} -> {sessions[-1]}; Rs; Angel One 2026 charges)")
    trades = {n: candidate_trades(universe, c) for n, c in CONFIGS.items()}
    keys = list(trades[MAIN])
    if any(list(t) != keys for t in trades.values()):
        raise AssertionError("candidates must not depend on size or slippage")
    paths = session_paths(universe, set(keys))
    candidates = to_candidates(trades[MAIN], paths)
    x = np.array(extract_features(universe, candidates), dtype=np.float64)
    y = np.array([int(trades[MAIN][k].net > 0) for k in keys], dtype=np.int64)
    print(f"Candidates: {len(keys):,} (Top-2 long + Bottom-2 short), "
          f"{y.mean():.1%} with Net PnL > 0 at Rs 3L / 3 bps")
    benchmarks(universe, sessions)

    oof = walk_forward(x, y, [k[1] for k in keys], sessions)
    chosen = [candidates[i] for i in oof.rows]
    cells = [evaluate(c, chosen, oof.proba.tolist(), trades, paths, sessions)
             for c in CUTOFFS]
    model, base = oof_table(cells, oof, y)
    by_cutoff = {c.cutoff: c for c in cells}
    best = by_cutoff[0.55]
    if best.metrics[MAIN].trades < MIN_TRADES:
        best = by_cutoff[0.50]
    breakdown(best, oof, y)

    print(f"\nD. PROMOTION GATE (p >= {best.cutoff:.2f})")
    checks = gates(best, model, base)
    for i, (name, ok, got) in enumerate(checks, 1):
        print(f"  {i}. {name:<42}{'PASS' if ok else 'FAIL'}  ({got})")
    passed = all(ok for _, ok, _ in checks)
    print(f"  VERDICT: {'PASS' if passed else 'FAIL - do not promote; leave the vault sealed'}")
    print("\nNotes: gate 5 uses all OOF candidates against their own prevalence, the toughest "
          "constant forecast.\nCandidates are generated without the breaker; it and the cap apply "
          "in the replay. The universe is today's\nlarge caps (survivorship bias). TATASTEEL has "
          "10x price-scale breaks on 2020-07-28, 2022-07-26 and 2022-07-28;\nthey are excluded "
          "from volatility and rescaled in the daily ATR, but not repaired in the strategy's own "
          "ATR.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
