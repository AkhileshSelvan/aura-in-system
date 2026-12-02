"""Stage 6: unoptimised CNC swing baselines vs equal-weight buy & hold, on data/dev only."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from scripts.run_dev_baselines import num
from src.backtest.swing_engine import (
    SwingBacktester,
    SwingConfig,
    SwingMetrics,
    SwingStrategy,
    compute_swing_metrics,
    load_swing_universe,
)
from src.data.common import DATA_DIR
from src.data.scrip_master import NSE_UNIVERSE
from src.risk.market_config import Broker
from src.strategy.swing_baselines import STRATEGIES, WARMUP_SESSIONS, EqualWeightHold, Frames

START, END = date(2017, 1, 1), date(2024, 11, 19)
BENCH = EqualWeightHold.name
BOOKS: dict[str, Callable[[Frames], SwingStrategy]] = {**STRATEGIES, BENCH: EqualWeightHold}
COLUMNS = (("Trades", 7), ("AvgHold", 8), ("Expo%", 7), ("CAGR%", 7), ("ZeroPF", 7),
           ("NetPF", 8), ("Win%", 6), ("Net PnL", 11), ("Costs", 10), ("Drag%", 7), ("Turn/yr", 8),
           ("MaxDD%", 7), ("Sharpe", 7), ("Sortino", 8), ("Calmar", 7))
HEADER = f"  {'Strategy':<29}" + "".join(f"{name:>{width}}" for name, width in COLUMNS)


def first_signal_day(frames: Frames) -> date:
    """First close on or after START with WARMUP_SESSIONS sessions of history."""
    calendar: list[date] = sorted(set().union(*(f.index for f in frames.values())))
    return max(START, calendar[WARMUP_SESSIONS - 1])


def run_all(frames: Frames, start: date, broker: Broker) -> dict[str, SwingMetrics]:
    engine = SwingBacktester(SwingConfig(broker=broker))
    return {name: compute_swing_metrics(engine.run(frames, make(frames), start))
            for name, make in BOOKS.items()}


def row(name: str, m: SwingMetrics) -> str:
    cells = (f"{m.trades:,}", num(m.avg_hold_days, 1), num(m.exposure_pct, 1), num(m.cagr_pct, 2),
             num(m.pf_zero, 2), num(m.pf_net, 2), num(m.win_rate, 1), num(m.net), num(m.costs),
             num(m.cost_drag_pct, 1), num(m.turnover, 1), num(m.max_drawdown_pct, 1),
             num(m.sharpe, 2), num(m.sortino, 2), num(m.calmar, 2))
    return f"  {name:<29}" + "".join(
        f"{cell:>{width}}" for cell, (_, width) in zip(cells, COLUMNS, strict=True))


def verdict(name: str, m: SwingMetrics, bench: SwingMetrics) -> str:
    def better(mine: Decimal | None, theirs: Decimal | None) -> bool:
        return mine is not None and theirs is not None and mine > theirs

    tests = {
        "Sharpe": better(m.sharpe, bench.sharpe),
        "MaxDD": better(bench.max_drawdown_pct, m.max_drawdown_pct),
        "Calmar": better(m.calmar, bench.calmar),
    }
    marks = "  ".join(f"{k} {'beats' if ok else 'LOSES'}" for k, ok in tests.items())
    edge = "risk-adjusted edge" if all(tests.values()) else "NO consistent risk-adjusted edge"
    return f"  {name:<29}{marks}  -> {edge}"


def yearly(books: dict[str, SwingMetrics]) -> None:
    short = {name: name.removeprefix("nse_swing_") for name in books}
    short[BENCH] = "EW buy&hold"
    print(f"  {'Year':<6}" + "".join(f"{short[n]:>22}" for n in books))
    print(f"  {'':<6}" + f"{'Return%   MaxDD%':>22}" * len(books))
    for year in range(START.year, END.year + 1):
        cells = []
        for m in books.values():
            got = m.by_year.get(year)
            cells.append(f"{num(got[0], 1):>13}{num(got[1], 1):>9}" if got else f"{'-':>22}")
        print(f"  {year:<6}" + "".join(cells))


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    loaded, jumps = load_swing_universe(DATA_DIR / "dev", NSE_UNIVERSE)
    frames: dict[str, pd.DataFrame] = {s: f[f.index <= END] for s, f in loaded.items()}
    start = first_signal_day(frames)
    print(f"STAGE 6 CNC SWING BASELINES: {len(frames)} NSE stocks, data/dev only, "
          "Rs 5,00,000 cash, 5 bps/side, 2026 CNC charges on all years")
    print(f"First signal close {start} (after {WARMUP_SESSIONS} warmup sessions) -> {END}; "
          "fills at the next session's 09:20 open")
    angel = run_all(frames, start, Broker.ANGEL_ONE)
    zerodha = run_all(frames, start, Broker.ZERODHA)
    rule = "-" * len(HEADER)
    print(f"\nA. PORTFOLIO COMPARISON (Angel One)\n{HEADER}\n{rule}")
    for name, m in angel.items():
        print(row(name, m))
    print(f"\n   Zerodha (Rs 0 delivery brokerage, DP Rs 15.34)\n{rule}")
    for name, m in zerodha.items():
        print(row(name, m))
    print("\n   vs equal-weight buy & hold (Angel One)")
    for name in STRATEGIES:
        print(verdict(name, angel[name], angel[BENCH]))
    print("\nB. YEAR BY YEAR (Angel One; MaxDD within each year; "
          f"{start.year} is partial from {start})")
    yearly(angel)
    print("\nC. DATA-SANITIZER AUDIT (open / prior close > 2.5 or < 0.4; parquet untouched)")
    for symbol in frames:
        found = [j for j in jumps if j.symbol == symbol]
        if not found:
            print(f"  {symbol:<14}no jump")
        for j in found:
            print(f"  {symbol:<14}{j.day}  prior close {j.prior_close:.2f} -> open {j.open:.2f}  "
                  f"ratio {j.ratio:.4f}  prior prices x {j.factor:g}, prior volume / {j.factor:g}")
    print("""
Notes
  Costs = charges + slippage. Cost drag is costs as % of |zero-cost PnL|. Sharpe/Sortino use daily
  equity returns and a 0% risk-free rate; idle cash earns nothing. A trade is one sell, so benchmark
  trades are mostly quarterly trims. Open positions are sold at the last close.
  Prices exclude dividends, which understates buy & hold (always invested) more than the strategies.
  The universe is today's large caps: survivorship bias lifts every row, buy & hold included.
  A jump ratio within 5% of a round factor uses that factor, keeping the real overnight return.""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
