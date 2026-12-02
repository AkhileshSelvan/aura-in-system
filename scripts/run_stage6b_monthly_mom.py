"""Stage 6B: fixed monthly momentum rules vs equal-weight buy & hold, on data/dev only."""

from __future__ import annotations

import logging
import sys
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
    compute_swing_metrics,
    load_swing_universe,
)
from src.data.common import DATA_DIR
from src.data.scrip_master import NSE_UNIVERSE
from src.risk.market_config import Broker
from src.strategy.swing_baselines import MONTHLY_STRATEGIES, EqualWeightHold, Frames

WARMUP = 252
END = date(2024, 11, 19)
BENCH = EqualWeightHold.name
YIELDS = (Decimal(0), Decimal("0.06"))
MAX_DD, MAX_TURNOVER = Decimal(25), Decimal("2.5")
COLUMNS = (("Cash", 6), ("Trades", 8), ("AvgHold", 9), ("Turn/yr", 9), ("Expo%", 7),
           ("PreCAGR%", 10), ("PostCAGR%", 11), ("Costs Rs", 10), ("MaxDD%", 8), ("Sharpe", 8),
           ("Sortino", 9), ("Calmar", 8))
HEADER = f"  {'Strategy':<25}" + "".join(f"{name:>{width}}" for name, width in COLUMNS)

Book = dict[tuple[str, Decimal], SwingMetrics]


def warm_start(frames: Frames) -> date:
    calendar: list[date] = sorted(set().union(*(f.index for f in frames.values())))
    return calendar[WARMUP - 1]


def run_broker(frames: Frames, start: date, broker: Broker) -> Book:
    book: Book = {}
    for rate in YIELDS:
        engine = SwingBacktester(SwingConfig(broker=broker, cash_annual_yield=rate))
        for name, make in MONTHLY_STRATEGIES.items():
            book[name, rate] = compute_swing_metrics(engine.run(frames, make(frames), start))
    engine = SwingBacktester(SwingConfig(broker=broker))
    book[BENCH, YIELDS[0]] = compute_swing_metrics(
        engine.run(frames, EqualWeightHold(frames), start))
    return book


def row(name: str, rate: Decimal, m: SwingMetrics) -> str:
    cells = (f"{rate * 100:.0f}%", f"{m.trades:,}", num(m.avg_hold_days, 1), num(m.turnover, 2),
             num(m.exposure_pct, 1), num(m.cagr_pct, 2), num(m.post_tax_cagr_pct, 2),
             num(m.costs), num(m.max_drawdown_pct, 2), num(m.sharpe, 3), num(m.sortino, 3),
             num(m.calmar, 3))
    return f"  {name:<25}" + "".join(
        f"{cell:>{width}}" for cell, (_, width) in zip(cells, COLUMNS, strict=True))


def yearly(book: Book, start: date) -> None:
    names = [*MONTHLY_STRATEGIES, BENCH]
    print(f"  {'Year':<6}" + "".join(f"{n:>26}" for n in names))
    print(f"  {'':<6}" + f"{'Return%   MaxDD%':>26}" * len(names))
    for year in range(start.year, END.year + 1):
        cells = []
        for name in names:
            gain, worst = book[name, YIELDS[0]].by_year[year]
            cells.append(f"{num(gain, 2):>17}{num(worst, 2):>9}")
        print(f"  {year:<6}" + "".join(cells))


def gate(name: str, m: SwingMetrics, bench: SwingMetrics) -> bool:
    def above(mine: Decimal | None, theirs: Decimal | None) -> bool:
        return mine is not None and theirs is not None and mine > theirs

    checks = (
        (f"Pre-tax Sharpe {num(m.sharpe, 3)} > B&H {num(bench.sharpe, 3)}",
         above(m.sharpe, bench.sharpe)),
        (f"Calmar {num(m.calmar, 3)} > B&H {num(bench.calmar, 3)}",
         above(m.calmar, bench.calmar)),
        (f"MaxDD {num(m.max_drawdown_pct, 2)}% < {MAX_DD}.0%", m.max_drawdown_pct < MAX_DD),
        (f"Turnover {num(m.turnover, 2)}x <= {MAX_TURNOVER}x/yr", m.turnover <= MAX_TURNOVER),
    )
    passed = all(ok for _, ok in checks)
    print(f"  {name}")
    for i, (text, ok) in enumerate(checks, 1):
        print(f"    {i}. {text:<44}{'PASS' if ok else 'FAIL'}")
    print(f"    VERDICT: {'PASS' if passed else 'FAIL'}")
    return passed


def main() -> int:
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")
    loaded, _ = load_swing_universe(DATA_DIR / "dev", NSE_UNIVERSE)
    frames: dict[str, pd.DataFrame] = {s: f[f.index <= END] for s, f in loaded.items()}
    start = warm_start(frames)
    print(f"STAGE 6B MONTHLY MOMENTUM: {len(frames)} NSE stocks, data/dev only, "
          "Rs 5,00,000 cash, 5 bps/side, 2026 CNC charges on all years")
    print(f"Common window {start} (after {WARMUP} sessions) -> {END}; "
          "fills at the next session's 09:20 open")
    books = {"Angel One": run_broker(frames, start, Broker.ANGEL_ONE),
             "Zerodha": run_broker(frames, start, Broker.ZERODHA)}
    print("\nA. PORTFOLIO COMPARISON")
    for label, book in books.items():
        print(f"  [{label}]\n{HEADER}\n  {'-' * (len(HEADER) - 2)}")
        for (name, rate), m in sorted(book.items(), key=lambda x: (x[0][0] == BENCH, x[0])):
            print(row(name, rate, m))
        print()
    angel = books["Angel One"]
    print(f"B. YEAR BY YEAR (Angel One, 0% cash yield; MaxDD within each year; {start.year} from "
          f"{start}, {END.year} to {END})")
    yearly(angel, start)
    print("\nC. PROMOTION GATE (Angel One, 0% cash yield)")
    passed = [n for n in MONTHLY_STRATEGIES
              if gate(n, angel[n, YIELDS[0]], angel[BENCH, YIELDS[0]])]
    print(f"  OVERALL: {'PASS - ' + ', '.join(passed) if passed else 'FAIL - nothing promoted'}")
    print("""
Notes
  Trades are sells (monthly trims and the quarterly benchmark trims included); AvgHold is trading
  sessions since the position was opened, per sell. Turnover is one-way. Costs = charges + slippage.
  Monthly books hold cash until the first month-end signal, so they enter on the first session of
  November 2017; buy & hold enters on the session after the window opens.
  Regime: ranks are among stocks above SMA(150); below the basket SMA(200) the three best-ranked
  names of the buffered six are held.
  Post-tax: FIFO lots, 20% STCG (<= 365 days), 12.5% LTCG above Rs 1,25,000 per April-March year,
  loss set-off and carry-forward, STT not deductible, tax paid each 31 March, final liquidation
  taxed. Today's rates on all years; no cess or surcharge; cash yield is left untaxed, which
  flatters the 6% rows.
  Prices exclude dividends, and the universe is today's large caps (survivorship bias).""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
