"""Evaluate the Stage 4A hypotheses on data/dev only (Angel One, 2026 statutory costs)."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_dev_baselines import MCX, NSE, by_symbol, load_symbol, num, portfolio
from src.backtest.engine import Backtester
from src.backtest.metrics import ZERO, Metrics
from src.backtest.models import BacktestConfig, BacktestResult, SymbolData
from src.strategy.hypotheses import (
    MCX_HYPOTHESES,
    NSE_HYPOTHESIS,
    StrategyFactory,
    rs_momentum_factory,
)

BASE = BacktestConfig()
JUMP = Decimal("0.08")
MCX_CONFIG = replace(BASE, max_single_bar_jump_pct=JUMP)
MIN_ZERO_PF = Decimal("1.05")
HEADER = (f"{'':<26}{'Trades':>7}{'Tr/Yr':>7}{'Win%':>6}{'Hold h':>7}{'ZeroPF':>8}{'GrossPF':>8}"
          f"{'NetPF':>7}{'Zero-Cost PnL':>15}{'Costs':>12}{'Net PnL':>13}{'MaxDD':>12}"
          f"{'Sharpe':>8}")


def row(label: str, m: Metrics) -> str:
    return (f"{label:<26}{m.trades:>7,}{num(m.trades_per_year, 1):>7}{num(m.win_rate, 1):>6}"
            f"{num(m.avg_hold_hours, 2):>7}{num(m.pf_zero, 2):>8}{num(m.pf_gross, 2):>8}"
            f"{num(m.pf_net, 2):>7}{num(m.zero_cost):>15}{num(m.costs):>12}{num(m.net):>13}"
            f"{num(m.max_drawdown):>12}{num(m.sharpe, 2):>8}")


def report(name: str, result: BacktestResult, symbols: Sequence[str]) -> Metrics:
    m = portfolio(result)
    print(f"\n{name}\n{HEADER}\n{'-' * len(HEADER)}\n{row('ALL', m)}")
    if len(symbols) > 1:
        for s in symbols:
            print(row(f"  {s}", by_symbol(result, s)))
    print(f"  breaker days: {len(result.breaker_days)}; cost split: slippage "
          f"{num(m.slippage)} + charges {num(m.charges)}")
    if m.pf_zero is None or m.pf_zero <= MIN_ZERO_PF:
        print(f"  Zero-Cost PF {num(m.pf_zero, 3)} <= {MIN_ZERO_PF}: no year-by-year breakdown")
        return m
    print(f"  Zero-Cost PF {num(m.pf_zero, 3)} > {MIN_ZERO_PF}: year by year\n"
          f"  {'Year':<6}{'Zero-Cost PnL':>16}{'Net PnL':>16}")
    for year, zero in m.zero_by_year.items():
        print(f"  {year:<6}{num(zero):>16}{num(m.net_by_year[year]):>16}")
    return m


def show_data(universe: Sequence[SymbolData]) -> None:
    for d in universe:
        print(f"  {d.symbol:<14}{len(d.bars):>9,} bars  {d.bars[0].ts:%Y-%m-%d} -> "
              f"{d.bars[-1].ts:%Y-%m-%d}")


def mcx(title: str, symbols: Sequence[str]) -> None:
    universe = [load_symbol(s) for s in symbols]
    print(f"\n{'=' * len(HEADER)}\n{title}")
    show_data(universe)
    for name, factory in MCX_HYPOTHESES.items():
        result = Backtester(MCX_CONFIG).run(universe, factory)
        report(name, result, symbols)
        unguarded = Backtester(BASE).run(universe, factory)
        hit = [t for t in unguarded.trades
               if t.entry_ts.date() in result.spike_sessions[t.symbol]]
        days = [f"{s} {d}" for s, ds in result.spike_sessions.items() for d in ds]
        print(f"  >8% bar guard: sessions {', '.join(days) or 'none'}; removed {len(hit)} "
              f"trades, zero-cost {num(sum((t.zero_cost_pnl for t in hit), ZERO))}, "
              f"net {num(sum((t.net for t in hit), ZERO))}")


def nse() -> None:
    universe = [load_symbol(s) for s in NSE]
    print(f"\n{'=' * len(HEADER)}\nNSE SILO: 5 large caps, 3 bps slippage/side")
    show_data(universe)
    rows: list[tuple[str, Metrics, int]] = []
    for scale, label in ((1, "Rs 1,00,000"), (3, "Rs 3,00,000")):
        # equity scales with size so the 2% loss breaker selects the same trades at both tiers
        config = replace(BASE, equity_notional=BASE.equity_notional * scale,
                         starting_equity=BASE.starting_equity * scale)
        factory: StrategyFactory = rs_momentum_factory()
        result = Backtester(config).run(universe, factory)
        m = report(f"{NSE_HYPOTHESIS} @ {label} notional/trade", result, NSE)
        rows.append((label, m, scale))
    print(f"\nBrokerage scale-out\n{'':<14}{'Trades':>8}{'Zero/trade':>12}{'Slip/trade':>12}"
          f"{'Chg/trade':>12}{'Net/trade':>12}{'Chg bps*':>10}{'Net bps*':>10}")
    for label, m, scale in rows:
        if not m.trades:
            continue
        per = [x / m.trades for x in (m.zero_cost, m.slippage, m.charges, m.net)]
        bps = [x / (BASE.equity_notional * scale) * 10000 for x in per[2:]]
        print(f"{label:<14}{m.trades:>8,}" + "".join(f"{num(x, 1):>12}" for x in per)
              + "".join(f"{num(x, 2):>10}" for x in bps))
    print("* of one-side notional")


def main() -> int:
    print("DEV HYPOTHESES, STAGE 4A (data/dev only; Rs; Angel One 2026 charges on all years)")
    print("Zero-cost = same fills and size with no slippage or charges. Gross = after slippage. "
          "Net = after\nslippage and charges. Costs = slippage + charges. Win%, MaxDD and Sharpe "
          "are net. Hold is bar-to-bar.")
    print(f"Equity Rs {num(BASE.starting_equity)} per silo (scaled 3x at the Rs 3,00,000 NSE "
          f"tier), daily loss breaker {BASE.daily_loss_percent}%.")
    mcx("MCX SILO: 1 lot/trade, 2 ticks slippage/side", MCX)
    mcx("GOLDM (separate; SHORT HISTORY, not statistically meaningful)", ["GOLDM"])
    nse()
    print("\nNotes: the >8% guard judges whole sessions after the fact (data filter, not a live "
          "rule); its effect\nis itemised above. MCX files appear stitched from successive "
          "contracts. Trailing distance is fixed at\nthe signal's ATR and moves on completed 5m "
          "bars. The EMA(50) has overnight gaps removed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
