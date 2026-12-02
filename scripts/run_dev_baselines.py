"""Benchmark the three baselines on data/dev only (Angel One, 2026 statutory costs)."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest.engine import Backtester, guard_path, load_bars
from src.backtest.metrics import Metrics, compute_metrics
from src.backtest.models import BacktestConfig, BacktestResult, SymbolData
from src.data.common import DATA_DIR
from src.risk.market_config import load_market_config
from src.strategy.baselines import BASELINES

NSE = ("RELIANCE-EQ", "HDFCBANK-EQ", "ICICIBANK-EQ", "SBIN-EQ", "INFY-EQ")
MCX = ("CRUDEOILM", "GOLDTEN", "SILVERMIC")
CONFIG = BacktestConfig()
HEADER = (f"{'':<26}{'Trades':>8}{'Win%':>7}{'Gross PnL':>14}{'Costs':>13}{'Net PnL':>14}"
          f"{'Net PF':>8}{'MaxDD':>13}{'Sharpe':>8}")


def load_symbol(symbol: str) -> SymbolData:
    dev = guard_path(DATA_DIR / "dev")
    nse = symbol.endswith("-EQ")
    # the expiry part starts with a digit, so GOLDM never matches another underlying
    stem = f"NSE_{symbol}" if nse else f"MCX_{symbol}[0-9]*"
    pattern = f"{stem}_FIVE_MINUTE.parquet"
    paths = list(dev.glob(pattern))
    if len(paths) != 1:
        raise SystemExit(f"expected one dev file for {symbol}, found {len(paths)}")
    spec = load_market_config().instruments["NSE_EQ_GENERIC" if nse else symbol]
    return SymbolData(symbol, spec, load_bars(paths[0]))


def num(value: Decimal | None, places: int = 0) -> str:
    return "n/a" if value is None else f"{value:,.{places}f}"


def row(label: str, m: Metrics) -> str:
    return (f"{label:<26}{m.trades:>8,}{num(m.win_rate, 1):>7}{num(m.gross):>14}"
            f"{num(m.charges):>13}{num(m.net):>14}{num(m.pf_net, 2):>8}"
            f"{num(m.max_drawdown):>13}{num(m.sharpe, 2):>8}")


def portfolio(result: BacktestResult) -> Metrics:
    days = {d for sessions in result.sessions.values() for d in sessions}
    return compute_metrics(result.trades, days, result.starting_equity)


def by_symbol(result: BacktestResult, symbol: str) -> Metrics:
    trades = [t for t in result.trades if t.symbol == symbol]
    return compute_metrics(trades, result.sessions[symbol], result.starting_equity)


def silo(title: str, symbols: Sequence[str], *, years: bool = True) -> None:
    universe = [load_symbol(s) for s in symbols]
    print(f"\n{title}")
    for d in universe:
        print(f"  {d.symbol:<14}{len(d.bars):>9,} bars  {d.bars[0].ts:%Y-%m-%d} -> "
              f"{d.bars[-1].ts:%Y-%m-%d}")
    results = {n: Backtester(CONFIG).run(universe, f) for n, f in BASELINES.items()}
    metrics = {n: portfolio(r) for n, r in results.items()}
    print(f"\n{HEADER}\n{'-' * len(HEADER)}")
    for name, m in metrics.items():
        print(row(name, m))
        if len(symbols) > 1:
            for s in symbols:
                print(row(f"  {s}", by_symbol(results[name], s)))
    print(f"\n{'':<26}{'Gross PF':>9}{'Cost drag %':>13}{'Avg net':>10}{'MaxDD %':>9}"
          f"{'Breaker days':>14}")
    for name, m in metrics.items():
        print(f"{name:<26}{num(m.pf_gross, 2):>9}{num(m.cost_drag, 1):>13}"
              f"{num(m.avg_net, 1):>10}{num(m.max_drawdown_pct, 1):>9}"
              f"{len(results[name].breaker_days):>14}")
    if years:
        best = max(metrics, key=lambda n: metrics[n].net)
        tag = "" if metrics[best].net > 0 else " (least negative; no strategy was profitable)"
        print(f"\nNet PnL by year, top performer by net PnL: {best}{tag}")
        for year, net in metrics[best].net_by_year.items():
            print(f"  {year}  {num(net):>14}")


def main() -> int:
    print("DEV BASELINES (data/dev only; amounts in Rs; Angel One 2026 charges on all years)")
    print(f"Equity Rs {num(CONFIG.starting_equity)} per silo, daily loss limit "
          f"{CONFIG.daily_loss_percent}%; fixed size, no halt on ruin, so MaxDD % can pass 100.")
    print("Gross PnL is after slippage, before charges. Cost drag is charges / |gross|.")
    silo("NSE SILO: Rs 1,00,000 notional/trade, 3 bps slippage/side", NSE)
    silo("MCX SILO: 1 lot/trade, 2 ticks slippage/side", MCX)
    silo("GOLDM (separate; SHORT HISTORY, not statistically meaningful)", ["GOLDM"], years=False)
    print("\nNote: MCX files are named for one contract but span earlier years, so they appear to "
          "be\nstitched from successive contracts; thin expiry-day bars make MCX fills unreliable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
