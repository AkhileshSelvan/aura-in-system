"""Stage 4B: pre-specified structural ablations of nse_rs_momentum_15m on data/dev only.

Nothing is searched: every variant, threshold and the best-variant rule is fixed here.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_dev_baselines import MCX, load_symbol, num, portfolio
from scripts.run_dev_hypotheses import HEADER, MCX_CONFIG, row
from src.backtest.engine import Backtester, guard_path, load_bars
from src.backtest.metrics import Metrics, profit_factor
from src.backtest.models import BacktestConfig, BacktestResult, Side, SymbolData, Trade
from src.data.common import DATA_DIR
from src.data.scrip_master import NSE_EQUITIES, NSE_UNIVERSE
from src.risk.indian_costs import calculate_round_trip_cost
from src.risk.market_config import ContractSpec, load_market_config
from src.strategy.hypotheses import MCX_HYPOTHESES, NSE_HYPOTHESIS, RsRules, rs_momentum_factory

BASE = BacktestConfig()
PREFIX, SUFFIX = "NSE_", "_FIVE_MINUTE.parquet"
TOP1, TOP2 = RsRules(), RsRules(picks=2)
LONG = RsRules(sides=frozenset({Side.LONG}))
SHORT = RsRules(sides=frozenset({Side.SHORT}))
FILTERED = RsRules(min_excess=0.01, min_rel_volume=1.3)
SCALES = ((1, "Rs 1L"), (3, "Rs 3L"))
SLIPPAGES = (Decimal(3), Decimal("1.5"))
YEARS = range(2016, 2025)
MIN_TRADES = 200  # about 25 a year: fewer are not eligible as best variant
MCX_HURDLE = Decimal("1.20")
SILVERM_KG = Decimal(5)


def load_universe(dev: Path) -> list[SymbolData]:
    """Every NSE dev file, Stage 4A names first; PermissionError for anything in the vault."""
    root = guard_path(dev)
    paths = {p.name.removeprefix(PREFIX).removesuffix(SUFFIX): guard_path(p)
             for p in root.glob(f"{PREFIX}*{SUFFIX}")}
    if absent := [s for s in NSE_EQUITIES if s not in paths]:
        raise SystemExit(f"missing dev files: {', '.join(absent)}")
    order = [s for s in NSE_UNIVERSE if s in paths]
    order += sorted(set(paths) - set(order))
    spec = load_market_config().instruments["NSE_EQ_GENERIC"]
    return [SymbolData(s, spec, load_bars(paths[s])) for s in order]


def execution(scale: int = 1, bps: Decimal = BASE.slippage_bps) -> BacktestConfig:
    # equity scales with size so the 2% loss breaker stays equivalent
    return replace(BASE, equity_notional=BASE.equity_notional * scale,
                   starting_equity=BASE.starting_equity * scale, slippage_bps=bps)


@dataclass(frozen=True, slots=True)
class Outcome:
    label: str
    result: BacktestResult
    metrics: Metrics


def evaluate(label: str, universe: Sequence[SymbolData], rules: RsRules,
             config: BacktestConfig = BASE) -> Outcome:
    factory = rs_momentum_factory(len(universe), rules)
    result = Backtester(config).run(universe, factory)
    return Outcome(label, result, portfolio(result))


def table(title: str, outcomes: Sequence[Outcome]) -> None:
    print(f"\n{title}\n{HEADER}\n{'-' * len(HEADER)}")
    for o in outcomes:
        print(row(o.label, o.metrics), flush=True)


def best_variant(outcomes: Sequence[Outcome]) -> Outcome | None:
    """Highest net PF with at least MIN_TRADES trades; None if no variant qualifies."""
    ranked = [(o.metrics.pf_net, o) for o in outcomes
              if o.metrics.trades >= MIN_TRADES and o.metrics.pf_net is not None]
    return max(ranked, key=lambda r: r[0])[1] if ranked else None


def yearly(outcome: Outcome) -> None:
    m = outcome.metrics
    print(f"  {'Year':<6}{'Trades':>8}{'Zero-Cost PnL':>16}{'Net PnL':>14}{'Net PF':>8}")
    for year in YEARS:
        nets = [t.net for t in outcome.result.trades if t.exit_ts.year == year]
        zero = m.zero_by_year.get(year, Decimal(0))
        net = m.net_by_year.get(year, Decimal(0))
        print(f"  {year:<6}{len(nets):>8,}{num(zero):>16}{num(net):>14}"
              f"{num(profit_factor(nets), 2):>8}")


def nse(universe: Sequence[SymbolData]) -> None:
    five = [d for d in universe if d.symbol in NSE_EQUITIES]
    n = f"{len(universe)}-stock"
    a5 = evaluate("5-stock Top-1+Bottom-1", five, TOP1)
    a1 = evaluate(f"{n} Top-1+Bottom-1", universe, TOP1)
    a2 = evaluate(f"{n} Top-2+Bottom-2", universe, TOP2)
    table("A. UNIVERSE & SELECTION BREADTH", [a5, a1, a2])

    longs = evaluate(f"{n} Long-only", universe, LONG)
    shorts = evaluate(f"{n} Short-only", universe, SHORT)
    table("B. DIRECTION ATTRIBUTION (Top-1+Bottom-1)",
          [longs, shorts, replace(a1, label=f"{n} Combined")])

    filtered = evaluate(f"{n} Excess1%+RVol1.3x", universe, FILTERED)
    table("C. CATALYST FILTER AT 10:15 (Top-1+Bottom-1)",
          [replace(a1, label=f"{n} No filter"), filtered])

    rows: list[Outcome] = []
    for tag, rules, done in (("NoFilter", TOP1, a1), ("Filter", FILTERED, filtered)):
        for scale, size in SCALES:
            for bps in SLIPPAGES:
                label, config = f"{tag} {size} {bps}bps", execution(scale, bps)
                rows.append(replace(done, label=label) if config == BASE
                            else evaluate(label, universe, rules, config))
    table(f"D. EXECUTION & SIZING ({n}; 1.5 bps assumes every limit order fills)", rows)

    variants = [a5, a1, a2, longs, shorts, filtered]
    best = best_variant(variants)
    print(f"\nBEST STRUCTURAL VARIANT: highest Net PF of the {len(variants)} variants in A-C at "
          f"Rs 1L / 3 bps with >= {MIN_TRADES} trades")
    if best is None:
        print("  none qualifies")
        return
    loss = " - still loses money" if best.metrics.net <= 0 else ""
    print(f"  {best.label}: Net PF {num(best.metrics.pf_net, 2)}, Net PnL "
          f"{num(best.metrics.net)}{loss}")
    yearly(best)


def silverm_spec(mic: ContractSpec) -> ContractSpec:
    return replace(mic, symbol="SILVERM", lot_size=mic.lot_size * SILVERM_KG,
                   rupee_per_point=mic.rupee_per_point * SILVERM_KG)


def reprice(trades: Sequence[Trade], spec: ContractSpec) -> list[Decimal]:
    """Net PnL of the same one-lot fills on another contract size."""
    nets: list[Decimal] = []
    for t in trades:
        long = t.side is Side.LONG
        buy, sell = (t.entry_price, t.exit_price) if long else (t.exit_price, t.entry_price)
        nets.append(calculate_round_trip_cost(
            spec.segment, BASE.broker, buy, sell, t.qty, spec).net_pnl)
    return nets


def silver_note() -> list[str]:
    """Three lines: SILVERMIC, SILVERM and the verdict, for both Stage 4A MCX hypotheses."""
    universe = [load_symbol(s) for s in MCX]  # whole silo: the loss breaker is shared
    mic = load_market_config().instruments["SILVERMIC"]
    specs = (("1x SILVERMIC (1 kg)", mic), ("1x SILVERM   (5 kg)", silverm_spec(mic)))
    cells: list[list[str]] = [[], []]
    verdicts: list[str] = []
    for name, factory in MCX_HYPOTHESES.items():
        result = Backtester(MCX_CONFIG).run(universe, factory)
        trades = [t for t in result.trades if t.symbol == "SILVERMIC"]
        pf: Decimal | None = None
        for i, (_, spec) in enumerate(specs):
            nets = reprice(trades, spec)
            pf = profit_factor(nets)
            cells[i].append(f"{name}: {len(nets):,} trades, Net {num(sum(nets, Decimal(0)))}, "
                            f"PF {num(pf, 2)}")
        clears = pf is not None and pf > MCX_HURDLE
        verdicts.append(f"{name} {'CLEARS' if clears else 'does NOT clear'} (PF {num(pf, 2)})")
    lines = [f"  {label}  {' | '.join(c)}" for (label, _), c in zip(specs, cells, strict=True)]
    return [*lines, f"  SILVERM Net PF > {MCX_HURDLE}? {'; '.join(verdicts)}"]


def main() -> int:
    universe = load_universe(DATA_DIR / "dev")
    print(f"STAGE 4B NSE DIAGNOSTICS: {NSE_HYPOTHESIS} (data/dev only; Rs; Angel One 2026 charges "
          "on all years)")
    for d in universe:
        print(f"  {d.symbol:<14}{len(d.bars):>9,} bars  {d.bars[0].ts:%Y-%m-%d} -> "
              f"{d.bars[-1].ts:%Y-%m-%d}")
    if len(universe) < len(NSE_UNIVERSE):
        print(f"WARNING: only {len(universe)} of {len(NSE_UNIVERSE)} NSE symbols are in data/dev; "
              "run download_indian_data.py --append-nse first.")
    nse(universe)
    print("\nMCX SILVER CONTRACT SCALING (same SILVERMIC dev fills, 2 ticks/side, flat Rs 40 "
          "brokerage)")
    print("\n".join(silver_note()))
    print("\nNotes: a day is ranked when 90% of the basket (5 of 5, 18 of 20) has a complete first "
          "hour. The\nfilter drops a failing pick without substitution. The universe is today's "
          "large caps (survivorship\nbias), and the best variant is picked in-sample. SILVERM is "
          "priced on SILVERMIC fills, not its own book.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
