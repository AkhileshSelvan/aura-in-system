"""Decimal performance statistics. Undefined ratios are None."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from src.backtest.models import Trade

ZERO = Decimal(0)
TRADING_DAYS = Decimal(252)


@dataclass(frozen=True, slots=True)
class Metrics:
    trades: int
    win_rate: Decimal | None  # percent of trades with net > 0
    zero_cost: Decimal  # no slippage, no charges
    slippage: Decimal
    gross: Decimal  # after slippage, before charges
    charges: Decimal
    net: Decimal  # after slippage and charges
    cost_drag: Decimal | None  # charges as percent of |gross|
    pf_zero: Decimal | None
    pf_gross: Decimal | None
    pf_net: Decimal | None
    sharpe: Decimal | None  # daily net / starting equity, all sessions, x sqrt(252)
    max_drawdown: Decimal
    max_drawdown_pct: Decimal  # of the running equity peak
    avg_net: Decimal | None
    net_by_year: dict[int, Decimal]
    zero_by_year: dict[int, Decimal]
    trades_per_year: Decimal | None
    avg_hold_hours: Decimal | None

    @property
    def costs(self) -> Decimal:
        """Slippage plus charges: everything between zero-cost and net."""
        return self.slippage + self.charges


def profit_factor(values: Iterable[Decimal]) -> Decimal | None:
    items = list(values)
    losses = -sum((v for v in items if v < 0), ZERO)
    return sum((v for v in items if v > 0), ZERO) / losses if losses else None


def sharpe(daily: Sequence[Decimal]) -> Decimal | None:
    if len(daily) < 2:
        return None
    mean = sum(daily, ZERO) / len(daily)
    variance = sum(((d - mean) ** 2 for d in daily), ZERO) / (len(daily) - 1)
    return mean / variance.sqrt() * TRADING_DAYS.sqrt() if variance else None


def drawdown(start: Decimal, pnls: Iterable[Decimal]) -> tuple[Decimal, Decimal]:
    equity = peak = start
    worst = worst_pct = ZERO
    for pnl in pnls:
        equity += pnl
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
        worst_pct = max(worst_pct, (peak - equity) / peak * 100)
    return worst, worst_pct


def compute_metrics(
    trades: Sequence[Trade], sessions: Iterable[date], starting_equity: Decimal
) -> Metrics:
    """``trades`` in exit order; ``sessions`` includes days without a trade."""
    count = len(trades)
    zero = sum((t.zero_cost_pnl for t in trades), ZERO)
    gross = sum((t.gross for t in trades), ZERO)
    charges = sum((t.charges for t in trades), ZERO)
    net = sum((t.net for t in trades), ZERO)
    days = dict.fromkeys(sorted(set(sessions)), ZERO)
    years = {day.year: ZERO for day in days}
    zero_years = dict(years)
    for trade in trades:
        day = trade.exit_ts.date()
        days[day] += trade.net  # KeyError if a trade falls outside the sessions
        years[day.year] += trade.net
        zero_years[day.year] += trade.zero_cost_pnl
    span = Decimal((max(days) - min(days)).days + 1) / Decimal("365.25") if days else ZERO
    held = sum((Decimal((t.exit_ts - t.entry_ts).total_seconds()) for t in trades), ZERO)
    worst, worst_pct = drawdown(starting_equity, (t.net for t in trades))
    wins = sum(t.net > 0 for t in trades)
    return Metrics(
        trades=count,
        win_rate=Decimal(wins) / count * 100 if count else None,
        zero_cost=zero,
        slippage=zero - gross,
        gross=gross,
        charges=charges,
        net=net,
        cost_drag=charges / abs(gross) * 100 if gross else None,
        pf_zero=profit_factor(t.zero_cost_pnl for t in trades),
        pf_gross=profit_factor(t.gross for t in trades),
        pf_net=profit_factor(t.net for t in trades),
        sharpe=sharpe([d / starting_equity for d in days.values()]),
        max_drawdown=worst,
        max_drawdown_pct=worst_pct,
        avg_net=net / count if count else None,
        net_by_year=years,
        zero_by_year=zero_years,
        trades_per_year=count / span if span else None,
        avg_hold_hours=held / 3600 / count if count else None,
    )
