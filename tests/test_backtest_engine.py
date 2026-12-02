from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest

from src.backtest.engine import Backtester, guard_path, load_bars
from src.backtest.metrics import compute_metrics, drawdown, profit_factor, sharpe
from src.backtest.models import (
    BacktestConfig,
    BacktestResult,
    Bar,
    ExitReason,
    IntradayStrategy,
    Side,
    Signal,
    SymbolData,
)
from src.risk.indian_costs import calculate_round_trip_cost
from src.risk.market_config import Broker, load_market_config
from src.risk.session_calendar import IST, SessionTimes, session_times
from src.strategy.baselines import (
    BASELINES,
    Atr,
    OpeningRangeBreakout,
    SessionEma,
    SessionVwap,
    VwapMeanReversion,
    VwapTrend,
)

SPECS = load_market_config().instruments
EQ, CRUDE = SPECS["NSE_EQ_GENERIC"], SPECS["CRUDEOILM"]
DAY = date(2026, 7, 1)  # Wednesday, US DST
WINTER = date(2026, 12, 2)  # Wednesday, no US DST
NO_SLIP = BacktestConfig(slippage_bps=D(0), slippage_ticks=D(0))
WIDE = Signal(Side.LONG, D(50), target_distance=D(50))


def at(day: date, hhmm: str) -> datetime:
    return datetime.combine(day, time.fromisoformat(hhmm), IST)


def bar(ts: datetime, o: float = 100, h: float | None = None, low: float | None = None,
        c: float | None = None, v: float = 10) -> Bar:
    c = o if c is None else c
    return Bar(ts, o, max(o, c) if h is None else h, min(o, c) if low is None else low, c, v)


def flat(day: date, start: str, n: int, price: float = 100) -> list[Bar]:
    return [bar(at(day, start) + timedelta(minutes=5 * i), price) for i in range(n)]


class Scripted:
    """Emits the given signals at the close of the bars opening at the given times."""

    def __init__(self, plan: dict[datetime, Signal], max_trades: int = 99) -> None:
        self.plan, self.max_trades_per_day = plan, max_trades
        self.seen, self.started = list[datetime](), list[date]()

    def start_session(self, session: date, times: SessionTimes) -> None:
        self.started.append(session)

    def on_bar(self, bar: Bar) -> Signal | None:
        self.seen.append(bar.ts)
        return self.plan.get(bar.ts)


def run(bars: list[Bar], plan: dict[datetime, Signal], config: BacktestConfig = NO_SLIP,
        symbol: str = "X", max_trades: int = 99) -> BacktestResult:
    spec = CRUDE if symbol == "CRUDEOILM" else EQ
    return Backtester(config).run(
        [SymbolData(symbol, spec, bars)], lambda: Scripted(plan, max_trades)
    )


# --- vault guard ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "parts", [("sealed_vault", "a.parquet"), ("dev", "..", "sealed_vault", "a"),
              ("SEALED_VAULT", "a"), ("sealed_vault",)]
)
def test_vault_paths_are_refused(tmp_path: Path, parts: tuple[str, ...]) -> None:
    for check in (guard_path, load_bars):
        fn: Callable[[Path], object] = check
        with pytest.raises(PermissionError):
            fn(tmp_path.joinpath(*parts))


def test_symlink_into_vault_is_refused(tmp_path: Path) -> None:
    (tmp_path / "sealed_vault").mkdir()
    (tmp_path / "sealed_vault" / "a.parquet").write_bytes(b"")
    (tmp_path / "dev").symlink_to(tmp_path / "sealed_vault")
    (tmp_path / "file").symlink_to(tmp_path / "sealed_vault" / "a.parquet")
    for path in (tmp_path / "dev" / "a.parquet", tmp_path / "file"):
        with pytest.raises(PermissionError):
            load_bars(path)
    assert guard_path(tmp_path / "ok.parquet").name == "ok.parquet"


# --- execution ------------------------------------------------------------------------------


def test_signal_fills_at_next_open_never_signal_bar() -> None:
    bars = [bar(at(DAY, "10:00"), 100, 120, 80, 110), bar(at(DAY, "10:05"), 111, c=112),
            bar(at(DAY, "10:10"), 113)]
    trade, = run(bars, {at(DAY, "10:00"): WIDE}).trades
    assert (trade.entry_ts, trade.entry_price) == (at(DAY, "10:05"), D(111))
    assert (trade.exit_price, trade.reason) == (D(113), ExitReason.SESSION_END)
    assert run(bars, {at(DAY, "10:10"): WIDE}).trades == ()  # no next bar


def test_signal_does_not_carry_overnight() -> None:
    bars = flat(DAY, "14:00", 2) + flat(DAY + timedelta(days=1), "10:00", 3)
    assert run(bars, {at(DAY, "14:05"): WIDE}).trades == ()


def test_future_bars_cannot_change_past_decisions() -> None:
    walk = [100 + ((i * 7919) % 23 - 11) * 0.3 for i in range(75)]

    def bars(tail: float) -> list[Bar]:
        prices = walk[:40] + [p + tail for p in walk[40:]]
        return [bar(at(DAY, "09:15") + timedelta(minutes=5 * i), p, p + 0.5, p - 0.5, p + 0.1)
                for i, p in enumerate(prices)]

    times = session_times(EQ.segment.exchange, DAY)
    for factory in BASELINES.values():
        seen = []
        for tail in (0.0, 25.0):
            strategy = factory()
            strategy.start_session(DAY, times)
            seen.append([strategy.on_bar(b) for b in bars(tail)][:40])
        assert seen[0] == seen[1]


@pytest.mark.parametrize("side", list(Side))
def test_slippage_is_adverse_on_both_sides(side: Side) -> None:
    signal = Signal(side, D(50), target_distance=D(50))
    for symbol, slip in (("X", D("0.03")), ("CRUDEOILM", D(2))):
        trade, = run(flat(DAY, "10:00", 4), {at(DAY, "10:00"): signal}, BacktestConfig(),
                     symbol).trades
        assert trade.entry_price == 100 + side.sign * slip
        assert trade.exit_price == 100 - side.sign * slip
        assert trade.gross < 0


@pytest.mark.parametrize("side", list(Side))
@pytest.mark.parametrize("delay", [1, 2])  # entry bar and a later bar
def test_stop_always_beats_target_in_same_bar(side: Side, delay: int) -> None:
    bars = flat(DAY, "10:00", 4)
    bars[delay] = bar(bars[delay].ts, 100, 110, 90)
    signal = Signal(side, D(5), target_distance=D(5))
    trade, = run(bars, {at(DAY, "10:00"): signal}).trades
    assert (trade.reason, trade.exit_price) == (ExitReason.STOP, D(100 - 5 * side.sign))


def test_target_stop_and_gap_fills() -> None:
    plan = {at(DAY, "10:00"): Signal(Side.LONG, D(5), target_distance=D(5))}
    for last, price, reason in (
        (bar(at(DAY, "10:10"), 100, 106, 99), D(105), ExitReason.TARGET),
        (bar(at(DAY, "10:10"), 120), D(105), ExitReason.TARGET),  # no gap bonus
        (bar(at(DAY, "10:10"), 90), D(90), ExitReason.STOP),  # gap through the stop
    ):
        trade, = run([*flat(DAY, "10:00", 2), last], plan).trades
        assert (trade.exit_price, trade.reason) == (price, reason)


def test_entry_gapped_past_target_exits_at_open() -> None:
    plan = {at(DAY, "10:00"): Signal(Side.LONG, D(5), target_price=D(101))}
    trade, = run([bar(at(DAY, "10:00")), bar(at(DAY, "10:05"), 104)], plan).trades
    assert trade.entry_price == trade.exit_price == D(104)


# --- session rules --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("symbol", "day", "start", "exit_at", "cutoff"),
    [("X", DAY, "14:30", "15:10", "15:00"),
     ("CRUDEOILM", DAY, "22:30", "23:10", "23:00"),
     ("CRUDEOILM", WINTER, "22:55", "23:35", "23:25")],
)
def test_forced_square_off_and_entry_cutoff(
    symbol: str, day: date, start: str, exit_at: str, cutoff: str
) -> None:
    bars = flat(day, start, 11)
    trade, = run(bars, {bars[0].ts: WIDE}, symbol=symbol).trades
    assert (trade.reason, trade.exit_ts) == (ExitReason.SQUARE_OFF, at(day, exit_at))
    slipped, = run(bars, {bars[0].ts: WIDE}, BacktestConfig(), symbol).trades
    assert slipped.exit_price < trade.exit_price
    on_time = at(day, cutoff) - timedelta(minutes=5)  # fills exactly at the cutoff
    assert run(bars, {on_time: WIDE}, symbol=symbol).trades[0].entry_ts == at(day, cutoff)
    assert run(bars, {at(day, cutoff): WIDE}, symbol=symbol).trades == ()


def test_missing_square_off_bar_still_exits_same_day() -> None:
    bars = [*flat(DAY, "14:30", 3), bar(at(DAY, "15:20"), 99)]
    trade, = run(bars, {bars[0].ts: WIDE}).trades
    assert (trade.reason, trade.exit_price) == (ExitReason.SQUARE_OFF, D(99))


def test_invalid_session_bars_are_invisible() -> None:
    sunday = date(2026, 7, 5)
    bars = [bar(at(DAY, "09:10")), *flat(DAY, "15:25", 2), *flat(sunday, "10:00", 3)]
    strategy = Scripted({})
    result = Backtester(NO_SLIP).run([SymbolData("X", EQ, bars)], lambda: strategy)
    assert strategy.seen == [at(DAY, "15:25")]
    assert result.sessions == {"X": (DAY,)}


def test_max_trades_per_day() -> None:
    bars = flat(DAY, "10:00", 12)
    for i in (2, 5, 8):
        bars[i] = bar(bars[i].ts, 100, 100, 90)
    plan = {bars[i].ts: Signal(Side.LONG, D(5), target_distance=D(5)) for i in (0, 3, 6)}
    loose = BacktestConfig(slippage_bps=D(0), daily_loss_percent=D(50))
    assert len(run(bars, plan, loose, max_trades=2).trades) == 2
    assert len(run(bars, plan, loose).trades) == 3


def test_daily_loss_breaker_blocks_rest_of_day_only() -> None:
    def day_bars(day: date) -> list[Bar]:
        bars = flat(day, "10:00", 8)
        bars[2] = bar(bars[2].ts, 100, 100, 85, 85)  # -15% of 1,00,000 > 10,000 limit
        return bars

    nxt = DAY + timedelta(days=1)
    bars = day_bars(DAY) + day_bars(nxt)
    plan = {at(d, t): Signal(Side.LONG, D(15), target_distance=D(15))
            for d in (DAY, nxt) for t in ("10:00", "10:15")}
    result = run(bars, plan)
    assert [t.entry_ts for t in result.trades] == [at(DAY, "10:05"), at(nxt, "10:05")]
    assert result.breaker_days == (DAY, nxt)
    loose = BacktestConfig(slippage_bps=D(0), daily_loss_percent=D(50))
    assert len(run(bars, plan, loose).trades) == 4


def test_breaker_counts_open_losses_and_spans_symbols() -> None:
    falling = flat(DAY, "10:00", 2) + flat(DAY, "10:10", 5, 88)
    steady = flat(DAY, "10:00", 7)
    plan = {at(DAY, "10:00"): WIDE}
    late = {at(DAY, "10:15"): WIDE}
    strategies = iter([Scripted(plan), Scripted(late)])
    result = Backtester(NO_SLIP).run(
        [SymbolData("A", EQ, falling), SymbolData("B", EQ, steady)], lambda: next(strategies)
    )
    assert [t.symbol for t in result.trades] == ["A"]


# --- accounting -----------------------------------------------------------------------------


@pytest.mark.parametrize("side", list(Side))
@pytest.mark.parametrize("symbol", ["X", "CRUDEOILM"])
def test_exact_reconciliation_with_stage1_costs(symbol: str, side: Side) -> None:
    bars = [bar(at(DAY, "10:00"), 2873.35), bar(at(DAY, "10:05"), 2871.15),
            bar(at(DAY, "10:10"), 2890.0, c=2895.6)]
    signal = Signal(side, D(90), target_distance=D(90))
    result = run(bars, {at(DAY, "10:00"): signal}, BacktestConfig(), symbol)
    trade, = result.trades
    spec = CRUDE if symbol == "CRUDEOILM" else EQ
    if symbol == "X":
        entry = D("2871.15") * (1 + side.sign * D("0.0003"))
        exit_ = D("2895.6") * (1 - side.sign * D("0.0003"))
        qty = 34
        assert trade.margin == entry * 34 * D("0.20") <= D(20000)
    else:
        entry, exit_, qty = D("2871.15") + 2 * side.sign, D("2895.6") - 2 * side.sign, 1
    buy, sell = (entry, exit_) if side is Side.LONG else (exit_, entry)
    cost = calculate_round_trip_cost(spec.segment, Broker.ANGEL_ONE, buy, sell, qty, spec)
    assert (trade.entry_price, trade.exit_price, trade.qty) == (entry, exit_, qty)
    assert trade.cost == cost
    assert trade.gross == (exit_ - entry) * side.sign * qty * spec.rupee_per_point
    assert trade.net == trade.gross - trade.charges
    assert result.equity_curve == ((trade.exit_ts, D(500000) + cost.net_pnl),)
    for value in (trade.gross, trade.charges, trade.net, result.equity_curve[0][1]):
        assert isinstance(value, D)


def test_notional_too_small_is_skipped() -> None:
    tiny = BacktestConfig(equity_notional=D(50))
    assert run(flat(DAY, "10:00", 4), {at(DAY, "10:00"): WIDE}, tiny).trades == ()


def test_signal_validation() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        Signal(Side.LONG, D(1))
    with pytest.raises(TypeError):
        Signal(Side.LONG, 1.0, target_distance=D(1))  # type: ignore[arg-type]


def test_metrics() -> None:
    assert profit_factor([D(30), D(-10), D(-5)]) == 2
    assert profit_factor([D(1)]) is None
    assert drawdown(D(100), [D(50), D(-30), D(10), D(-60)]) == (D(80), D(8000) / D(150))
    assert sharpe([D(1), D(1)]) is None
    assert sharpe([D(0), D(2)]) == D(1) / D(2).sqrt() * D(252).sqrt()
    bars = flat(DAY, "10:00", 4) + flat(WINTER, "10:00", 4)
    result = run(bars, {at(d, "10:00"): WIDE for d in (DAY, WINTER)})
    sessions = [*result.sessions["X"], date(2025, 7, 1)]
    m = compute_metrics(result.trades, sessions, D(500000))
    assert (m.trades, m.win_rate, m.gross, m.net) == (2, D(0), D(0), -m.charges)
    assert (m.cost_drag, m.pf_gross, m.pf_net) == (None, None, D(0))
    assert m.net_by_year == {2025: D(0), 2026: m.net}
    assert (m.avg_net, m.max_drawdown) == (m.net / 2, -m.net)
    assert m.max_drawdown_pct == -m.net / 5000
    empty = compute_metrics([], [DAY], D(1))
    assert (empty.trades, empty.win_rate, empty.sharpe) == (0, None, None)


# --- strategies -----------------------------------------------------------------------------


def begin(strategy: IntradayStrategy, day: date = DAY) -> None:
    strategy.start_session(day, session_times(EQ.segment.exchange, day))


def test_indicators_reset_without_overnight_gap() -> None:
    atr, vwap, ema = Atr(), SessionVwap(), SessionEma()
    for b in flat(DAY, "09:15", 20):
        wide = bar(b.ts, 100, 101, 99)
        atr.update(wide)
        vwap.update(wide)
        ema.update(wide.close)
    assert (atr.value, vwap.value, ema.value) == (2, 100, 100)
    atr.start_session()
    vwap.start_session()
    ema.start_session()
    assert vwap.value is None and ema.value is None
    atr.update(bar(at(WINTER, "09:15"), 500, 501, 499))  # 400-point gap ignored
    assert atr.value == 2


def test_orb_breaks_only_after_full_range() -> None:
    strategy = OpeningRangeBreakout()
    begin(strategy)
    ranged = [bar(b.ts, 100, 101, 99) for b in flat(DAY, "09:15", 14)]
    assert not any(strategy.on_bar(b) for b in ranged)
    signal = strategy.on_bar(bar(at(DAY, "10:25"), 100, 103, 100, 102))
    assert signal is not None and signal.side is Side.LONG
    assert signal.target_distance is not None
    assert abs(signal.target_distance / signal.stop_distance - D(5) / D(3)) < D("1e-9")
    begin(strategy, WINTER)
    for b in ranged[:5]:  # 5 of 6 opening bars: no trade all day
        strategy.on_bar(bar(at(WINTER, b.ts.strftime("%H:%M")), 100, 101, 99))
    assert strategy.on_bar(bar(at(WINTER, "09:50"), 100, 120, 100, 119)) is None


def test_vwap_trend_enters_on_reclaim() -> None:
    strategy = VwapTrend()
    begin(strategy)
    for i, b in enumerate(flat(DAY, "09:15", 30)):
        p = 100 + i * 0.5
        assert strategy.on_bar(bar(b.ts, p, p + 0.2, p - 0.2, p + 0.1)) is None
    assert strategy.vwap.value is not None
    dip = bar(at(DAY, "11:45"), 114, 115, 100, 115)
    signal = strategy.on_bar(dip)
    assert signal is not None and signal.side is Side.LONG


def test_vwap_mr_fades_to_vwap_inside_mid_session() -> None:
    def signal_at(start: str) -> Signal | None:
        strategy = VwapMeanReversion()
        begin(strategy)
        bars = [bar(b.ts, 100, 100.5, 99.5) for b in flat(DAY, start, 20)]
        for b in bars:
            assert strategy.on_bar(b) is None
        return strategy.on_bar(bar(bars[-1].end, 100, 103, 100, 103))

    signal = signal_at("09:15")
    assert signal is not None and signal.side is Side.SHORT
    assert signal.target_price is not None and D(100) < signal.target_price < D(103)
    assert signal_at("12:15") is not None  # bar ends 14:00, exactly 60 min before cutoff
    assert signal_at("12:20") is None
