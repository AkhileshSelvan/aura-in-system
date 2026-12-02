"""5-minute NSE candles -> sanitised daily bars, in memory only (parquet is never modified).

A session is the 09:15-17:00 IST bars of one date (NSE ran to 17:00 on 2021-02-24); pre-open bars
and evening Muhurat sessions are dropped. ``exec_open_0920`` is NaN when that bar is missing.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path

import pandas as pd

from src.backtest.engine import guard_path
from src.data.smartapi_fetcher import validate_candles

log = logging.getLogger(__name__)

EXEC_COLUMN = "exec_open_0920"
PRICE_COLUMNS = ["open", "high", "low", "close", EXEC_COLUMN]
JUMP_UP, JUMP_DOWN = 2.5, 0.4
SESSION_OPEN, EXEC_BAR, LAST_BAR = time(9, 15), time(9, 20), time(15, 25)
SESSION_END = time(17, 0)
# A jump within 5% of one of these is that scale change plus a real overnight return.
CLEAN_FACTORS = (3, 4, 5, 6, 8, 10, 15, 20, 25, 50, 100)
CLEAN_TOLERANCE = 0.05


@dataclass(frozen=True, slots=True)
class ScaleJump:
    symbol: str
    day: date
    prior_close: float
    open: float
    factor: float  # prior prices are multiplied by this, prior volume divided

    @property
    def ratio(self) -> float:
        return self.open / self.prior_close


def resample_daily(frame: pd.DataFrame) -> pd.DataFrame:
    """Unadjusted daily OHLCV plus ``exec_open_0920``, indexed by date."""
    validate_candles(frame)
    clock = frame["timestamp"].dt.time
    bars = frame[(clock >= SESSION_OPEN) & (clock < SESSION_END)]
    clock, day = bars["timestamp"].dt.time, bars["timestamp"].dt.date
    daily = bars.groupby(day).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"),
    )
    daily["volume"] = daily["volume"].astype("float64")
    at_0920 = clock == EXEC_BAR
    daily[EXEC_COLUMN] = bars.loc[at_0920, "open"].set_axis(day[at_0920])
    regular = day[clock < LAST_BAR].unique()  # excludes evening Muhurat sessions
    daily = daily[daily.index.isin(regular)]
    daily.index.name = "day"
    return daily


def _factor(ratio: float) -> float:
    for n in CLEAN_FACTORS:
        for clean in (float(n), 1 / n):
            if abs(ratio / clean - 1) <= CLEAN_TOLERANCE:
                return clean
    return ratio


def sanitize_daily(symbol: str, daily: pd.DataFrame) -> tuple[pd.DataFrame, list[ScaleJump]]:
    """Back-adjusted copy. Factors are constants, so scale-free indicators stay causal."""
    ratios = daily["open"] / daily["close"].shift()
    jumps: list[ScaleJump] = []
    out = daily.copy()
    scale = pd.Series(1.0, index=daily.index)
    for day, ratio in ratios[(ratios > JUMP_UP) | (ratios < JUMP_DOWN)].items():
        prior = daily.index < day
        jump = ScaleJump(symbol, day, float(daily.loc[prior, "close"].iloc[-1]),
                         float(daily.loc[day, "open"]), _factor(float(ratio)))
        jumps.append(jump)
        scale[prior] *= jump.factor
        log.warning("scale jump %s %s: open/prior close = %.4f; prior prices x %g",
                    symbol, day, jump.ratio, jump.factor)
    # 4 dp: exact for paise quotes under the 10:1 rescales, and bounds Decimal width
    out[PRICE_COLUMNS] = out[PRICE_COLUMNS].mul(scale, axis=0).round(4)
    out["volume"] = out["volume"] / scale
    return out, jumps


def load_daily(symbol: str, path: Path) -> tuple[pd.DataFrame, list[ScaleJump]]:
    """PermissionError for any path in the sealed vault."""
    return sanitize_daily(symbol, resample_daily(pd.read_parquet(guard_path(path))))


def load_universe(
    dev: Path, symbols: Sequence[str]
) -> tuple[dict[str, pd.DataFrame], list[ScaleJump]]:
    root = guard_path(dev)
    frames: dict[str, pd.DataFrame] = {}
    jumps: list[ScaleJump] = []
    for symbol in symbols:
        frames[symbol], found = load_daily(symbol, root / f"NSE_{symbol}_FIVE_MINUTE.parquet")
        jumps += found
    return frames, jumps
