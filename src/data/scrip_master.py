"""Angel One scrip master: daily cached download and instrument resolution."""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from src.data.common import (
    DATA_DIR,
    Clock,
    DataPipelineError,
    Sleep,
    Uniform,
    backoff_delay,
    ist_now,
)
from src.risk.market_config import Exchange

SCRIP_MASTER_URLS = (
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
)
MCX_FUTURES = ("GOLDTEN", "GOLDM", "CRUDEOILM", "SILVERMIC")
NSE_EQUITIES = ("RELIANCE-EQ", "HDFCBANK-EQ", "ICICIBANK-EQ", "SBIN-EQ", "INFY-EQ")
NSE_EXPANSION_SYMBOLS = (
    "TCS-EQ", "HCLTECH-EQ", "WIPRO-EQ", "AXISBANK-EQ", "KOTAKBANK-EQ", "BAJFINANCE-EQ",
    "MARUTI-EQ", "TATASTEEL-EQ", "HINDALCO-EQ", "SUNPHARMA-EQ", "CIPLA-EQ", "LT-EQ",
    "BHARTIARTL-EQ", "ITC-EQ", "NTPC-EQ",
)
NSE_UNIVERSE = NSE_EQUITIES + NSE_EXPANSION_SYMBOLS

ROLLOVER_DAYS = 5

_MAX_ATTEMPTS = 4
_TIMEOUT = (10, 60)
_CHUNK_BYTES = 1 << 20

Row = Mapping[str, Any]


class ScripMasterError(DataPipelineError):
    pass


class _RetryableStatus(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Instrument:
    exchange: Exchange
    name: str  # requested name: MCX underlying or NSE trading symbol
    symbol: str  # exact exchange trading symbol, so each futures contract is distinct
    token: str
    expiry: date | None = None


def _load(path: Path) -> list[Row]:
    """Parse a scrip master, raising ValueError when truncated or not a non-empty row list."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError("scrip master is not a non-empty list of objects")
    return rows


def _stream_to(url: str, path: Path, session: Any) -> None:
    with session.get(url, stream=True, timeout=_TIMEOUT) as response:
        status = int(response.status_code)
        if status == 429 or status >= 500:
            raise _RetryableStatus
        if status != 200:
            raise ScripMasterError(f"scrip master download returned HTTP {status}")
        with path.open("wb") as out:
            for chunk in response.iter_content(chunk_size=_CHUNK_BYTES):
                out.write(chunk)


def download_scrip_master(
    data_dir: Path = DATA_DIR,
    *,
    session: Any = None,
    sleep: Sleep = time.sleep,
    uniform: Uniform = random.uniform,
    clock: Clock = ist_now,
) -> Path:
    """Return today's (IST) cached scrip master, downloading it when absent or corrupt."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"scrip_master_{clock().date().isoformat()}.json"
    if path.exists():
        try:
            _load(path)
            return path
        except ValueError:
            pass  # corrupt cache: replaced below

    http = requests.Session() if session is None else session
    part = path.with_suffix(".json.part")
    try:
        for url in SCRIP_MASTER_URLS:
            for attempt in range(_MAX_ATTEMPTS):
                try:
                    _stream_to(url, part, http)
                    _load(part)
                except ScripMasterError:
                    break  # permanent HTTP error: go to the fallback host
                except (requests.RequestException, _RetryableStatus, ValueError):
                    if attempt + 1 < _MAX_ATTEMPTS:
                        sleep(backoff_delay(attempt, 1.0, 30.0, uniform))
                else:
                    os.replace(part, path)
                    return path
    finally:
        part.unlink(missing_ok=True)
    raise ScripMasterError("scrip master download failed on every host")


def load_scrip_master(path: Path) -> list[Row]:
    try:
        return _load(path)
    except (OSError, ValueError):
        raise ScripMasterError(f"cannot read scrip master {path.name}") from None


def _parse_expiry(value: object) -> date | None:
    try:
        return datetime.strptime(str(value).title(), "%d%b%Y").date()  # noqa: DTZ007
    except ValueError:
        return None


def resolve_mcx_front_month(rows: Iterable[Row], name: str, today: date) -> Instrument:
    """Nearest MCX commodity future expiring more than ``ROLLOVER_DAYS`` after IST ``today``."""
    live = [
        (expiry, row)
        for row in rows
        if row.get("exch_seg") == "MCX"
        and row.get("name") == name
        and row.get("instrumenttype") == "FUTCOM"
        and (expiry := _parse_expiry(row.get("expiry"))) is not None
        and expiry > today + timedelta(days=ROLLOVER_DAYS)
    ]
    if not live:
        raise ScripMasterError(f"no active MCX future for {name}")
    front = min(expiry for expiry, _ in live)
    matches = [row for expiry, row in live if expiry == front]
    return _instrument(Exchange.MCX, name, matches, front)


def resolve_nse_equity(rows: Iterable[Row], symbol: str) -> Instrument:
    matches = [r for r in rows if r.get("exch_seg") == "NSE" and r.get("symbol") == symbol]
    return _instrument(Exchange.NSE, symbol, matches, None)


def _instrument(
    exchange: Exchange, name: str, matches: list[Row], expiry: date | None
) -> Instrument:
    if len(matches) != 1:
        raise ScripMasterError(f"expected one {exchange} match for {name}, found {len(matches)}")
    symbol, token = str(matches[0].get("symbol", "")), str(matches[0].get("token", ""))
    if not token.isdigit() or not symbol or not symbol.replace("-", "").isalnum():
        raise ScripMasterError(f"malformed scrip master row for {name}")
    return Instrument(exchange, name, symbol, token, expiry)


def resolve_universe(
    rows: Iterable[Row],
    today: date,
    mcx: Iterable[str] = MCX_FUTURES,
    nse: Iterable[str] = NSE_EQUITIES,
) -> list[Instrument]:
    table = list(rows)
    return [resolve_mcx_front_month(table, n, today) for n in mcx] + [
        resolve_nse_equity(table, s) for s in nse
    ]
