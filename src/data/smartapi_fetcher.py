"""Angel One SmartAPI historical candles -> validated Parquet.

Credentials come only from ``.env``. Each field may use any of the prefixes SMARTAPI_,
ANGEL_ONE_, ANGELONE_ or ANGEL_ with: API_KEY; CLIENT_ID / CLIENT_CODE; MPIN / PIN;
TOTP_SECRET.

The SDK logs request headers and bodies (API key, MPIN, TOTP) on failure, and its exceptions
can carry raw responses or token-bearing URLs. Its loggers are therefore silenced and no SDK
exception text is ever propagated.
"""

from __future__ import annotations

import importlib
import logging
import os
import random
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import numpy as np
import pandas as pd
import pyotp
import requests
from dotenv import dotenv_values

from src.data.common import (
    DATA_DIR,
    PROJECT_ROOT,
    Clock,
    DataPipelineError,
    Sleep,
    Uniform,
    backoff_delay,
    ist_now,
)
from src.data.scrip_master import Instrument
from src.risk.session_calendar import IST, to_ist

PACING_SECONDS = 1.25
MAX_ATTEMPTS = 6
BACKOFF_BASE = 2.0
BACKOFF_CAP = 60.0
MAX_BAD_PER_MILLE = 5  # 0.5%
PRICE_COLUMNS = ["open", "high", "low", "close"]
COLUMNS = ["timestamp", *PRICE_COLUMNS, "volume"]

_LOG = logging.getLogger(__name__)
_PREFIXES = ("SMARTAPI_", "ANGEL_ONE_", "ANGELONE_", "ANGEL_")
_FIELDS: Mapping[str, tuple[str, ...]] = {
    "api_key": ("API_KEY",),
    "client_id": ("CLIENT_ID", "CLIENT_CODE"),
    "mpin": ("MPIN", "PIN"),
    "totp_secret": ("TOTP_SECRET",),
}
_RATE_CODES = {"AB1021"}
_TRANSIENT_CODES = {"AB1004", "AB2001"}
_SESSION_CODES = {"AG8001", "AG8002", "AG8003", "AB1010", "AB8050", "AB8051"}
_RATE_PHRASES = ("access rate", "too many requests", "rate limit")


class CredentialError(DataPipelineError):
    pass


class AuthenticationError(DataPipelineError):
    pass


class FetchError(DataPipelineError):
    pass


class DataQualityError(DataPipelineError):
    pass


class Interval(StrEnum):
    ONE_MINUTE = "ONE_MINUTE"
    FIVE_MINUTE = "FIVE_MINUTE"
    FIFTEEN_MINUTE = "FIFTEEN_MINUTE"

    @property
    def length(self) -> timedelta:
        minutes = {"ONE_MINUTE": 1, "FIVE_MINUTE": 5, "FIFTEEN_MINUTE": 15}
        return timedelta(minutes=minutes[self.value])

    @property
    def max_days(self) -> int:
        return {"ONE_MINUTE": 25, "FIVE_MINUTE": 60, "FIFTEEN_MINUTE": 120}[self.value]


class SmartClient(Protocol):
    def generateSession(self, clientCode: str, password: str, totp: str) -> Any: ...
    def getCandleData(self, historicDataParams: dict[str, str]) -> Any: ...


@dataclass(frozen=True, slots=True)
class Credentials:
    api_key: str = field(repr=False)
    client_id: str = field(repr=False)
    mpin: str = field(repr=False)
    totp_secret: str = field(repr=False)


def load_credentials(env_path: Path = PROJECT_ROOT / ".env") -> Credentials:
    if not env_path.is_file():
        raise CredentialError(".env file not found")
    env = dotenv_values(env_path, interpolate=False)
    found: dict[str, str] = {}
    for name, suffixes in _FIELDS.items():
        values = {
            value.strip()
            for prefix in _PREFIXES
            for suffix in suffixes
            if (value := env.get(prefix + suffix)) and value.strip()
        }
        if len(values) != 1:
            problem = "missing" if not values else "ambiguous"
            raise CredentialError(f"{problem} .env value: expected {_PREFIXES[0]}{suffixes[0]}")
        found[name] = values.pop()
    return Credentials(**found)


def _silence_sdk(module: Any) -> None:
    """Stop the SDK writing credentials and tokens to stderr or logs/<date>/app.log."""
    silent = logging.getLogger("aura.smartapi.silent")
    silent.handlers = [logging.NullHandler()]
    silent.propagate = False
    silent.disabled = True
    module.logger = silent
    module.log = silent
    module.logzero = SimpleNamespace(logfile=lambda *_a, **_k: None)
    module.os = SimpleNamespace(path=os.path, makedirs=lambda *_a, **_k: None)


def _no_ip_lookup(*_args: object, **_kwargs: object) -> Any:
    raise requests.ConnectionError("skipped")


def create_client(api_key: str) -> SmartClient:
    # Importing the SDK performs an un-timed IP lookup whose result it discards; skip it.
    original = requests.get
    requests.get = _no_ip_lookup
    logging.disable(logging.CRITICAL)
    try:
        module: Any = importlib.import_module("SmartApi.smartConnect")
    finally:
        logging.disable(logging.NOTSET)
        requests.get = original
    _silence_sdk(module)
    client: SmartClient = module.SmartConnect(api_key=api_key, timeout=30)
    return client


def split_chunks(
    start: datetime, end: datetime, interval: Interval
) -> Iterator[tuple[datetime, datetime]]:
    """Disjoint inclusive minute ranges covering [start, end], each within the API limit."""
    cursor, last = (to_ist(t).replace(second=0, microsecond=0) for t in (start, end))
    if cursor > last:
        raise ValueError("start must not be after end")
    while cursor <= last:
        stop = min(last, cursor + timedelta(days=interval.max_days, minutes=-1))
        yield cursor, stop
        cursor = stop + timedelta(minutes=1)


def _parse_timestamp(value: object) -> datetime:
    parsed = datetime.fromisoformat(str(value))
    if parsed.utcoffset() is None:
        raise ValueError("naive timestamp")
    return parsed.astimezone(IST)


def _number(value: Any) -> float:
    return float("nan") if value is None else float(value)


def parse_candles(rows: Sequence[Sequence[Any]]) -> pd.DataFrame:
    """Raw API rows -> sorted, de-duplicated but unvalidated frame with IST timestamps."""
    try:
        if any(len(row) != len(COLUMNS) for row in rows):
            raise ValueError("wrong candle width")
        stamps = [_parse_timestamp(row[0]) for row in rows]
        prices = {
            name: np.array([_number(row[i]) for row in rows], dtype=np.float64)
            for i, name in enumerate(PRICE_COLUMNS, start=1)
        }
        volumes = np.array([_number(row[5]) for row in rows], dtype=np.float64)
        finite = volumes[np.isfinite(volumes)]
        if (finite != np.floor(finite)).any() or (np.abs(finite) >= 2.0**53).any():
            raise ValueError("non-integral volume")
    except (TypeError, ValueError, OverflowError):
        raise DataQualityError("malformed candle row") from None
    frame = pd.DataFrame(
        {
            "timestamp": pd.DatetimeIndex(
                np.array(
                    [int(s.timestamp()) for s in stamps], dtype="datetime64[s]"
                ).astype("datetime64[ns]"),
                tz="UTC",
            ).tz_convert("Asia/Kolkata"),
            **prices,
            "volume": volumes,
        }
    )
    return frame.drop_duplicates().sort_values("timestamp", kind="stable", ignore_index=True)


def sanitize_candles(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Drop unusable bars, repair inconsistent wicks, then validate strictly.

    Every change is logged; more than 0.5% dropped + repaired bars fails closed.
    """
    values = frame[[*PRICE_COLUMNS, "volume"]].to_numpy(dtype=np.float64)
    prices, volume = values[:, :4], values[:, 4]
    drop = ~np.isfinite(values).all(axis=1) | (prices <= 0).any(axis=1) | (volume < 0)
    o, h, low, c = prices.T
    repair = ~drop & ((h < low) | (h < np.maximum(o, c)) | (low > np.minimum(o, c)))
    for i in np.flatnonzero(drop | repair):
        _LOG.warning(
            "%s %s bar at %s: raw O=%s H=%s L=%s C=%s V=%s",
            "dropped" if drop[i] else "repaired",
            symbol,
            frame["timestamp"].iloc[i].isoformat(),
            *values[i].tolist(),
        )
    changed = int((drop | repair).sum())
    if changed * 1000 > len(frame) * MAX_BAD_PER_MILLE:
        raise DataQualityError(
            f"{symbol}: {changed} of {len(frame)} candles invalid, above the 0.5% limit"
        )
    clean = frame.copy()
    clean.loc[repair, "high"] = prices[repair].max(axis=1)
    clean.loc[repair, "low"] = prices[repair].min(axis=1)
    clean = clean[~drop].reset_index(drop=True).astype({"volume": np.int64})
    validate_candles(clean)
    return clean


def clean_candles(rows: Sequence[Sequence[Any]], symbol: str) -> pd.DataFrame:
    return sanitize_candles(parse_candles(rows), symbol)


def validate_candles(frame: pd.DataFrame) -> None:
    if list(frame.columns) != COLUMNS:
        raise DataQualityError("unexpected candle columns")
    if str(getattr(frame["timestamp"].dtype, "tz", None)) != "Asia/Kolkata":
        raise DataQualityError("timestamps are not Asia/Kolkata")
    stamps = frame["timestamp"]
    if stamps.isna().any() or not (stamps.is_monotonic_increasing and stamps.is_unique):
        raise DataQualityError("timestamps are not strictly increasing")
    o, h, low, c = (frame[name].to_numpy(dtype=np.float64) for name in PRICE_COLUMNS)
    volume = frame["volume"].to_numpy(dtype=np.float64)
    bad = ~(
        np.isfinite(o) & np.isfinite(h) & np.isfinite(low) & np.isfinite(c)
        & (low > 0) & (low <= o) & (low <= c) & (o <= h) & (c <= h) & (volume >= 0)
    )
    if bad.any():
        first = stamps[bad].iloc[0].isoformat()
        raise DataQualityError(f"{int(bad.sum())} invalid OHLCV candles, first at {first}")


class _Outcome(StrEnum):
    RETRY = "retry"
    SESSION = "session"
    FATAL = "fatal"


def _classify(code: str, message: str) -> _Outcome:
    if code in _SESSION_CODES:
        return _Outcome.SESSION
    if code in _RATE_CODES | _TRANSIENT_CODES:
        return _Outcome.RETRY
    if any(phrase in message.lower() for phrase in _RATE_PHRASES):
        return _Outcome.RETRY
    return _Outcome.FATAL


class SmartApiFetcher:
    def __init__(
        self,
        credentials: Credentials,
        client: SmartClient | None = None,
        *,
        sleep: Sleep = time.sleep,
        monotonic: Any = time.monotonic,
        uniform: Uniform = random.uniform,
        clock: Clock = ist_now,
    ) -> None:
        self._credentials = credentials
        self._client = client
        self._sleep = sleep
        self._monotonic = monotonic
        self._uniform = uniform
        self._clock = clock
        self._session_date: date | None = None
        self._last_request: float | None = None

    def authenticate(self) -> None:
        """One login attempt only: retrying a bad MPIN/TOTP could lock the account."""
        self._session_date = None
        if self._client is None:
            self._client = create_client(self._credentials.api_key)
        creds, started = self._credentials, to_ist(self._clock()).date()
        try:
            totp = pyotp.TOTP(creds.totp_secret).now()
        except Exception:
            raise AuthenticationError("invalid TOTP secret in .env") from None
        try:
            self._pace()
            reply = self._client.generateSession(creds.client_id, creds.mpin, totp)
        except Exception as exc:
            raise AuthenticationError(f"login failed ({type(exc).__name__})") from None
        data = reply.get("data") if isinstance(reply, dict) else None
        if not isinstance(data, dict) or reply.get("status") is not True:
            raise AuthenticationError("login rejected by SmartAPI")
        if not data.get("jwtToken"):
            raise AuthenticationError("login returned no session")
        if str(data.get("clientcode", "")).upper() != creds.client_id.upper():
            raise AuthenticationError("session does not belong to the configured client")
        self._session_date = started
        if not self.session_valid():
            raise AuthenticationError("IST date rolled over during login")

    def session_valid(self) -> bool:
        return self._session_date == to_ist(self._clock()).date()

    def _pace(self) -> None:
        if self._last_request is not None:
            wait = PACING_SECONDS - (self._monotonic() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._monotonic()

    def _request(self, params: Mapping[str, str]) -> list[Sequence[Any]]:
        relogin_used = False
        attempt = 0
        while True:
            if not self.session_valid():
                self.authenticate()
            assert self._client is not None
            self._pace()
            code = ""
            try:
                reply = self._client.getCandleData(dict(params))
            except requests.RequestException as exc:
                outcome, code = _Outcome.RETRY, type(exc).__name__
            except Exception as exc:
                code = type(exc).__name__
                if code == "DataException":  # non-JSON body: rate-limit page or gateway error
                    outcome = _Outcome.RETRY
                elif code == "TokenException":
                    outcome = _Outcome.SESSION
                else:
                    outcome = _classify("", str(exc))
            else:
                if not isinstance(reply, dict):
                    raise FetchError("malformed candle response")
                if reply.get("status") is True:
                    data = reply.get("data")
                    if data is None:
                        return []
                    if not isinstance(data, list):
                        raise FetchError("malformed candle response")
                    return data
                code = str(reply.get("errorcode") or reply.get("errorCode") or "")
                outcome = _classify(code, str(reply.get("message", "")))
                code = code if code.isalnum() else "unknown"

            if outcome is _Outcome.SESSION and not relogin_used:
                relogin_used = True
                self._session_date = None
                continue
            attempt += 1
            if outcome is not _Outcome.RETRY or attempt >= MAX_ATTEMPTS:
                raise FetchError(f"candle request failed ({code}) after {attempt} attempt(s)")
            self._sleep(backoff_delay(attempt - 1, BACKOFF_BASE, BACKOFF_CAP, self._uniform))

    def fetch(
        self, instrument: Instrument, interval: Interval, start: datetime, end: datetime
    ) -> pd.DataFrame:
        """Completed candles in [start, end]; the still-forming candle is excluded."""
        rows: list[Sequence[Any]] = []
        for lo, hi in split_chunks(start, end, interval):
            rows += self._request(
                {
                    "exchange": instrument.exchange.value,
                    "symboltoken": instrument.token,
                    "interval": interval.value,
                    "fromdate": lo.strftime("%Y-%m-%d %H:%M"),
                    "todate": hi.strftime("%Y-%m-%d %H:%M"),
                }
            )
        frame = parse_candles(rows)
        first = pd.Timestamp(to_ist(start).replace(second=0, microsecond=0))
        done = min(to_ist(end), to_ist(self._clock()))
        keep = (frame["timestamp"] >= first) & (
            frame["timestamp"] + pd.Timedelta(interval.length) <= pd.Timestamp(done)
        )
        return sanitize_candles(frame[keep].reset_index(drop=True), instrument.symbol)


def save_raw(
    frame: pd.DataFrame, instrument: Instrument, interval: Interval, data_dir: Path = DATA_DIR
) -> Path:
    validate_candles(frame)
    if frame.empty:
        raise DataQualityError(f"no candles for {instrument.symbol}")
    raw = data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / f"{instrument.exchange.value}_{instrument.symbol}_{interval.value}.parquet"
    part = path.with_suffix(".parquet.part")
    frame.to_parquet(part, engine="pyarrow", index=False)
    os.replace(part, path)
    return path
