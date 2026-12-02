from __future__ import annotations

import json
import logging
import os
import shutil
import socket
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import requests

import scripts.download_indian_data as cli
import src.data.smartapi_fetcher as sf
from src.data.common import backoff_delay
from src.data.scrip_master import (
    SCRIP_MASTER_URLS,
    Instrument,
    ScripMasterError,
    download_scrip_master,
    load_scrip_master,
    resolve_mcx_front_month,
    resolve_nse_equity,
    resolve_universe,
)
from src.data.vault import (
    VaultError,
    VaultSealedError,
    seal_vault,
    segment_cutoff,
    sha256_file,
    split_frame,
    verify_dev,
    verify_vault,
)
from src.risk.market_config import Exchange
from src.risk.session_calendar import IST

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=IST)
SECRETS = ("API-K3Y", "CL13NT", "M9P1N9", "JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP", "JWT-T0KEN")
CREDS = sf.Credentials(*SECRETS[:4])
INST = Instrument(Exchange.MCX, "GOLDTEN", "GOLDTEN31DEC26FUT", "578629", date(2026, 12, 31))
FIVE = sf.Interval.FIVE_MINUTE


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(*_a: object, **_k: object) -> Any:
        raise AssertionError("live network call in tests")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


# --- scrip master ---------------------------------------------------------------------------


class Response:
    def __init__(self, status: int, body: bytes = b"") -> None:
        self.status_code, self.body = status, body

    def __enter__(self) -> Response:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def iter_content(self, chunk_size: int) -> Iterator[bytes]:
        assert chunk_size > 0
        for i in range(0, len(self.body), 7):
            yield self.body[i : i + 7]


class Http:
    def __init__(self, *outcomes: Response | Exception) -> None:
        self.outcomes, self.urls = list(outcomes), list[str]()

    def get(self, url: str, *, stream: bool, timeout: object) -> Response:
        assert stream and timeout
        self.urls.append(url)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def row(symbol: str, token: str = "1", **kw: str) -> dict[str, str]:
    base = {"symbol": symbol, "token": token, "name": symbol, "expiry": "",
            "exch_seg": "NSE", "instrumenttype": ""}
    return base | kw


def fut(name: str, expiry: str, token: str, **kw: str) -> dict[str, str]:
    extra = {"name": name, "expiry": expiry, "exch_seg": "MCX", "instrumenttype": "FUTCOM"}
    return row(f"{name}{expiry}FUT", token, **(extra | kw))


ROWS = [
    fut("GOLDTEN", "29JAN2027", "3"),
    fut("GOLDTEN", "31DEC2026", "2"),
    fut("GOLDTEN", "30NOV2026", "1"),
    fut("GOLDTEN", "03DEC2026", "9", instrumenttype="OPTFUT"),
    fut("GOLDTEN", "03DEC2026", "8", exch_seg="NCO"),
    fut("GOLDTENX", "03DEC2026", "7"),
    fut("GOLDTEN", "", "6"),
    row("RELIANCE-EQ", "2885"),
    row("RELIANCE-EQ", "500325", exch_seg="BSE"),
    row("RELIANCE-BL", "99"),
]
BODY = json.dumps(ROWS).encode()


def fetch_master(path: Path, http: Http, sleeps: list[float] | None = None) -> Path:
    log: list[float] = [] if sleeps is None else sleeps
    return download_scrip_master(path, session=http, sleep=log.append,
                                 uniform=lambda a, b: 0.0, clock=lambda: NOW)


def test_master_retries_with_exponential_backoff(tmp_path: Path) -> None:
    sleeps: list[float] = []
    http = Http(requests.ConnectionError(), Response(503), Response(429), Response(200, BODY))
    path = fetch_master(tmp_path, http, sleeps)
    assert path == tmp_path / "scrip_master_2026-12-02.json"
    assert load_scrip_master(path) == ROWS
    assert sleeps == [1.0, 2.0, 4.0]
    assert set(http.urls) == {SCRIP_MASTER_URLS[0]}
    assert list(tmp_path.iterdir()) == [path]


def test_master_truncated_body_is_retried(tmp_path: Path) -> None:
    http = Http(Response(200, BODY[:-5]), Response(200, b"[]"), Response(200, BODY))
    assert load_scrip_master(fetch_master(tmp_path, http)) == ROWS


def test_master_falls_back_to_second_host(tmp_path: Path) -> None:
    http = Http(Response(404), Response(200, BODY))
    fetch_master(tmp_path, http)
    assert http.urls == list(SCRIP_MASTER_URLS)


def test_master_exhaustion_leaves_no_cache(tmp_path: Path) -> None:
    http = Http(*[Response(500)] * 8)
    with pytest.raises(ScripMasterError):
        fetch_master(tmp_path, http)
    assert len(http.urls) == 8
    assert list(tmp_path.iterdir()) == []


def test_master_daily_cache_and_corrupt_cache(tmp_path: Path) -> None:
    path = fetch_master(tmp_path, Http(Response(200, BODY)))
    assert fetch_master(tmp_path, Http()) == path  # no request made
    path.write_text("{")
    with pytest.raises(ScripMasterError):
        load_scrip_master(path)
    fetch_master(tmp_path, Http(Response(200, BODY)))
    assert load_scrip_master(path) == ROWS


@pytest.mark.parametrize(
    ("today", "token"),
    [(date(2026, 11, 24), "1"), (date(2026, 11, 25), "2"), (date(2026, 11, 30), "2"),
     (date(2026, 12, 25), "2"), (date(2026, 12, 26), "3"), (date(2027, 1, 1), "3")],
)
def test_mcx_front_month(today: date, token: str) -> None:
    found = resolve_mcx_front_month(ROWS, "GOLDTEN", today)
    assert (found.exchange, found.token) == (Exchange.MCX, token)


def test_goldm_rolls_past_imminent_expiry() -> None:
    rows = [fut("GOLDM", "04DEC2026", "1"), fut("GOLDM", "05FEB2027", "3"),
            fut("GOLDM", "05JAN2027", "2")]
    found = resolve_mcx_front_month(rows, "GOLDM", NOW.date())
    assert (found.token, found.expiry) == ("2", date(2027, 1, 5))
    with pytest.raises(ScripMasterError, match="no active"):
        resolve_mcx_front_month(rows[:1], "GOLDM", NOW.date())


def test_mcx_errors() -> None:
    with pytest.raises(ScripMasterError, match="no active"):
        resolve_mcx_front_month(ROWS, "GOLDTEN", date(2028, 1, 1))
    with pytest.raises(ScripMasterError, match="found 2"):
        resolve_mcx_front_month([*ROWS, ROWS[1]], "GOLDTEN", date(2026, 12, 2))
    with pytest.raises(ScripMasterError, match="malformed"):
        resolve_mcx_front_month([fut("X", "31DEC2026", "../1")], "X", date(2026, 12, 2))


def test_nse_resolution_and_universe() -> None:
    assert resolve_nse_equity(ROWS, "RELIANCE-EQ").token == "2885"
    with pytest.raises(ScripMasterError):
        resolve_nse_equity(ROWS, "SBIN-EQ")
    found = resolve_universe(ROWS, date(2026, 12, 2), ["GOLDTEN"], ["RELIANCE-EQ"])
    assert [i.token for i in found] == ["2", "2885"]


# --- chunks, backoff, candles ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("interval", "days"), [("ONE_MINUTE", 25), ("FIVE_MINUTE", 60), ("FIFTEEN_MINUTE", 120)]
)
def test_chunks_cover_range_without_gap_or_overlap(interval: str, days: int) -> None:
    start = NOW - timedelta(days=days * 2 + 3)
    chunks = list(sf.split_chunks(start, NOW, sf.Interval(interval)))
    assert len(chunks) == 3
    assert (chunks[0][0], chunks[-1][1]) == (start, NOW)
    assert all(hi - lo < timedelta(days=days) for lo, hi in chunks)
    for (_, hi), (lo, _) in pairwise(chunks):
        assert lo - hi == timedelta(minutes=1)


def test_chunk_edges() -> None:
    assert list(sf.split_chunks(NOW, NOW, FIVE)) == [(NOW, NOW)]
    with pytest.raises(ValueError, match="after"):
        list(sf.split_chunks(NOW, NOW - timedelta(days=1), FIVE))
    with pytest.raises(ValueError, match="timezone-aware"):
        list(sf.split_chunks(NOW.replace(tzinfo=None), NOW, FIVE))


def test_backoff_jitter_is_bounded_and_capped() -> None:
    def low(a: float, b: float) -> float:
        return a

    def high(a: float, b: float) -> float:
        return b

    assert [backoff_delay(i, 2, 60, low) for i in range(6)] == [2, 4, 8, 16, 32, 60]
    assert [backoff_delay(i, 2, 60, high) for i in range(6)] == [3, 6, 12, 24, 48, 60]


def candle(ts: str, o: float = 10, h: float = 12, low: float = 9, c: float = 11,
           v: float = 5) -> list[Any]:
    return [ts, o, h, low, c, v]


T1, T2 = "2026-12-01T09:00:00+05:30", "2026-12-01T09:05:00+05:30"


def test_clean_sorts_dedupes_and_localises() -> None:
    utc_t2 = "2026-12-01T03:35:00+00:00"
    frame = sf.clean_candles([candle(T2), candle(T1), candle(utc_t2)], "X")
    assert [t.isoformat() for t in frame["timestamp"]] == [T1, T2]
    assert str(frame["timestamp"].dtype.tz) == "Asia/Kolkata"
    assert frame["volume"].dtype == "int64"
    assert sf.clean_candles([], "X").empty


@pytest.mark.parametrize(
    "bad",
    [candle(T1, low=10.5), candle(T1, h=10.5), candle(T1, o=13), candle(T1, c=8),
     candle(T1, v=-1), candle(T1, v=1.5), candle(T1, o=float("nan")),
     candle(T1, h=float("inf")), candle("2026-12-01T09:00:00"), candle("junk"), [T1, 1]],
)
def test_bad_candles_rejected(bad: list[Any]) -> None:
    with pytest.raises(sf.DataQualityError):
        sf.clean_candles([candle(T2), bad], "X")


def test_conflicting_duplicate_and_non_monotonic_rejected() -> None:
    with pytest.raises(sf.DataQualityError, match="strictly increasing"):
        sf.clean_candles([candle(T1), candle(T1, c=10)], "X")
    frame = sf.clean_candles([candle(T1), candle(T2)], "X")
    with pytest.raises(sf.DataQualityError, match="strictly increasing"):
        sf.validate_candles(frame.iloc[::-1])
    utc = frame.assign(timestamp=frame["timestamp"].dt.tz_convert("UTC"))
    with pytest.raises(sf.DataQualityError, match="Asia/Kolkata"):
        sf.validate_candles(utc)


def series(*bad: list[Any], n: int = 1000) -> list[list[Any]]:
    """``n`` candles, the first of them replaced by ``bad`` (re-stamped in order)."""
    first = datetime(2026, 11, 20, 9, 0, tzinfo=IST)
    rows = [candle((first + timedelta(minutes=5 * i)).isoformat()) for i in range(n)]
    for i, replacement in enumerate(bad):
        rows[i] = [rows[i][0], *replacement[1:]]
    return rows


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize(
    "bad",
    [candle(T1, o=0), candle(T1, h=0), candle(T1, low=0), candle(T1, c=0), candle(T1, c=-1),
     candle(T1, v=-1), candle(T1, o=NAN), candle(T1, h=INF), candle(T1, v=NAN),
     candle(T1, v=INF), [T1, None, 12, 9, 11, 5], [T1, 10, 12, 9, 11, None]],
)
def test_unusable_bar_is_dropped_and_logged(
    bad: list[Any], caplog: pytest.LogCaptureFixture
) -> None:
    rows = series(bad)
    frame = sf.clean_candles(rows, "SYM")
    assert len(frame) == 999
    assert frame["timestamp"].iloc[0].isoformat() == rows[1][0]
    assert frame["volume"].dtype == "int64"
    assert len(caplog.records) == 1
    assert f"dropped SYM bar at {rows[0][0]}: raw O=" in caplog.text


@pytest.mark.parametrize(
    ("bad", "high", "low"),
    [(candle(T1, h=9, low=12), 12, 9), (candle(T1, h=10.5), 11, 9),
     (candle(T1, low=10.5), 12, 10), (candle(T1, o=13), 13, 9), (candle(T1, c=8), 12, 8)],
)
def test_inconsistent_wick_is_repaired_and_logged(
    bad: list[Any], high: float, low: float, caplog: pytest.LogCaptureFixture
) -> None:
    rows = series(bad)
    frame = sf.clean_candles(rows, "SYM")
    assert len(frame) == 1000
    assert frame.iloc[0][["open", "high", "low", "close"]].tolist() == [bad[1], high, low, bad[4]]
    o, h, lo, c, v = (float(x) for x in bad[1:])
    assert caplog.messages == [
        f"repaired SYM bar at {rows[0][0]}: raw O={o} H={h} L={lo} C={c} V={v}"
    ]


def test_bad_bar_limit_counts_dropped_plus_repaired() -> None:
    drop, fix = candle(T1, o=0), candle(T1, h=9, low=12)
    assert len(sf.clean_candles(series(drop, drop, fix, fix, fix), "SYM")) == 998  # exactly 0.5%
    with pytest.raises(sf.DataQualityError, match=r"SYM: 6 of 1000 .* 0.5%"):
        sf.clean_candles(series(drop, drop, drop, fix, fix, fix), "SYM")


# --- credentials, session, requests ---------------------------------------------------------


def test_credentials_only_from_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / "env"
    monkeypatch.setenv("SMARTAPI_MPIN", "from-environment")
    with pytest.raises(sf.CredentialError, match="not found"):
        sf.load_credentials(env)
    text = "SMARTAPI_API_KEY=API-K3Y\nANGEL_CLIENT_CODE=CL13NT\nANGEL_TOTP_SECRET=T\n"
    env.write_text(text)
    with pytest.raises(sf.CredentialError, match=r"missing .*MPIN"):
        sf.load_credentials(env)
    env.write_text(text + "ANGEL_MPIN=1\nSMARTAPI_MPIN=2\n")
    with pytest.raises(sf.CredentialError, match="ambiguous"):
        sf.load_credentials(env)
    env.write_text(text + "ANGEL_MPIN=1111\n")
    creds = sf.load_credentials(env)
    assert (creds.client_id, creds.mpin) == ("CL13NT", "1111")
    assert repr(creds) == "Credentials()"


def login_reply(**kw: Any) -> dict[str, Any]:
    return {"status": True, "data": {"clientcode": "cl13nt", "jwtToken": SECRETS[4]} | kw}


class Client:
    def __init__(self, *replies: Any, login: Any = None) -> None:
        self.replies = list(replies)
        self.login = login_reply() if login is None else login
        self.logins, self.params = list[tuple[str, str, str]](), list[dict[str, str]]()

    def generateSession(self, clientCode: str, password: str, totp: str) -> Any:
        self.logins.append((clientCode, password, totp))
        if isinstance(self.login, Exception):
            raise self.login
        return self.login

    def getCandleData(self, historicDataParams: dict[str, str]) -> Any:
        self.params.append(historicDataParams)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class Time:
    def __init__(self) -> None:
        self.now, self.sleeps, self.wall = 0.0, list[float](), NOW

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make(client: Client) -> tuple[sf.SmartApiFetcher, Time]:
    t = Time()
    fetcher = sf.SmartApiFetcher(CREDS, client, sleep=t.sleep, monotonic=lambda: t.now,
                                 uniform=lambda a, b: 0.0, clock=lambda: t.wall)
    return fetcher, t


def ok(*rows: list[Any]) -> dict[str, Any]:
    return {"status": True, "data": list(rows)}


def err(code: str, message: str = "") -> dict[str, Any]:
    return {"status": False, "errorcode": code, "message": message, "data": None}


def one_day(fetcher: sf.SmartApiFetcher) -> pd.DataFrame:
    return fetcher.fetch(INST, FIVE, NOW - timedelta(days=2), NOW)


def test_authentication_binds_to_ist_date() -> None:
    client = Client()
    fetcher, t = make(client)
    assert not fetcher.session_valid()
    fetcher.authenticate()
    assert fetcher.session_valid()
    client_id, mpin, totp = client.logins[0]
    assert (client_id, mpin) == ("CL13NT", "M9P1N9")
    assert len(totp) == 6 and totp.isdigit()
    t.wall = NOW.replace(hour=23, minute=59)
    assert fetcher.session_valid()
    t.wall += timedelta(minutes=1)
    assert not fetcher.session_valid()
    client.replies = [ok(candle(T1))]
    one_day(fetcher)
    assert len(client.logins) == 2


@pytest.mark.parametrize(
    "login",
    [requests.ConnectionError("JWT-T0KEN M9P1N9"), {"status": False, "message": "M9P1N9"},
     {"status": True, "data": None}, login_reply(clientcode="OTHER"), login_reply(jwtToken=""),
     "junk"],
)
def test_login_failure_is_single_attempt_and_leaks_nothing(login: Any) -> None:
    client = Client(login=login)
    fetcher, _ = make(client)
    with pytest.raises(sf.AuthenticationError) as info:
        one_day(fetcher)
    assert not any(secret in str(info.value) for secret in SECRETS)
    assert len(client.logins) == 1
    assert client.params == []
    assert not fetcher.session_valid()


def test_fetch_paces_chunks_and_drops_forming_candle() -> None:
    forming = candle("2026-12-02T11:56:00+05:30")
    done = candle("2026-12-02T11:55:00+05:30")
    early = candle("2020-01-01T09:00:00+05:30")
    client = Client(ok(early, candle(T1)), ok(candle(T2)), {"status": True, "data": None},
                    ok(done, forming))
    fetcher, t = make(client)
    frame = fetcher.fetch(INST, FIVE, NOW - timedelta(days=200), NOW)
    assert [x.isoformat() for x in frame["timestamp"]] == [T1, T2, done[0]]
    assert t.sleeps == [1.25] * 4  # login + 4 chunks
    assert client.params[0] == {
        "exchange": "MCX", "symboltoken": "578629", "interval": "FIVE_MINUTE",
        "fromdate": "2026-05-16 12:00", "todate": "2026-07-15 11:59",
    }
    assert client.params[1]["fromdate"] == "2026-07-15 12:00"


class DataException(Exception):
    pass


@pytest.mark.parametrize(
    "failure",
    [err("AB1021"), err("", "Access denied because of exceeding access rate"),
     err("AB1004", "Something Went Wrong"), requests.Timeout(), DataException("x"),
     Exception("Too many requests")],
)
def test_transient_failures_back_off(failure: Any) -> None:
    client = Client(failure, failure, ok(candle(T1)))
    fetcher, t = make(client)
    assert len(one_day(fetcher)) == 1
    assert t.sleeps == [1.25, 2.0, 4.0]


def test_rate_limit_gives_up_after_bounded_attempts() -> None:
    client = Client(*[err("AB1021")] * 20)
    fetcher, t = make(client)
    with pytest.raises(sf.FetchError, match="AB1021"):
        one_day(fetcher)
    assert len(client.params) == sf.MAX_ATTEMPTS
    assert t.sleeps[1:] == [2.0, 4.0, 8.0, 16.0, 32.0]


@pytest.mark.parametrize(
    "reply", [err("AB9999", "JWT-T0KEN"), ValueError("JWT-T0KEN"), "JWT-T0KEN",
              {"status": True, "data": "JWT-T0KEN"}, {"status": False, "errorcode": "JWT-T0KEN"}]
)
def test_fatal_failures_do_not_retry_or_leak(reply: Any) -> None:
    client = Client(reply)
    fetcher, _ = make(client)
    with pytest.raises(sf.FetchError) as info:
        one_day(fetcher)
    assert "JWT-T0KEN" not in str(info.value)
    assert len(client.params) == 1


def test_expired_session_relogs_in_once() -> None:
    expired = {"success": False, "errorCode": "AG8002", "message": "Token Expired"}
    client = Client(expired, ok(candle(T1)))
    fetcher, _ = make(client)
    assert len(one_day(fetcher)) == 1
    assert len(client.logins) == 2
    client = Client(expired, expired)
    fetcher, _ = make(client)
    with pytest.raises(sf.FetchError):
        one_day(fetcher)
    assert len(client.logins) == 2


def test_sdk_loggers_are_silenced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    module = SimpleNamespace(logger=logging.getLogger("leaky"), log=logging.getLogger("leaky"))

    def sdk(api_key: str, timeout: int) -> Any:
        module.os.makedirs(module.os.path.join("logs", "x"), exist_ok=True)
        module.logzero.logfile("logs/x/app.log", loglevel=logging.ERROR)
        module.logger.error("Headers: %s", api_key)
        module.log.debug(api_key)
        return Client()

    def fake_import(_name: str) -> Any:
        with pytest.raises(requests.ConnectionError):
            requests.get("https://api.ipify.org")
        return module

    module.SmartConnect = sdk
    original = requests.get
    monkeypatch.setattr("importlib.import_module", fake_import)
    sf.create_client("API-K3Y")
    assert requests.get is original
    assert "API-K3Y" not in caplog.text
    assert "API-K3Y" not in "".join(capsys.readouterr())
    assert list(tmp_path.iterdir()) == []


# --- parquet + vault ------------------------------------------------------------------------


def frame_of(n: int, start: str = "2026-11-01T09:00:00+05:30", hours: int = 1) -> pd.DataFrame:
    first = datetime.fromisoformat(start)
    return sf.clean_candles(
        [candle((first + timedelta(hours=hours * i)).isoformat(), v=i) for i in range(n)], "X"
    )


def raw_file(root: Path, frame: pd.DataFrame | None = None, symbol: str = "") -> Path:
    inst = INST if not symbol else Instrument(Exchange.NSE, symbol, symbol, "1")
    return sf.save_raw(frame_of(240) if frame is None else frame, inst, FIVE, root)


def test_parquet_round_trip(tmp_path: Path) -> None:
    path = raw_file(tmp_path)
    assert path == tmp_path / "raw" / "MCX_GOLDTEN31DEC26FUT_FIVE_MINUTE.parquet"
    loaded = pd.read_parquet(path)
    sf.validate_candles(loaded)
    pd.testing.assert_frame_equal(loaded, frame_of(240))
    with pytest.raises(sf.DataQualityError, match="no candles"):
        sf.save_raw(frame_of(0), INST, FIVE, tmp_path)


UNEQUAL = {
    "LONG": frame_of(3000, "2026-08-01T09:15:00+05:30"),  # ends 2026-12-04
    "SHORT": frame_of(240, "2026-11-01T09:00:00+05:30"),  # ends 2026-11-11 08:00
    "SPARSE": frame_of(40, "2026-10-20T10:30:00+05:30", 24),  # ends 2026-11-28
}


def test_segment_cutoff_aligns_unequal_series(tmp_path: Path) -> None:
    raws = {s: raw_file(tmp_path, f, s) for s, f in UNEQUAL.items()}
    manifest = seal_vault(list(raws.values()), tmp_path, clock=lambda: NOW)
    payload = json.loads(manifest.read_text())
    # overlap 2026-11-01 09:00 -> 2026-11-11 08:00; 80% is 2026-11-09 08:12, floored to midnight
    assert payload["segment_cutoffs"] == {"NSE": "2026-11-09T00:00:00+05:30"}
    cutoff = pd.Timestamp(payload["segment_cutoffs"]["NSE"])
    dev_ends, oos_starts = [], []
    for symbol, raw in raws.items():
        dev = pd.read_parquet(tmp_path / "dev" / raw.name)
        oos = pd.read_parquet(tmp_path / "sealed_vault" / raw.name)
        dev_ends.append(dev["timestamp"].max())
        oos_starts.append(oos["timestamp"].min())
        pd.testing.assert_frame_equal(pd.concat([dev, oos], ignore_index=True), UNEQUAL[symbol])
        entry = payload["files"][raw.name]
        assert entry["sha256"] == sha256_file(tmp_path / "sealed_vault" / raw.name)
        assert (entry["rows"], entry["dev_rows"]) == (len(oos), len(dev))
    assert max(dev_ends) < cutoff <= min(oos_starts)


def test_nse_and_mcx_have_separate_synchronized_cutoffs(tmp_path: Path) -> None:
    # NSE overlap 2026-01-11 -> 2026-04-11; MCX overlap 2026-11-01 -> 2026-11-11. The segments
    # share no window at all, so any dependence of one cutoff on the other would raise.
    start = "T09:00:00+05:30"
    frames = {
        (Exchange.NSE, "INFY-EQ"): frame_of(101, "2026-01-01" + start, 24),
        (Exchange.NSE, "SBIN-EQ"): frame_of(101, "2026-01-11" + start, 24),
        (Exchange.MCX, "GOLDMFUT"): frame_of(21, "2026-10-22" + start, 24),
        (Exchange.MCX, "GOLDTENFUT"): frame_of(21, "2026-11-01" + start, 24),
    }
    raws = {
        key: sf.save_raw(frame, Instrument(key[0], key[1], key[1], "1"), FIVE, tmp_path)
        for key, frame in frames.items()
    }
    payload = json.loads(seal_vault(list(raws.values()), tmp_path).read_text())
    cutoffs = {
        "NSE": "2026-03-24T00:00:00+05:30",
        "MCX": "2026-11-09T00:00:00+05:30",
    }
    assert payload["segment_cutoffs"] == cutoffs
    for (exchange, _), raw in raws.items():
        cutoff = pd.Timestamp(cutoffs[exchange.value])
        dev = pd.read_parquet(tmp_path / "dev" / raw.name)
        oos = pd.read_parquet(tmp_path / "sealed_vault" / raw.name)
        # daily 09:00 candles: every instrument in a segment splits at the same boundary
        assert dev["timestamp"].max() == cutoff - timedelta(hours=15)
        assert oos["timestamp"].min() == cutoff + timedelta(hours=9)
        assert payload["files"][raw.name]["segment"] == exchange.value
    assert not (tmp_path / "raw").exists()


def test_unknown_segment_is_refused(tmp_path: Path) -> None:
    raw = raw_file(tmp_path)
    odd = raw.rename(raw.with_name("XYZ_A_FIVE_MINUTE.parquet"))
    with pytest.raises(VaultError, match="segment"):
        seal_vault([odd], tmp_path)
    assert odd.exists()


def test_candle_exactly_at_cutoff_is_sealed() -> None:
    frame = frame_of(240, "2026-11-01T00:00:00+05:30")
    cutoff = segment_cutoff([frame])
    dev, oos = split_frame(frame, cutoff)
    assert oos["timestamp"].iloc[0] == cutoff
    assert dev["timestamp"].iloc[-1] == cutoff - timedelta(hours=1)


@pytest.mark.parametrize(
    ("frames", "match"),
    [([], "no frames"), ([frame_of(0)], "no candles"),
     ([frame_of(48), frame_of(48, "2026-12-01T09:00:00+05:30")], "no common"),
     ([frame_of(5)], "too short")],
)
def test_segment_cutoff_rejects_unusable_windows(frames: list[pd.DataFrame], match: str) -> None:
    with pytest.raises(VaultError, match=match):
        segment_cutoff(frames)


def test_split_needs_candles_on_both_sides() -> None:
    frame = frame_of(5)
    for cutoff in ("2026-01-01T00:00:00+05:30", "2027-01-01T00:00:00+05:30"):
        with pytest.raises(VaultError, match="one side"):
            split_frame(frame, pd.Timestamp(cutoff))


def test_raw_is_deleted_after_sealing(tmp_path: Path) -> None:
    raw = raw_file(tmp_path)
    (tmp_path / "raw" / "leftover.parquet").write_bytes(b"older download")
    (tmp_path / "scrip_master.json").write_text("[]")
    seal_vault([raw], tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"dev", "sealed_vault", "scrip_master.json"}
    verify_vault(tmp_path)
    verify_dev(tmp_path)


@pytest.mark.parametrize("check", ["verify_vault", "verify_dev"])
def test_raw_survives_failed_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check: str
) -> None:
    raw = raw_file(tmp_path)

    def fail(_dir: Path) -> None:
        raise VaultError("bad")

    monkeypatch.setattr(f"src.data.vault.{check}", fail)
    with pytest.raises(VaultError, match="bad"):
        seal_vault([raw], tmp_path)
    assert raw.exists()


def test_failed_publish_rolls_back_dev_and_keeps_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = raw_file(tmp_path)
    real = os.replace

    def replace(src: Path, dst: Path) -> None:
        if dst.name == "sealed_vault":
            raise OSError
        real(src, dst)

    monkeypatch.setattr("src.data.vault.os.replace", replace)
    with pytest.raises(OSError):
        seal_vault([raw], tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"raw"}
    assert raw.exists()


def test_raw_delete_failure_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = raw_file(tmp_path)
    real = shutil.rmtree

    def rmtree(path: Path, ignore_errors: bool = False) -> None:
        if path.name == "raw":
            raise OSError
        real(path, ignore_errors=ignore_errors)

    monkeypatch.setattr("src.data.vault.shutil.rmtree", rmtree)
    with pytest.raises(VaultError, match="could not be deleted"):
        seal_vault([raw], tmp_path)


def test_stale_dev_and_outside_raw_are_refused(tmp_path: Path) -> None:
    raw = raw_file(tmp_path)
    (tmp_path / "dev").mkdir()
    stale = tmp_path / "dev" / "old.parquet"
    stale.write_bytes(b"")
    with pytest.raises(VaultError, match="not empty"):
        seal_vault([raw], tmp_path)
    stale.unlink()
    outside = raw.rename(tmp_path / "x.parquet")
    with pytest.raises(VaultError, match="inside data/raw"):
        seal_vault([outside], tmp_path)
    assert outside.exists()


def test_dev_tampering_is_detected(tmp_path: Path) -> None:
    raw = raw_file(tmp_path)
    seal_vault([raw], tmp_path)
    (tmp_path / "dev" / raw.name).write_bytes(b"x")
    with pytest.raises(VaultError, match="hash mismatch"):
        verify_dev(tmp_path)
    (tmp_path / "dev" / raw.name).unlink()
    with pytest.raises(VaultError, match="do not match"):
        verify_dev(tmp_path)


def test_vault_is_read_only_and_never_resealed(tmp_path: Path) -> None:
    raw = raw_file(tmp_path)
    seal_vault([raw], tmp_path)
    vault = tmp_path / "sealed_vault"
    before = {p.name: sha256_file(p) for p in vault.iterdir()}
    assert all(p.stat().st_mode & 0o777 == 0o444 for p in vault.iterdir())
    with pytest.raises(PermissionError):
        (vault / raw.name).open("ab")
    with pytest.raises(VaultSealedError):
        seal_vault([raw], tmp_path)
    assert {p.name: sha256_file(p) for p in vault.iterdir()} == before
    verify_vault(tmp_path)


@pytest.mark.parametrize("attack", ["flip", "writable", "extra", "missing", "manifest"])
def test_vault_tampering_is_detected(tmp_path: Path, attack: str) -> None:
    raw = raw_file(tmp_path)
    seal_vault([raw], tmp_path)
    vault = tmp_path / "sealed_vault"
    target = vault / raw.name
    if attack == "flip":
        target.chmod(0o644)
        data = bytearray(target.read_bytes())
        data[len(data) // 2] ^= 1
        target.write_bytes(bytes(data))
        target.chmod(0o444)
    elif attack == "writable":
        target.chmod(0o644)
    elif attack == "extra":
        (vault / "x.parquet").write_bytes(b"")
    elif attack == "missing":
        target.unlink()
    else:
        (vault / "manifest.json").unlink()
    with pytest.raises(VaultError):
        verify_vault(tmp_path)


def test_failed_seal_leaves_nothing_sealed(tmp_path: Path) -> None:
    good, short = raw_file(tmp_path), tmp_path / "raw" / "MCX_short.parquet"
    frame_of(4).to_parquet(short, index=False)
    with pytest.raises(VaultError, match="too short"):
        seal_vault([good, short], tmp_path)
    with pytest.raises(VaultError):
        seal_vault([], tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"raw"}


# --- CLI ------------------------------------------------------------------------------------


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Client:
    client = Client()
    nse = Instrument(Exchange.NSE, "RELIANCE-EQ", "RELIANCE-EQ", "2885")

    def save(frame: pd.DataFrame, inst: Instrument, interval: sf.Interval) -> Path:
        return sf.save_raw(frame, inst, interval, tmp_path)

    monkeypatch.setattr(cli, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cli, "ist_now", lambda: NOW)
    monkeypatch.setattr(cli, "load_credentials", lambda: CREDS)
    monkeypatch.setattr(cli, "SmartApiFetcher", lambda _c: make(client)[0])
    monkeypatch.setattr(cli, "_universe", lambda _m, _n: [INST, nse])
    monkeypatch.setattr(cli, "ensure_unsealed", lambda: None)
    monkeypatch.setattr(cli, "save_raw", save)
    monkeypatch.setattr(cli, "seal_vault", lambda paths: seal_vault(paths, tmp_path))
    return client


def test_cli_smoke_prints_counts_and_no_secrets(
    wired: Client, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wired.replies = [ok(candle(T1), candle(T2)), ok(candle(T1))]
    assert cli.main(["--smoke-test"]) == 0
    out = "".join(capsys.readouterr())
    assert "MCX:GOLDTEN31DEC26FUT rows=2 2026-12-01 09:00:00+05:30 -> 2026-12-01 09:05" in out
    assert "NSE:RELIANCE-EQ rows=1" in out
    assert not any(secret in out for secret in SECRETS)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "bad", [[candle(T1, o=0, h=0, low=0, c=0), candle(T1, h=9, low=12)],
            [candle(T1, low=0), candle(T1, c=NAN), candle(T1, h=10.5)]]
)
def test_cli_smoke_survives_bad_bars_on_second_symbol(
    wired: Client, bad: list[list[Any]], caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wired.replies = [ok(*series()), ok(*series(*bad))]
    assert cli.main(["--smoke-test"]) == 0
    out, err_text = capsys.readouterr()
    assert f"NSE:RELIANCE-EQ rows={1000 - (len(bad) - 1)} " in out
    assert "ERROR" not in err_text
    actions = [(m.split()[0], m.split()[1]) for m in caplog.messages]
    assert actions == [("dropped", "RELIANCE-EQ")] * (len(bad) - 1) + [
        ("repaired", "RELIANCE-EQ")
    ]


def test_cli_full_stores_sanitized_bars(wired: Client, tmp_path: Path) -> None:
    glitchy = ok(*series(candle(T1, o=0), candle(T1, h=9, low=12)))
    wired.replies = [glitchy, glitchy]
    assert cli.main(["--full", "--start", "2026-11-20"]) == 0
    for path in (tmp_path / "dev").iterdir():
        frame = pd.read_parquet(path)
        sf.validate_candles(frame)
        assert frame["high"].iloc[0] == 12


def test_cli_smoke_fails_closed_above_limit(
    wired: Client, capsys: pytest.CaptureFixture[str]
) -> None:
    wired.replies = [ok(*series(*[candle(T1, o=0)] * 6))]
    assert cli.main(["--smoke-test"]) == 1
    assert "6 of 1000 candles invalid" in capsys.readouterr().err


def test_cli_full_downloads_seals_and_removes_raw(
    wired: Client, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    days = [candle(f"2026-11-{d}T09:00:00+05:30") for d in range(25, 31)]
    wired.replies = [ok(*days), ok(*days[2:], candle(T1))]
    assert cli.main(["--full", "--start", "2026-11-25"]) == 0
    assert len(list((tmp_path / "dev").iterdir())) == 2
    verify_vault(tmp_path)
    verify_dev(tmp_path)
    assert not (tmp_path / "raw").exists()
    out = capsys.readouterr().out
    assert "MCX cutoff 2026-11-29T00:00:00+05:30" in out
    assert "NSE cutoff 2026-11-30T00:00:00+05:30" in out


def test_cli_errors_are_sanitised(
    wired: Client, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    wired.login = RuntimeError(SECRETS[2])
    assert cli.main(["--smoke-test"]) == 1

    def boom() -> Any:
        raise RuntimeError(SECRETS[0])

    monkeypatch.setattr(cli, "load_credentials", boom)
    assert cli.main(["--smoke-test"]) == 1
    out = "".join(capsys.readouterr())
    assert out.count("ERROR") == 2
    assert not any(secret in out for secret in SECRETS)
