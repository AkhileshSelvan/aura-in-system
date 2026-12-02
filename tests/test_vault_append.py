from __future__ import annotations

import json
import os
import socket
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import scripts.download_indian_data as cli
import src.data.smartapi_fetcher as sf
from src.data.scrip_master import (
    NSE_EQUITIES,
    NSE_EXPANSION_SYMBOLS,
    NSE_UNIVERSE,
    Instrument,
)
from src.data.vault import (
    LOCKED_NSE_CUTOFF,
    VaultError,
    append_vault,
    seal_vault,
    sha256_file,
    verified_manifest,
    verify_dev,
    verify_vault,
)
from src.risk.market_config import Exchange
from tests.test_data_pipeline import CREDS, FIVE, frame_of, raw_file

# NSE: 50 days from 2024-10-11, so 80% is exactly the midnight of the locked cutoff
NSE_START = "2024-10-11T00:00:00+05:30"
CUTOFF = pd.Timestamp(LOCKED_NSE_CUTOFF)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(*_a: object, **_k: object) -> Any:
        raise AssertionError("live network call in tests")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


@pytest.fixture
def sealed(tmp_path: Path) -> Path:
    nse = [raw_file(tmp_path, frame_of(1201, NSE_START), s) for s in NSE_EQUITIES]
    seal_vault([*nse, raw_file(tmp_path)], tmp_path)
    assert manifest_of(tmp_path)["segment_cutoffs"]["NSE"] == LOCKED_NSE_CUTOFF
    return tmp_path


def manifest_of(root: Path) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads((root / "sealed_vault" / "manifest.json").read_text())
    return payload


def snapshot(root: Path) -> dict[str, tuple[str, int, int, int]]:
    return {
        str(p.relative_to(root)): (
            sha256_file(p), p.stat().st_mode, p.stat().st_ino, p.stat().st_mtime_ns)
        for d in ("dev", "sealed_vault") for p in (root / d).iterdir()
    }


def new_raw(root: Path) -> list[Path]:
    # far longer than the sealed files: its own 80% point is in 2025, not at the locked cutoff
    return [raw_file(root, frame_of(2000, "2024-01-01T09:15:00+05:30", 12), "TCS-EQ"),
            raw_file(root, frame_of(1500, "2024-10-20T09:15:00+05:30"), "LT-EQ")]


def rewrite_manifest(root: Path, payload: dict[str, Any]) -> None:
    path = root / "sealed_vault" / "manifest.json"
    path.chmod(0o644)
    path.write_text(json.dumps(payload))
    path.chmod(0o444)


def test_universe_is_twenty_distinct_symbols() -> None:
    assert len(NSE_EXPANSION_SYMBOLS) == 15
    assert len(set(NSE_UNIVERSE)) == 20
    assert NSE_UNIVERSE[:5] == NSE_EQUITIES


def test_append_preserves_every_existing_file_and_entry(sealed: Path) -> None:
    before, old = snapshot(sealed), manifest_of(sealed)
    old_hash = sha256_file(sealed / "sealed_vault" / "manifest.json")
    append_vault(new_raw(sealed), sealed)
    after, new = snapshot(sealed), manifest_of(sealed)
    changed = {k for k in before if after[k] != before[k]}
    assert changed == {"sealed_vault/manifest.json"}
    added = {"NSE_LT-EQ_FIVE_MINUTE.parquet", "NSE_TCS-EQ_FIVE_MINUTE.parquet"}
    assert set(new["files"]) - set(old["files"]) == added
    assert {k: new["files"][k] for k in old["files"]} == old["files"]
    assert {k: v for k, v in new.items() if k not in ("files", "appends")} == {
        k: v for k, v in old.items() if k != "files"}
    record, = new["appends"]
    assert record["files"] == sorted(added)
    assert record["previous_manifest_sha256"] == old_hash
    assert all(p.stat().st_mode & 0o777 == 0o444 for p in (sealed / "sealed_vault").iterdir())
    verify_vault(sealed)
    verify_dev(sealed)


def test_append_uses_the_locked_cutoff_and_removes_raw(sealed: Path) -> None:
    raw = new_raw(sealed)
    frames = {p.name: pd.read_parquet(p) for p in raw}
    append_vault(raw, sealed)
    for name, frame in frames.items():
        dev = pd.read_parquet(sealed / "dev" / name)
        oos = pd.read_parquet(sealed / "sealed_vault" / name)
        assert dev["timestamp"].iloc[-1] < CUTOFF <= oos["timestamp"].iloc[0]
        pd.testing.assert_frame_equal(pd.concat([dev, oos], ignore_index=True), frame)
    assert manifest_of(sealed)["segment_cutoffs"]["NSE"] == "2024-11-20T00:00:00+05:30"
    assert {p.name for p in sealed.iterdir()} == {"dev", "sealed_vault"}


def test_second_append_keeps_history(sealed: Path) -> None:
    first, second = (frame_of(1500, "2024-10-20T09:15:00+05:30") for _ in range(2))
    append_vault([raw_file(sealed, first, "ITC-EQ")], sealed)
    append_vault([raw_file(sealed, second, "NTPC-EQ")], sealed)
    assert len(manifest_of(sealed)["appends"]) == 2


@pytest.mark.parametrize(
    "attack", ["flip", "writable", "extra", "missing", "dev", "shifted", "unlocked", "version"]
)
def test_append_fails_closed_on_tampering(sealed: Path, attack: str) -> None:
    raw = new_raw(sealed)
    target = sealed / "sealed_vault" / "NSE_SBIN-EQ_FIVE_MINUTE.parquet"
    payload = manifest_of(sealed)
    if attack == "flip":
        target.chmod(0o644)
        data = bytearray(target.read_bytes())
        data[len(data) // 2] ^= 1
        target.write_bytes(bytes(data))
        target.chmod(0o444)
    elif attack == "writable":
        target.chmod(0o644)
    elif attack == "extra":
        (target.parent / "x.parquet").write_bytes(b"")
    elif attack == "missing":
        target.unlink()
    elif attack == "dev":
        (sealed / "dev" / target.name).write_bytes(b"x")
    elif attack == "shifted":
        payload["segment_cutoffs"]["NSE"] = "2024-11-21T00:00:00+05:30"
        rewrite_manifest(sealed, payload)
    elif attack == "unlocked":
        payload["files"][target.name]["dev_end"] = "2024-11-25T15:25:00+05:30"
        rewrite_manifest(sealed, payload)
    else:
        payload["version"] = 2
        rewrite_manifest(sealed, payload)
    before = snapshot(sealed)
    with pytest.raises(VaultError):
        append_vault(raw, sealed)
    assert snapshot(sealed) == before
    assert all(p.exists() for p in raw)


def test_append_refuses_sealed_mcx_and_stray_files(sealed: Path) -> None:
    before = snapshot(sealed)
    frame = frame_of(1500, "2024-10-20T09:15:00+05:30")
    again = raw_file(sealed, frame, "SBIN-EQ")
    with pytest.raises(VaultError, match="already sealed"):
        append_vault([again], sealed)
    again.unlink()
    mcx = raw_file(sealed)
    with pytest.raises(VaultError, match="only NSE"):
        append_vault([mcx], sealed)
    good = raw_file(sealed, frame, "TCS-EQ")
    with pytest.raises(VaultError, match="not being appended"):
        append_vault([good], sealed)
    with pytest.raises(VaultError, match="non-empty"):
        append_vault([], sealed)
    mcx.unlink()
    raw_file(sealed, frame_of(5), "TCS-EQ")  # 2026 only: nothing before the cutoff
    with pytest.raises(VaultError, match="one side"):
        append_vault([good], sealed)
    assert snapshot(sealed) == before


def test_append_needs_a_sealed_vault(tmp_path: Path) -> None:
    raw = raw_file(tmp_path, frame_of(1500, "2024-10-20T09:15:00+05:30"), "TCS-EQ")
    with pytest.raises(VaultError):
        append_vault([raw], tmp_path)
    assert raw.exists()


@pytest.mark.parametrize("step", ["link", "replace", "readback"])
def test_failed_append_rolls_back(
    sealed: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    raw, before = new_raw(sealed), snapshot(sealed)
    real_link = os.link

    def link(src: Path, dst: Path) -> None:
        if dst.parent.name == "sealed_vault" and "TCS" in dst.name:
            raise OSError
        real_link(src, dst)

    def replace(_src: Path, _dst: Path) -> None:
        raise OSError

    real_read = pd.read_parquet

    def read(path: Path) -> Any:
        frame = real_read(path)
        return frame.iloc[1:] if path.parent.name == "sealed_vault" else frame

    if step == "link":
        monkeypatch.setattr("src.data.vault.os.link", link)
    elif step == "replace":
        monkeypatch.setattr("src.data.vault.os.replace", replace)
    else:
        monkeypatch.setattr("src.data.vault.pd.read_parquet", read)
    with pytest.raises((OSError, VaultError)):
        append_vault(raw, sealed)
    monkeypatch.undo()
    assert snapshot(sealed) == before
    assert all(p.exists() for p in raw)
    assert {p.name for p in sealed.iterdir()} == {"dev", "sealed_vault", "raw"}
    append_vault(raw, sealed)  # and it can simply be run again
    verified_manifest(sealed)


def test_raw_survives_failed_post_append_verification(
    sealed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, calls = new_raw(sealed), list[Path]()

    def fail_second(root: Path) -> None:
        calls.append(root)
        if len(calls) == 2:
            raise VaultError("bad")

    monkeypatch.setattr("src.data.vault.verify_dev", fail_second)
    with pytest.raises(VaultError, match="bad"):
        append_vault(raw, sealed)
    assert all(p.exists() for p in raw)


# --- CLI ------------------------------------------------------------------------------------


class Fetcher:
    def __init__(self) -> None:
        self.logins, self.fetched = 0, list[str]()

    def authenticate(self) -> None:
        self.logins += 1

    def fetch(
        self, instrument: Instrument, interval: sf.Interval, start: datetime, end: datetime
    ) -> pd.DataFrame:
        assert interval is FIVE and end - start > timedelta(days=3000)
        self.fetched.append(instrument.symbol)
        return frame_of(1500, "2024-10-20T09:15:00+05:30")


@pytest.fixture
def wired(sealed: Path, monkeypatch: pytest.MonkeyPatch) -> Fetcher:
    fetcher = Fetcher()

    def universe(mcx: Sequence[str], nse: Sequence[str]) -> list[Instrument]:
        assert not mcx
        return [Instrument(Exchange.NSE, s, s, "1") for s in nse]

    monkeypatch.setattr(cli, "DATA_DIR", sealed)
    monkeypatch.setattr(cli, "load_credentials", lambda: CREDS)
    monkeypatch.setattr(cli, "SmartApiFetcher", lambda _c: fetcher)
    monkeypatch.setattr(cli, "_universe", universe)
    return fetcher


def test_cli_downloads_only_missing_symbols_then_nothing(
    wired: Fetcher, sealed: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    append_vault([raw_file(sealed, frame_of(1500, "2024-10-20T09:15:00+05:30"), "ITC-EQ")], sealed)
    old = manifest_of(sealed)["files"]
    assert cli.main(["--append-nse"]) == 0
    assert wired.fetched == [s for s in NSE_EXPANSION_SYMBOLS if s != "ITC-EQ"]
    assert "NSE cutoff 2024-11-20T00:00:00+05:30 (locked); appended 14" in capsys.readouterr().out
    files = verified_manifest(sealed)["files"]
    assert len([n for n in files if n.startswith("NSE_")]) == 20
    assert {k: files[k] for k in old} == old
    assert not (sealed / "raw").exists()
    assert cli.main(["--append-nse"]) == 0
    assert wired.logins == 1
    assert "nothing to append" in capsys.readouterr().out


def test_cli_tampering_stops_before_credentials(
    wired: Fetcher, sealed: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom() -> Any:
        raise AssertionError("credentials read")

    monkeypatch.setattr(cli, "load_credentials", boom)
    target = sealed / "sealed_vault" / "NSE_SBIN-EQ_FIVE_MINUTE.parquet"
    target.chmod(0o644)
    target.write_bytes(b"x")
    target.chmod(0o444)
    assert cli.main(["--append-nse"]) == 1
    assert "hash mismatch" in capsys.readouterr().err
    assert wired.logins == 0


def test_cli_rejects_other_intervals_and_mixed_modes(wired: Fetcher) -> None:
    other = next(i for i in sf.Interval if i is not FIVE)
    for argv in (["--append-nse", "--interval", other.value], ["--append-nse", "--full"]):
        with pytest.raises(SystemExit):
            cli.main(argv)
    assert wired.logins == 0
