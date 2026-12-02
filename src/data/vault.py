"""One-shot per-segment dev / out-of-sample split with a hashed, read-only vault."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.common import DATA_DIR, Clock, DataPipelineError, ist_now
from src.data.smartapi_fetcher import validate_candles
from src.risk.market_config import Exchange

READ_ONLY = 0o444
MANIFEST = "manifest.json"


class VaultError(DataPipelineError):
    pass


class VaultSealedError(VaultError):
    pass


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def segment_of(name: str) -> Exchange:
    """Segment from a raw file name, ``<EXCHANGE>_<symbol>_<interval>.parquet``."""
    try:
        return Exchange(name.split("_", 1)[0])
    except ValueError:
        raise VaultError(f"cannot tell the segment of {name}") from None


def segment_cutoff(frames: Iterable[pd.DataFrame]) -> pd.Timestamp:
    """IST midnight at or before 80% of the window shared by one segment's instruments.

    Midnight keeps whole sessions, and so every candle's span, on one side of the cutoff.
    """
    spans = []
    for frame in frames:
        validate_candles(frame)
        if frame.empty:
            raise VaultError("cannot split a file with no candles")
        spans.append((frame["timestamp"].iloc[0], frame["timestamp"].iloc[-1]))
    if not spans:
        raise VaultError("no frames to split")
    start, end = max(s for s, _ in spans), min(e for _, e in spans)
    if start >= end:
        raise VaultError("instruments share no common time window")
    cutoff: pd.Timestamp = (start + (end - start) * 4 / 5).normalize()
    if cutoff <= start:
        raise VaultError("common time window is too short for a midnight cutoff")
    return cutoff


def split_frame(frame: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows strictly before ``cutoff`` for development, the rest out-of-sample."""
    validate_candles(frame)
    before = frame["timestamp"] < cutoff
    dev, oos = frame[before].reset_index(drop=True), frame[~before].reset_index(drop=True)
    if dev.empty or oos.empty:
        raise VaultError(f"no candles on one side of the cutoff {cutoff.isoformat()}")
    return dev, oos


def ensure_unsealed(data_dir: Path = DATA_DIR) -> None:
    """Refuse an existing vault, or leftover dev files that a new cutoff would not govern."""
    vault, dev = data_dir / "sealed_vault", data_dir / "dev"
    if vault.exists() and any(vault.iterdir()):
        raise VaultSealedError("sealed vault already exists; it is never overwritten")
    if dev.exists() and any(dev.iterdir()):
        raise VaultError("data/dev is not empty but no vault is sealed; clear it first")


def seal_vault(
    raw_files: Sequence[Path], data_dir: Path = DATA_DIR, *, clock: Clock = ist_now
) -> Path:
    """Split every file at its segment's cutoff, publish and verify both halves, delete raw/."""
    ensure_unsealed(data_dir)
    names = [path.name for path in raw_files]
    if not names or len(set(names)) != len(names):
        raise VaultError("raw files must be non-empty and uniquely named")
    raw = data_dir / "raw"
    if raw.is_symlink() or any(path.parent.resolve() != raw.resolve() for path in raw_files):
        raise VaultError("raw files must be directly inside data/raw")
    frames = {path.name: pd.read_parquet(path) for path in raw_files}
    segments = {name: segment_of(name) for name in frames}
    cutoffs = {
        segment: segment_cutoff(f for name, f in frames.items() if segments[name] == segment)
        for segment in sorted(set(segments.values()))
    }

    vault, dev = data_dir / "sealed_vault", data_dir / "dev"
    staging = Path(tempfile.mkdtemp(prefix=".vault_staging_", dir=data_dir))
    dev_published = False
    try:
        new_vault, new_dev = staging / "sealed_vault", staging / "dev"
        new_vault.mkdir()
        new_dev.mkdir()
        entries: dict[str, Any] = {}
        for name, frame in sorted(frames.items()):
            dev_frame, oos_frame = split_frame(frame, cutoffs[segments[name]])
            dev_path, sealed = new_dev / name, new_vault / name
            dev_frame.to_parquet(dev_path, engine="pyarrow", index=False)
            oos_frame.to_parquet(sealed, engine="pyarrow", index=False)
            sealed.chmod(READ_ONLY)
            # raw/ is deleted later, so prove the written halves reproduce it exactly
            halves = [pd.read_parquet(dev_path), pd.read_parquet(sealed)]
            if not pd.concat(halves, ignore_index=True).equals(frame):
                raise VaultError(f"split does not reproduce the raw file: {name}")
            entries[name] = {
                "segment": segments[name].value,
                "sha256": sha256_file(sealed),
                "rows": len(oos_frame),
                "start": oos_frame["timestamp"].iloc[0].isoformat(),
                "end": oos_frame["timestamp"].iloc[-1].isoformat(),
                "dev_sha256": sha256_file(dev_path),
                "dev_rows": len(dev_frame),
                "dev_start": dev_frame["timestamp"].iloc[0].isoformat(),
                "dev_end": dev_frame["timestamp"].iloc[-1].isoformat(),
            }
        manifest = new_vault / MANIFEST
        payload = {
            "version": 3,
            "sealed_at": clock().isoformat(),
            "segment_cutoffs": {s.value: c.isoformat() for s, c in cutoffs.items()},
            "files": entries,
        }
        manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", "utf-8")
        manifest.chmod(READ_ONLY)
        os.replace(new_dev, dev)  # only succeeds over a missing or empty directory
        dev_published = True
        os.replace(new_vault, vault)
    except BaseException:
        if dev_published:
            shutil.rmtree(dev, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    verify_vault(data_dir)
    verify_dev(data_dir)
    _delete_raw(raw)
    return vault / MANIFEST


def _delete_raw(raw: Path) -> None:
    try:
        shutil.rmtree(raw)
    except OSError:
        raise VaultError("vault sealed, but data/raw could not be deleted; remove it") from None


def verify_dev(data_dir: Path = DATA_DIR) -> None:
    """Raise VaultError unless data/dev is exactly what the manifest recorded at sealing."""
    dev = data_dir / "dev"
    try:
        files = json.loads((data_dir / "sealed_vault" / MANIFEST).read_text("utf-8"))["files"]
        expected = {str(name): str(entry["dev_sha256"]) for name, entry in files.items()}
        present = {path.name for path in dev.iterdir()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise VaultError("dev data or vault manifest is missing or malformed") from None
    if present != set(expected):
        raise VaultError("dev contents do not match the manifest")
    for name, digest in expected.items():
        if sha256_file(dev / name) != digest:
            raise VaultError(f"dev file hash mismatch: {name}")


def verify_vault(data_dir: Path = DATA_DIR) -> None:
    """Raise VaultError on any changed, missing, extra or writable vault file."""
    vault = data_dir / "sealed_vault"
    try:
        files = json.loads((vault / MANIFEST).read_text("utf-8"))["files"]
        expected = {str(name): str(entry["sha256"]) for name, entry in files.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise VaultError("vault manifest is missing or malformed") from None
    present = {path.name for path in vault.iterdir()}
    if present != {*expected, MANIFEST}:
        raise VaultError("vault contents do not match the manifest")
    for name in sorted(present):
        path = vault / name
        if path.is_symlink() or stat.S_IMODE(path.stat().st_mode) != READ_ONLY:
            raise VaultError(f"vault file is not read-only: {name}")
        if name != MANIFEST and sha256_file(path) != expected[name]:
            raise VaultError(f"vault file hash mismatch: {name}")
