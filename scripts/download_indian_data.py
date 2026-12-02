"""Download Angel One history.

--smoke-test: 15 days, nothing stored. --full: everything, then seal. --append-nse: only the NSE
symbols missing from the sealed vault, split at its locked NSE cutoff.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.common import DATA_DIR, DataPipelineError, ist_now
from src.data.scrip_master import (
    MCX_FUTURES,
    NSE_EQUITIES,
    NSE_UNIVERSE,
    Instrument,
    download_scrip_master,
    load_scrip_master,
    resolve_universe,
)
from src.data.smartapi_fetcher import Interval, SmartApiFetcher, load_credentials, save_raw
from src.data.vault import (
    append_vault,
    ensure_unsealed,
    seal_vault,
    sha256_file,
    verified_manifest,
)
from src.risk.market_config import Exchange
from src.risk.session_calendar import IST

SMOKE_DAYS = 15


def _report(instrument: Instrument, frame: pd.DataFrame) -> None:
    stamps = frame["timestamp"]
    span = "no candles" if frame.empty else f"{stamps.iloc[0]} -> {stamps.iloc[-1]}"
    print(f"{instrument.exchange.value}:{instrument.symbol} rows={len(frame)} {span}", flush=True)


def _universe(mcx: Sequence[str], nse: Sequence[str]) -> list[Instrument]:
    rows = load_scrip_master(download_scrip_master())
    return resolve_universe(rows, ist_now().date(), mcx, nse)


def smoke_test() -> int:
    fetcher = SmartApiFetcher(load_credentials())
    fetcher.authenticate()
    empty = False
    for instrument in _universe(["GOLDTEN", "CRUDEOILM"], ["RELIANCE-EQ"]):
        now = ist_now()
        frame = fetcher.fetch(
            instrument, Interval.FIVE_MINUTE, now - timedelta(days=SMOKE_DAYS), now
        )
        _report(instrument, frame)
        empty |= frame.empty
    return 1 if empty else 0


def full(interval: Interval, start: date) -> int:
    ensure_unsealed()
    fetcher = SmartApiFetcher(load_credentials())
    fetcher.authenticate()
    paths: list[Path] = []
    for instrument in _universe(MCX_FUTURES, NSE_EQUITIES):
        frame = fetcher.fetch(
            instrument, interval, datetime.combine(start, time(0), IST), ist_now()
        )
        _report(instrument, frame)
        paths.append(save_raw(frame, instrument, interval))
    manifest = seal_vault(paths)  # also deletes data/raw
    for segment, cutoff in json.loads(manifest.read_text("utf-8"))["segment_cutoffs"].items():
        print(f"{segment} cutoff {cutoff}")
    print(f"sealed {manifest.relative_to(DATA_DIR.parent)} sha256={sha256_file(manifest)}")
    return 0


def append_nse(start: date) -> int:
    interval = Interval.FIVE_MINUTE
    files = verified_manifest(DATA_DIR)["files"]  # fails closed before any login or download
    missing = [
        s for s in NSE_UNIVERSE
        if f"{Exchange.NSE.value}_{s}_{interval.value}.parquet" not in files
    ]
    if not missing:
        print("nothing to append: every NSE symbol is already sealed")
        return 0
    fetcher = SmartApiFetcher(load_credentials())
    fetcher.authenticate()
    paths: list[Path] = []
    for instrument in _universe([], missing):
        frame = fetcher.fetch(
            instrument, interval, datetime.combine(start, time(0), IST), ist_now()
        )
        _report(instrument, frame)
        paths.append(save_raw(frame, instrument, interval, DATA_DIR))
    manifest = append_vault(paths, DATA_DIR)  # also deletes data/raw
    cutoff = json.loads(manifest.read_text("utf-8"))["segment_cutoffs"][Exchange.NSE.value]
    print(f"NSE cutoff {cutoff} (locked); appended {len(paths)} symbols")
    print(f"sealed {manifest.relative_to(DATA_DIR.parent)} sha256={sha256_file(manifest)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--append-nse", action="store_true")
    parser.add_argument("--interval", type=Interval, choices=list(Interval),
                        default=Interval.FIVE_MINUTE)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2015, 1, 1))
    args = parser.parse_args(argv)
    if args.append_nse and args.interval is not Interval.FIVE_MINUTE:
        parser.error("--append-nse only supports the sealed FIVE_MINUTE interval")
    try:
        if args.append_nse:
            return append_nse(args.start)
        return smoke_test() if args.smoke_test else full(args.interval, args.start)
    except DataPipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
    except Exception as exc:  # never print third-party text: it may embed tokens
        print(f"ERROR: unexpected {type(exc).__name__}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
