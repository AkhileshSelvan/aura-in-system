"""Download Angel One history: --smoke-test (15 days, nothing stored) or --full (+ seal)."""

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
    Instrument,
    download_scrip_master,
    load_scrip_master,
    resolve_universe,
)
from src.data.smartapi_fetcher import Interval, SmartApiFetcher, load_credentials, save_raw
from src.data.vault import ensure_unsealed, seal_vault, sha256_file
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--interval", type=Interval, choices=list(Interval),
                        default=Interval.FIVE_MINUTE)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2015, 1, 1))
    args = parser.parse_args(argv)
    try:
        return smoke_test() if args.smoke_test else full(args.interval, args.start)
    except DataPipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
    except Exception as exc:  # never print third-party text: it may embed tokens
        print(f"ERROR: unexpected {type(exc).__name__}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
