from __future__ import annotations

import sys
from dataclasses import fields
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.risk.indian_costs import calculate_margin_required, calculate_round_trip_cost
from src.risk.market_config import Broker, load_market_config

CASES = [("GOLDTEN", "120000", "121000", 1), ("CRUDEOILM", "5500", "5550", 1),
         ("NSE_EQ_GENERIC", "1000", "1010", 100)]
for broker in Broker:
    cols = []
    for symbol, buy, sell, qty in CASES:
        spec = load_market_config().instruments[symbol]
        c = calculate_round_trip_cost(spec.segment, broker, Decimal(buy), Decimal(sell), qty, spec)
        cols.append((c, calculate_margin_required(Decimal(buy), qty, spec)))
    print(f"\n{broker:<18}" + "".join(f"{s + ' ' + b + '>' + e:>32}" for s, b, e, _ in CASES))
    for f in fields(cols[0][0]):
        print(f"{f.name:<18}" + "".join(f"{getattr(c, f.name).normalize():>32f}" for c, _ in cols))
    print(f"{'margin_required':<18}" + "".join(f"{m.normalize():>32f}" for _, m in cols))
