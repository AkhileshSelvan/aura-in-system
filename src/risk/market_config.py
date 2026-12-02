"""Contract specs, broker profiles and statutory rates, parsed text -> Decimal."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DecimalException,
    DivisionByZero,
    Inexact,
    InvalidOperation,
    Overflow,
    localcontext,
)
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import yaml

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "indian_markets.yaml"
ZERO = Decimal(0)
HARD_MIN_MCX_CUTOFF_MINUTES = 10  # config may only be stricter


class Exchange(StrEnum):
    NSE = "NSE"
    MCX = "MCX"


class Segment(StrEnum):
    NSE_EQUITY_INTRADAY = "NSE_EQUITY_INTRADAY"
    NSE_EQUITY_DELIVERY = "NSE_EQUITY_DELIVERY"
    NSE_FUTURES = "NSE_FUTURES"
    MCX_FUTURES_NON_AGRI = "MCX_FUTURES_NON_AGRI"

    @property
    def exchange(self) -> Exchange:
        return Exchange.MCX if self is Segment.MCX_FUTURES_NON_AGRI else Exchange.NSE


class Broker(StrEnum):
    ANGEL_ONE = "angel_one"
    ZERODHA = "zerodha"


@contextmanager
def exact_decimal() -> Iterator[Context]:
    """Isolated 28-digit context in which any precision loss raises ValueError."""
    ctx = Context(
        prec=28,
        rounding=ROUND_HALF_EVEN,
        Emin=-999999,
        Emax=999999,
        capitals=1,
        clamp=0,
        flags=[],
        traps=[InvalidOperation, DivisionByZero, Overflow, Inexact],
    )
    with localcontext(ctx) as active:
        try:
            yield active
        except DecimalException as exc:
            raise ValueError(f"value not exactly representable in 28 digits: {exc!r}") from exc


def require_decimal(name: str, value: object, *, positive: bool = True) -> Decimal:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be Decimal, got {type(value).__name__}")
    if not value.is_finite() or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'> 0' if positive else '>= 0'}")
    return value


@dataclass(frozen=True, slots=True)
class ContractSpec:
    symbol: str
    segment: Segment
    lot_size: Decimal
    quote_unit: Decimal
    tick_size: Decimal
    rupee_per_point: Decimal
    margin_pct: Decimal

    def __post_init__(self) -> None:
        if not isinstance(self.segment, Segment):
            raise TypeError("segment must be Segment")
        for f in fields(self)[2:]:
            require_decimal(f.name, getattr(self, f.name))
        if self.margin_pct > 1:
            raise ValueError("margin_pct is a fraction and must be <= 1")
        with exact_decimal():
            if self.rupee_per_point * self.quote_unit != self.lot_size:
                raise ValueError("rupee_per_point must equal lot_size / quote_unit")


@dataclass(frozen=True, slots=True)
class StatutoryRates:
    stt_ctt_sell_percent: Decimal
    exchange_txn_percent: Decimal
    ipft_percent: Decimal
    sebi_percent: Decimal
    stamp_buy_percent: Decimal
    gst_percent: Decimal
    stt_ctt_buy_percent: Decimal = ZERO  # delivery only

    def __post_init__(self) -> None:
        for f in fields(self):
            require_decimal(f.name, getattr(self, f.name), positive=False)


@dataclass(frozen=True, slots=True)
class BrokerageRule:
    flat: Decimal
    percent: Decimal | None = None
    minimum: Decimal = ZERO
    dp_sell: Decimal = ZERO  # per ISIN debit, before GST

    def __post_init__(self) -> None:
        require_decimal("flat", self.flat, positive=False)
        require_decimal("minimum", self.minimum, positive=False)
        require_decimal("dp_sell", self.dp_sell, positive=False)
        if self.percent is not None:
            require_decimal("percent", self.percent)
        if self.minimum > self.flat:
            raise ValueError("minimum brokerage exceeds the flat cap")


@dataclass(frozen=True, slots=True)
class MarketConfig:
    brokers: Mapping[tuple[Broker, Segment], BrokerageRule]
    statutory: Mapping[Segment, StatutoryRates]
    instruments: Mapping[str, ContractSpec]
    mcx_entry_cutoff_minutes: int


def _section(node: object, name: str) -> dict[str, object]:
    if not isinstance(node, dict) or not node:
        raise ValueError(f"config section {name!r} is missing or not a mapping")
    return node


def _decimals(node: object, name: str) -> dict[str, Decimal]:
    out: dict[str, Decimal] = {}
    for key, raw in _section(node, name).items():
        if not isinstance(raw, str):
            raise ValueError(f"{name}.{key} must be a scalar")
        try:
            out[key] = Decimal(raw)
        except InvalidOperation as exc:
            raise ValueError(f"{name}.{key} is not a decimal: {raw!r}") from exc
    return out


def _keys(node: object, name: str, expected: set[str]) -> dict[str, object]:
    section = _section(node, name)
    if set(section) != expected:
        raise ValueError(f"{name} keys {sorted(section)} != {sorted(expected)}")
    return section


def parse_market_config(text: str) -> MarketConfig:
    # BaseLoader resolves every scalar to str, so no float is ever constructed.
    root = _keys(
        yaml.load(text, Loader=yaml.BaseLoader),
        "root",
        {"brokers", "sessions", "statutory", "instruments"},
    )
    cutoff_key = "mcx_entry_cutoff_minutes_before_square_off"
    _keys(root["sessions"], "sessions", {cutoff_key})
    cutoff = _decimals(root["sessions"], "sessions")[cutoff_key]
    if (
        not cutoff.is_finite()
        or cutoff != cutoff.to_integral_value()
        or not HARD_MIN_MCX_CUTOFF_MINUTES <= cutoff <= 720
    ):
        raise ValueError(f"{cutoff_key} must be whole minutes in 10..720")
    segments = {s.value for s in Segment}
    brokers: dict[tuple[Broker, Segment], BrokerageRule] = {}
    try:
        for b, node in _keys(root["brokers"], "brokers", {x.value for x in Broker}).items():
            for s, rule in _keys(node, b, segments).items():
                brokers[Broker(b), Segment(s)] = BrokerageRule(**_decimals(rule, f"{b}.{s}"))
        statutory = {
            Segment(s): StatutoryRates(**_decimals(node, s))
            for s, node in _keys(root["statutory"], "statutory", segments).items()
        }
        instruments: dict[str, ContractSpec] = {}
        for symbol, node in _section(root["instruments"], "instruments").items():
            raw = dict(_section(node, symbol))
            segment = Segment(str(raw.pop("segment", "")))
            instruments[symbol] = ContractSpec(symbol, segment, **_decimals(raw, symbol))
    except TypeError as exc:  # unknown / missing keys
        raise ValueError(f"invalid market config: {exc}") from exc
    return MarketConfig(
        MappingProxyType(brokers), MappingProxyType(statutory), MappingProxyType(instruments),
        int(cutoff),
    )


@lru_cache(maxsize=1)
def load_market_config() -> MarketConfig:
    return parse_market_config(CONFIG_PATH.read_text(encoding="utf-8"))
