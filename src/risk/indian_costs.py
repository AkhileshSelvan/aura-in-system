"""Exact round-trip costs and margin. Only STT/CTT is rounded (half-up to a rupee).

Assumes one executed order per leg. All other charges are kept unrounded.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal, Inexact, localcontext

from src.risk.market_config import (
    Broker,
    BrokerageRule,
    ContractSpec,
    Segment,
    exact_decimal,
    load_market_config,
    require_decimal,
)

_PERCENT = Decimal("0.01")


@dataclass(frozen=True, slots=True)
class RoundTripCost:
    gross_pnl: Decimal
    brokerage: Decimal
    stt_ctt: Decimal
    exchange_txn: Decimal
    ipft: Decimal
    sebi_fee: Decimal
    stamp_duty: Decimal
    gst: Decimal
    total_charges: Decimal
    net_pnl: Decimal
    breakeven_points: Decimal


def _lots(qty_lots: object) -> Decimal:
    if isinstance(qty_lots, bool) or not isinstance(qty_lots, int | Decimal):
        raise TypeError("qty_lots must be int or Decimal")
    qty = require_decimal("qty_lots", Decimal(qty_lots))
    if qty != qty.to_integral_value():
        raise ValueError("qty_lots must be a whole number of lots")
    return qty


def _leg_brokerage(rule: BrokerageRule, order_value: Decimal) -> Decimal:
    if rule.percent is None:
        return rule.flat
    return max(rule.minimum, min(rule.flat, order_value * rule.percent * _PERCENT))


def round_stt_ctt(amount: Decimal) -> Decimal:
    """Nearest rupee; 50 paise rounds up."""
    require_decimal("amount", amount, positive=False)
    return amount.to_integral_value(rounding=ROUND_HALF_UP)


def calculate_round_trip_cost(
    segment: Segment | str,
    broker: Broker | str,
    buy_price: Decimal,
    sell_price: Decimal,
    qty_lots: int | Decimal,
    contract_spec: ContractSpec,
) -> RoundTripCost:
    seg, brk = Segment(segment), Broker(broker)
    if seg is not contract_spec.segment:
        raise ValueError(f"segment {seg} does not match {contract_spec.symbol}")
    require_decimal("buy_price", buy_price)
    require_decimal("sell_price", sell_price)
    qty = _lots(qty_lots)
    config = load_market_config()
    rates, rule = config.statutory[seg], config.brokers[brk, seg]

    with exact_decimal():
        rupees_per_point = contract_spec.rupee_per_point * qty
        buy_value = buy_price * rupees_per_point
        sell_value = sell_price * rupees_per_point
        turnover = buy_value + sell_value
        gross = sell_value - buy_value
        brokerage = _leg_brokerage(rule, buy_value) + _leg_brokerage(rule, sell_value)
        stt_ctt = round_stt_ctt(sell_value * rates.stt_ctt_sell_percent * _PERCENT)
        txn = turnover * rates.exchange_txn_percent * _PERCENT
        ipft = turnover * rates.ipft_percent * _PERCENT
        sebi = turnover * rates.sebi_percent * _PERCENT
        stamp = buy_value * rates.stamp_buy_percent * _PERCENT
        gst = (brokerage + txn + ipft + sebi) * rates.gst_percent * _PERCENT
        total = brokerage + stt_ctt + txn + ipft + sebi + stamp + gst
        net = gross - total
        # Division may not terminate: round up so breakeven is never understated.
        with localcontext() as ctx:
            ctx.traps[Inexact] = False
            ctx.rounding = ROUND_CEILING
            breakeven = total / rupees_per_point

    return RoundTripCost(
        gross, brokerage, stt_ctt, txn, ipft, sebi, stamp, gst, total, net, breakeven
    )


def calculate_margin_required(
    price: Decimal, qty_lots: int | Decimal, contract_spec: ContractSpec
) -> Decimal:
    require_decimal("price", price)
    qty = _lots(qty_lots)
    with exact_decimal():
        return price * contract_spec.rupee_per_point * qty * contract_spec.margin_pct
