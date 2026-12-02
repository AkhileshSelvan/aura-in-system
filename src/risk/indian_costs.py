"""Exact round-trip costs and margin. Only STT/CTT is rounded (half-up to a rupee).

Assumes one executed order per leg. All other charges are kept unrounded.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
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
    dp_charge: Decimal = Decimal(0)


@dataclass(frozen=True, slots=True)
class LegCost:
    """Charges on one executed order."""

    brokerage: Decimal
    stt_ctt: Decimal
    exchange_txn: Decimal
    ipft: Decimal
    sebi_fee: Decimal
    stamp_duty: Decimal
    dp_charge: Decimal
    gst: Decimal

    @property
    def total(self) -> Decimal:
        with exact_decimal():
            return sum((getattr(self, f.name) for f in fields(self)), Decimal(0))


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


def calculate_leg_cost(
    segment: Segment | str, broker: Broker | str, order_value: Decimal, *, is_buy: bool
) -> LegCost:
    """One order's charges. STT/CTT is rounded per order; a delivery sell is one DP debit."""
    seg, brk = Segment(segment), Broker(broker)
    require_decimal("order_value", order_value)
    config = load_market_config()
    rates, rule = config.statutory[seg], config.brokers[brk, seg]
    stt_rate = rates.stt_ctt_buy_percent if is_buy else rates.stt_ctt_sell_percent
    with exact_decimal():
        brokerage = _leg_brokerage(rule, order_value)
        txn = order_value * rates.exchange_txn_percent * _PERCENT
        ipft = order_value * rates.ipft_percent * _PERCENT
        sebi = order_value * rates.sebi_percent * _PERCENT
        dp = Decimal(0) if is_buy else rule.dp_sell
        return LegCost(
            brokerage=brokerage,
            stt_ctt=round_stt_ctt(order_value * stt_rate * _PERCENT),
            exchange_txn=txn,
            ipft=ipft,
            sebi_fee=sebi,
            stamp_duty=(order_value * rates.stamp_buy_percent * _PERCENT if is_buy
                        else Decimal(0)),
            dp_charge=dp,
            gst=(brokerage + txn + ipft + sebi + dp) * rates.gst_percent * _PERCENT,
        )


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
    with exact_decimal():
        rupees_per_point = contract_spec.rupee_per_point * qty
        buy_value = buy_price * rupees_per_point
        sell_value = sell_price * rupees_per_point
        gross = sell_value - buy_value
        buy = calculate_leg_cost(seg, brk, buy_value, is_buy=True)
        sell = calculate_leg_cost(seg, brk, sell_value, is_buy=False)
        total = buy.total + sell.total
        net = gross - total
        # Division may not terminate: round up so breakeven is never understated.
        with localcontext() as ctx:
            ctx.traps[Inexact] = False
            ctx.rounding = ROUND_CEILING
            breakeven = total / rupees_per_point
        return RoundTripCost(
            gross_pnl=gross,
            brokerage=buy.brokerage + sell.brokerage,
            stt_ctt=buy.stt_ctt + sell.stt_ctt,
            exchange_txn=buy.exchange_txn + sell.exchange_txn,
            ipft=buy.ipft + sell.ipft,
            sebi_fee=buy.sebi_fee + sell.sebi_fee,
            stamp_duty=buy.stamp_duty + sell.stamp_duty,
            gst=buy.gst + sell.gst,
            total_charges=total,
            net_pnl=net,
            breakeven_points=breakeven,
            dp_charge=buy.dp_charge + sell.dp_charge,
        )


def calculate_margin_required(
    price: Decimal, qty_lots: int | Decimal, contract_spec: ContractSpec
) -> Decimal:
    require_decimal("price", price)
    qty = _lots(qty_lots)
    with exact_decimal():
        return price * contract_spec.rupee_per_point * qty * contract_spec.margin_pct
