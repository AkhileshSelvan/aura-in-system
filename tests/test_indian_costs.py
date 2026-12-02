from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
from decimal import Decimal, localcontext
from typing import Any

import pytest

from src.risk.indian_costs import (
    RoundTripCost,
    calculate_leg_cost,
    calculate_margin_required,
    calculate_round_trip_cost,
    round_stt_ctt,
)
from src.risk.market_config import (
    CONFIG_PATH,
    Broker,
    ContractSpec,
    Segment,
    load_market_config,
    parse_market_config,
)

D = Decimal
INST = load_market_config().instruments
FUT = ContractSpec("NIFTY_TEST", Segment.NSE_FUTURES, D(75), D(1), D("0.05"), D(75), D("0.12"))
EQ = INST["NSE_EQ_GENERIC"]


def cost(spec: ContractSpec, broker: str, buy: str, sell: str, qty: int = 1) -> RoundTripCost:
    return calculate_round_trip_cost(spec.segment, broker, D(buy), D(sell), qty, spec)


# gross, brokerage, stt, txn, ipft, sebi, stamp, gst, total, net, breakeven - worked by hand
NOTES = [
    (INST["GOLDTEN"], "120000", "121000", 1,
     "1000 40 12 5.061 0 0.241 2.4 8.15436 67.85636 932.14364 67.85636"),
    (INST["CRUDEOILM"], "5500", "5550", 1,
     "500 40 6 2.3205 0 0.1105 1.1 7.63758 57.16858 442.83142 5.716858"),
    (EQ, "1000", "1010", 100,
     "1000 40 25 6.170499 0.000201 0.201 3 8.346906 82.718606 917.281394 0.82718606"),
    (FUT, "24000", "24100", 1,
     "7500 40 904 66.0136425 0.0036075 3.6075 36 19.732455 1069.357205 6430.642795 "
     "14.25809606666666666666666667"),
]


ZERODHA_CRUDE = (
    "500 33.15 6 2.3205 0 0.1105 1.1 6.40458 49.08558 450.91442 4.908558"
)


@pytest.mark.parametrize("broker", list(Broker))
@pytest.mark.parametrize(("spec", "buy", "sell", "qty", "expected"), NOTES)
def test_contract_note(
    broker: Broker, spec: ContractSpec, buy: str, sell: str, qty: int, expected: str
) -> None:
    if broker is Broker.ZERODHA and spec.symbol == "CRUDEOILM":
        expected = ZERODHA_CRUDE
    result = cost(spec, broker, buy, sell, qty)
    values = [getattr(result, f.name) for f in fields(result)]
    assert values == [*(D(x) for x in expected.split()), D(0)]  # no DP charge
    assert all(isinstance(v, Decimal) for v in values)


@pytest.mark.parametrize(
    ("broker", "price", "qty", "both_legs"),
    [
        ("angel_one", "100", 10, "10"),  # 0.1% = 1 -> minimum 5
        ("angel_one", "100", 50, "10"),  # exactly 5
        ("angel_one", "100", 100, "20"),  # 10 per leg
        ("angel_one", "100", 200, "40"),  # exactly 20
        ("angel_one", "100", 5000, "40"),
        ("zerodha", "100", 10, "0.6"),  # no minimum
        ("zerodha", "100", 500, "30"),
        ("zerodha", "100", 1000, "40"),
    ],
)
def test_equity_brokerage(broker: str, price: str, qty: int, both_legs: str) -> None:
    assert cost(EQ, broker, price, price, qty).brokerage == D(both_legs)


def test_crudeoilm_brokerage_angel_vs_zerodha() -> None:
    angel = cost(INST["CRUDEOILM"], "angel_one", "5500", "5500")
    zerodha = cost(INST["CRUDEOILM"], "zerodha", "5500", "5500")
    assert angel.brokerage == 2 * D("20")
    assert zerodha.brokerage == 2 * D("16.50")
    assert angel.total_charges - zerodha.total_charges == D("8.26")  # 7.00 + 18% GST


@pytest.mark.parametrize(
    ("price", "both_legs"), [("6666", "39.996"), ("6667", "40"), ("9000", "40")]
)
def test_zerodha_futures_cap(price: str, both_legs: str) -> None:
    assert cost(INST["CRUDEOILM"], "zerodha", price, price).brokerage == D(both_legs)
    unit = ContractSpec("F1", Segment.NSE_FUTURES, D(1), D(1), D("0.05"), D(1), D("0.1"))
    assert cost(unit, "zerodha", "10000", "10000").brokerage == D(6)
    assert cost(unit, "angel_one", "10000", "10000").brokerage == D(40)


@pytest.mark.parametrize("bad", ["9", "0", "-5", "10.5", "721", "NaN", "x"])
def test_mcx_cutoff_is_configured_and_only_tightenable(bad: str) -> None:
    assert load_market_config().mcx_entry_cutoff_minutes == 10
    text = CONFIG_PATH.read_text()
    line = 'before_square_off: "10"'
    assert parse_market_config(
        text.replace(line, 'before_square_off: "15"')
    ).mcx_entry_cutoff_minutes == 15
    with pytest.raises(ValueError):
        parse_market_config(text.replace(line, f'before_square_off: "{bad}"'))


def test_ipft_is_one_paisa_per_crore() -> None:
    assert cost(FUT, "zerodha", "66666.65", "66666.70").ipft == D("0.01000000125")
    eq = cost(EQ, "zerodha", "1000", "1000", 10000)  # Rs 2 crore turnover
    assert eq.ipft == D("0.02")
    assert eq.exchange_txn + eq.ipft == D("614")  # 0.00307% all-in


@pytest.mark.parametrize(
    ("sell_value", "stt"),
    [("1999.95", "0"), ("2000", "1"), ("6000", "2"), ("10000", "3"), ("9999.95", "2")],
)
def test_equity_stt_half_up(sell_value: str, stt: str) -> None:
    assert cost(EQ, "zerodha", "1000", sell_value).stt_ctt == D(stt)


def test_futures_stt_and_ctt_half_up() -> None:
    unit = ContractSpec("F1", Segment.NSE_FUTURES, D(1), D(1), D("0.05"), D(1), D("0.1"))
    assert cost(unit, "zerodha", "5000", "5000").stt_ctt == D(3)  # 2.50
    assert cost(unit, "zerodha", "5000", "4999.95").stt_ctt == D(2)  # 2.499975
    assert cost(INST["GOLDTEN"], "zerodha", "125000", "125000").stt_ctt == D(13)  # 12.50
    assert round_stt_ctt(D("0.4999999999999999999999999999")) == 0


def test_sell_first_round_trip_loss() -> None:
    result = cost(INST["GOLDTEN"], "angel_one", "121000", "120000")
    assert result.gross_pnl == D(-1000)
    assert result.net_pnl == D(-1000) - result.total_charges


@pytest.mark.parametrize(
    ("symbol", "price", "qty", "margin"),
    [
        ("GOLDTEN", "120000", 1, "9900"),
        ("GOLDM", "120000", 1, "99000"),
        ("CRUDEOILM", "5500", 2, "37675"),
        ("SILVERMIC", "150000", 1, "25875"),
        ("NSE_EQ_GENERIC", "1000", 100, "20000"),
    ],
)
def test_margin(symbol: str, price: str, qty: int, margin: str) -> None:
    result = calculate_margin_required(D(price), qty, INST[symbol])
    assert isinstance(result, Decimal)
    assert result == D(margin)


@pytest.mark.parametrize("bad", [100.0, 100, "100", None])
def test_non_decimal_price_rejected(bad: Any) -> None:
    with pytest.raises(TypeError):
        calculate_round_trip_cost(EQ.segment, "zerodha", bad, D(1), 1, EQ)
    with pytest.raises(TypeError):
        calculate_margin_required(bad, 1, EQ)


@pytest.mark.parametrize("bad", ["NaN", "sNaN", "Infinity", "0", "-1"])
def test_invalid_price_rejected(bad: str) -> None:
    with pytest.raises(ValueError, match="buy_price"):
        calculate_round_trip_cost(EQ.segment, "zerodha", D(bad), D(1), 1, EQ)


@pytest.mark.parametrize("bad", [1.0, True, "1"])
def test_qty_type_rejected(bad: Any) -> None:
    with pytest.raises(TypeError):
        calculate_margin_required(D(1), bad, EQ)


@pytest.mark.parametrize("bad", [0, -1, D("0.5"), D("NaN")])
def test_qty_value_rejected(bad: int | Decimal) -> None:
    with pytest.raises(ValueError, match="qty_lots"):
        calculate_margin_required(D(1), bad, EQ)


def test_segment_and_broker_validation() -> None:
    with pytest.raises(ValueError, match="does not match"):
        calculate_round_trip_cost("NSE_FUTURES", "zerodha", D(1), D(1), 1, EQ)
    with pytest.raises(ValueError, match="unknown"):
        calculate_round_trip_cost(EQ.segment, "unknown", D(1), D(1), 1, EQ)


def test_precision_loss_raises_and_ambient_context_is_ignored() -> None:
    with pytest.raises(ValueError, match="28 digits"):
        calculate_margin_required(D("1." + "1" * 27), 7, EQ)
    expected = cost(EQ, "zerodha", "1000", "1010", 100)
    with localcontext() as ctx:
        ctx.prec = 4
        assert cost(EQ, "zerodha", "1000", "1010", 100) == expected


CNC = INST["NSE_EQ_DELIVERY"]

# brokerage, stt, txn, ipft, sebi, stamp, dp, gst, total on a Rs 1,00,000 CNC round trip
CNC_NOTES = {
    "angel_one": "40 200 6.1398 0.0002 0.2 15 20 11.9412 293.2812",
    "zerodha": "0 200 6.1398 0.0002 0.2 15 13 3.4812 237.8212",
}


@pytest.mark.parametrize("broker", CNC_NOTES)
def test_cnc_delivery_one_lakh_round_trip(broker: str) -> None:
    r = cost(CNC, broker, "1000", "1000", 100)
    assert [r.brokerage, r.stt_ctt, r.exchange_txn, r.ipft, r.sebi_fee, r.stamp_duty,
            r.dp_charge, r.gst, r.total_charges] == [D(x) for x in CNC_NOTES[broker].split()]
    assert r.net_pnl == -r.total_charges


def test_cnc_dp_is_sell_only_and_grossed_up() -> None:
    for broker, with_gst in (("angel_one", "23.60"), ("zerodha", "15.34")):
        buy = calculate_leg_cost(CNC.segment, broker, D(100000), is_buy=True)
        sell = calculate_leg_cost(CNC.segment, broker, D(100000), is_buy=False)
        assert buy.dp_charge == 0 and buy.stt_ctt == sell.stt_ctt == 100
        assert (buy.stamp_duty, sell.stamp_duty) == (D(15), D(0))
        assert sell.dp_charge * D("1.18") == D(with_gst)


@pytest.mark.parametrize(
    ("value", "brokerage"), [("1000", "5"), ("5000", "5"), ("12000", "12"), ("50000", "20")]
)
def test_cnc_brokerage_bounds(value: str, brokerage: str) -> None:
    leg = calculate_leg_cost(CNC.segment, "angel_one", D(value), is_buy=True)
    assert leg.brokerage == D(brokerage)
    assert calculate_leg_cost(CNC.segment, "zerodha", D(value), is_buy=True).brokerage == 0


def test_immutable() -> None:
    with pytest.raises(FrozenInstanceError):
        cost(EQ, "zerodha", "1", "1").gst = D(0)  # type: ignore[misc]


def test_config_is_all_decimal_and_strict() -> None:
    cfg = load_market_config()
    objects: list[Any] = [
        *cfg.statutory.values(),
        *cfg.instruments.values(),
        *cfg.brokers.values(),
    ]
    for obj in objects:
        for f in fields(obj):
            value = getattr(obj, f.name)
            assert value is None or isinstance(value, Decimal | str)
    text = CONFIG_PATH.read_text()
    for old, new in [('"18"', '"x"'), ("gst_percent", "vat"), ('"0.0825"', '"8.25"'),
                     ('"0.0825"', '"NaN"'), ("zerodha", "other")]:
        with pytest.raises(ValueError):
            parse_market_config(text.replace(old, new))
