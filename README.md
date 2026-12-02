# aura-in-system

A fail-closed quantitative research and compliance engine for Indian markets (NSE equities, MCX non-agri futures), built around SEBI's 2026 retail algo-trading rules. It prices every trade with exact 2026 statutory charges, rejects any order that would break retail algo rules, and keeps an untouched, hash-verified out-of-sample vault so that research results cannot be quietly overfit. It has 438 pytest tests, passes `mypy --strict` across 44 source files, and does all money and charge arithmetic in `Decimal`. No strategy has been promoted: every candidate failed its pre-set gate on development data, and the vault is still sealed (see the [research log](#empirical-research-log-why-nothing-was-promoted)).

## Architecture

```
aura-in-system/
├── config/indian_markets.yaml   # broker fee rules, statutory rates, contract specs (all strings -> Decimal)
├── src/
│   ├── risk/
│   │   ├── indian_costs.py      # exact per-leg and round-trip charges, margin, breakeven
│   │   ├── market_config.py     # typed loader for the YAML (Decimal parsing)
│   │   ├── sebi_guard.py        # fail-closed order validator (retail algo rules)
│   │   └── session_calendar.py  # NSE / MCX session phases, DST-aware, time injected
│   ├── data/
│   │   ├── smartapi_fetcher.py  # Angel One SmartAPI client: auth, pacing, retries, OHLCV sanitizer
│   │   ├── scrip_master.py      # instrument universe resolution
│   │   ├── vault.py             # dev / OOS split, SHA-256 manifest, read-only sealed vault
│   │   └── daily_resampler.py   # 5m -> daily bars, in-memory split detection and adjustment
│   ├── backtest/
│   │   ├── engine.py            # intraday engine (Decimal), vault path guard
│   │   ├── swing_engine.py      # CNC swing engine, delivery costs, FIFO STCG/LTCG estimator
│   │   └── metrics.py, models.py
│   ├── strategy/                # baselines, 15m hypotheses, swing and monthly-momentum books
│   ├── ml/                      # leakage-safe features, purged walk-forward LightGBM
│   └── execution/               # reserved and intentionally empty: no live order path exists
├── scripts/                     # one runner per research stage, plus the data downloader
└── tests/                       # 10 test modules, network blocked where I/O is mocked
```

### Engineering highlights

**Statutory charge engine (Angel One and Zerodha, 2026 schedules)**
- Segments covered: NSE MIS (intraday), NSE CNC delivery, and MCX non-agri futures.
- Each leg is charged for brokerage, STT/CTT, exchange transaction fee, IPFT, SEBI fee, stamp duty, DP charge (delivery sells) and 18% GST. Only STT/CTT is rounded (half-up to the rupee, per order); everything else stays unrounded.
- Breakeven points are rounded up, so they are never understated.
- Delivery trades carry a one-DP-debit-per-sell charge. The swing engine adds a FIFO-lot tax estimator: 20% STCG, 12.5% LTCG above Rs 1,25,000 per financial year, loss set-off and carry-forward, with STT treated as non-deductible.
- Rates live in `config/indian_markets.yaml` as strings parsed straight to `Decimal`.

**SEBI 2026 retail algo compliance guard (`SebiGuard`)**
- Only `LIMIT` and `SL_LIMIT` orders with `DAY` validity pass. Prices and triggers must be `Decimal` and tick-aligned; stop-limit prices cannot cross their trigger.
- A thread-safe sliding-window throttle caps orders per second per exchange (hard ceiling 5 OPS, and a configured cap above it is refused). A backwards clock is rejected.
- Live mode requires a public static IP and a same-day authenticated session, and fails closed if the holiday calendar is missing.
- Entries stop at the cutoff and are refused during forced square-off. NSE square-off is 15:10 IST. MCX square-off moves with US daylight saving (23:10 IST in summer, 23:35 IST in winter), and MCX entries stop 10 minutes earlier. Any unexpected exception returns `INTERNAL_ERROR`, never an approval.

**Angel One SmartAPI downloader and Sealed OOS Vault**
- The fetcher handles TOTP login, request pacing, retry classification and chunked history pulls.
- Live OHLCV sanitization drops non-finite, non-positive or negative-volume bars and repairs inconsistent wicks. Every change is logged, and if more than 0.5% of bars need touching the load fails closed.
- Corporate-action handling: the daily resampler detects overnight price-scale breaks (open vs prior close above 2.5x or below 0.4x), snaps them to a clean split factor, and rescales earlier prices and volume in memory. Parquet files are never modified.
- `vault.py` splits each segment at a locked cutoff, writes the out-of-sample half with mode `0444`, and records SHA-256 hashes in a manifest that is re-verified on read. Later NSE symbols can only be appended at the cutoff locked at seal time (2024-11-20 IST). Research code goes through `guard_path`, which raises `PermissionError` for any path inside `sealed_vault`.

## Empirical Research Log (Why Nothing Was Promoted)

All results below are on development data only (NSE 5-minute bars 2016-10-03 to 2024-11-19; MCX history as available to 2026-10-30), after slippage and 2026 Angel One charges applied to every year. "Zero-cost PF" is profit factor with no slippage or charges; "Net PF" is after both. Figures are reproduced from the stage scripts in `scripts/`.

| Stage | What was tested | Key dev metrics | Outcome |
|---|---|---|---|
| **3** Baselines | ORB-30m, VWAP trend, VWAP mean-reversion; 5 NSE large caps (Rs 1L/trade, 3 bps/side) and 3 MCX contracts | NSE trades 9,128 / 6,549 / 19,471; Net PF 0.59 / 0.46 / 0.39; Net PnL Rs -1,146,493 / -924,740 / -3,146,914. MCX Net PF 0.54 / 0.49 / 0.41 | All three lose before costs (NSE Gross PF 0.83 / 0.72 / 0.64). No edge to build on. |
| **4A** 15m hypotheses | `nse_rs_momentum_15m`, MCX US-session breakout, MCX 15m Donchian trend | NSE RS: 1,897 trades, Zero-cost PF 1.30, Gross PF 1.08, Net PF 0.84 (Rs 1L) / 0.93 (Rs 3L); Net PnL Rs -108,633 / -146,459. MCX breakout Net PF 0.76, Donchian 0.71 | Raw signal exists, but slippage and charges consume it. 8 of 9 NSE years net-negative at Rs 1L. |
| **4B** NSE diagnostics | Pre-specified ablations: 20-stock universe, long-only, catalyst filter, sizing, slippage; SILVERM contract scaling | Best variant (20 stocks, Excess 1% + RVol 1.3x): 1,158 trades, Net PF 0.99, Net PnL Rs -4,488 at Rs 1L / 3 bps. SILVERM breakout Net PF 1.11 vs hurdle 1.20 | Still loses money. The 1.5 bps rows (positive) assume every limit order fills, so they were not used to promote. Best variant was chosen in-sample. |
| **5** ML meta-labeling | Purged walk-forward LightGBM over 3,975 candidates, 6 test years (2019 to 2024) | At p >= 0.50: 549 trades, Net PF 1.159 at Rs 3L (gate 1.25), 3 of 6 profitable years (gate 4), Brier 0.2457 vs base-rate 0.2435, ROC-AUC 0.524 | **Gate failed** (3 of 5 criteria). The model does not beat a constant forecast out of fold. |
| **6** CNC swing baselines | RSI-2 pullback, momentum rotation, Donchian breakout vs equal-weight buy & hold; 20 stocks, Rs 5L, 5 bps | CAGR % / Sharpe / MaxDD %: RSI-2 -3.07 / -0.17 / 33.1; momentum rotation 10.05 / 0.63 / 35.5; Donchian -0.86 / -0.01 / 30.3; buy & hold 17.26 / 1.03 / 37.4 | All three lose to buy & hold on Sharpe and Calmar. No consistent risk-adjusted edge. |
| **6B** Monthly momentum | 6m/12m momentum and a regime-filtered variant vs buy & hold; fixed rules, 252-session warmup | Pre-tax CAGR % / Sharpe / MaxDD %: 6m12m 12.63 / 0.707 / 41.07; regime 11.54 / 0.753 / 27.43; buy & hold 17.62 / 1.039 / 37.56 | **Gate failed** (Sharpe and Calmar below buy & hold, MaxDD above the 25% limit). Hard stop; nothing promoted. |

**Why the vault was never opened.** The 2-year NSE out-of-sample vault is a one-shot test. Opening it is only justified for a candidate that has already cleared every pre-registered gate on development data, and none did. From Stage 4B onward the variants, thresholds and promotion gates are fixed in the stage scripts, so a failed gate is a final answer rather than a prompt to tune. Looking at the vault anyway would spend the only unbiased sample on a strategy the dev data already rejects, and any later change made after seeing it would no longer be out-of-sample. The runners only load `data/dev`, and `guard_path` makes the vault unreachable from research code.

**Known limits of these results.** The universe is today's large caps (survivorship bias flatters every row, buy & hold included). Prices exclude dividends, which understates always-invested buy & hold. MCX files appear stitched from successive contracts, so expiry-day fills are unreliable. The 4B best variant was picked in-sample.

## Setup and offline test run

Requires Python 3.12 or newer.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

```bash
pytest
```

```bash
mypy --strict src tests scripts
```

```bash
ruff check .
```

The test suite runs entirely offline. Network access is blocked in the tests that mock I/O, and data tests write to temporary directories. It does not read `.env` or anything under `data/`.

`.env` (Angel One credentials) and `data/` (market data and the sealed vault) are excluded from version control by `.gitignore`, along with `.venv/` and `.DS_Store`. A fresh clone therefore has no credentials and no market data. The research scripts under `scripts/` need your own `data/dev` files, and the downloader needs your own `.env`, so neither can be run from a clone alone.

## Disclaimer

This is research software. Nothing here is investment advice, and no strategy in this repository is promoted for live trading.
