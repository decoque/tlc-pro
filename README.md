# TLC Pro Phase 1

Python engine + backtester that mirrors the TradingView Pine companion
(`pine/tlc_pro_phase1.pine`): EMA stack, RSI, ATR, session VWAP, RVOL, pivots,
breakout → retest state machine, MTF alignment, and options filters
(ATR expansion, open/close time-of-day exclusion, min target-1 distance, stricter MTF).

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## Engine (library)

```python
from tlc import EngineConfig, TLCEngine
from tlc.data import fetch_yfinance

df = fetch_yfinance("SPY", interval="5m", lookback_days=59)
result = TLCEngine(EngineConfig()).run(df, ticker="SPY")
print(result.summary)
print(result.signals[result.signals["entry_signal"]].head())
```

## Backtest CLI

```bash
python -m tlc.backtest --tickers SPY QQQ AAPL NVDA TSLA AMD META MSFT --interval 5m
```

Useful flags:

- `--lookback-days 59` — Yahoo 5m cap is ~60 days
- `--csv path/to/AAPL_5m.csv` — load local OHLCV instead of yfinance
- `--out reports` — output directory
- `--stricter-mtf` — options MTF boost (0.75)
- `--no-ablation` — skip filter on/off study

Outputs under `reports/`:

- `summary.md` — headline metrics + rules + caveats
- `metrics_by_ticker.csv`, `trades.csv`, `filter_ablation.csv`
- `equity_curve.csv`, `equity_curve.png`

### Trade rules used

1. Enter on **retest confirmation** after a filtered breakout (Pine `WAIT_FOR_RETEST` → `READY`).
2. Stop / T1 / T2 from the **breakout bar** (1.5 / 2.0 / 3.5 ATR by default).
3. Scale **50% at T1**, move stop to **breakeven**, remainder to **T2 or stop**.
4. Same-bar stop vs target: **stop first** (conservative).
5. One position per ticker; PnL in **R-multiples** of initial risk; no fees/slippage.

## Research / optimization (does not change defaults)

Costed IS/OOS parameter sweeps live in `research/`:

```bash
PYTHONPATH=. python3 -m research.run_optimization
```

See `reports/optimization.md` for findings. Production `EngineConfig` defaults stay as-is.

## Pre-market scanner

Run around **08:30–09:15 America/New_York** (also safe after hours / weekends — it
labels the latest session):

```bash
python3 -m tlc.scan
python3 -m tlc.scan --tickers SPY QQQ NVDA
python3 -m tlc.scan --watchlist watchlist.txt --out reports
```

Outputs:

- `reports/scan_YYYY-MM-DD.md` — ranked table + A-tier plans (also printed to stdout)
- `reports/scan_YYYY-MM-DD.json` — full structured payload

Per ticker the scanner pulls **daily** + **5m with `prepost=True`**, then reports
MTF alignment, RSI/ATR, ATR expansion, prior-day H/L/C, pre-market H/L, gap %,
PM relative volume, pivots, bias, breakout watch levels, and pre-computed
long/short plans (`entry = L ± 0.10 ATR`, stop 1.5 / T1 2.0 / T2 3.5 ATR).

**Readiness score (0–100):** 40% |MTF| + 20% ATR expansion + 20% PM RVOL + 20%
proximity to level (A≥70, B≥50). Live entries still need **RVOL ≥ 1.5** and the
**first 15 minutes of RTH excluded**.

Each plan includes a labeled **`TEST: 15:45 flatten`** note (paper-test only —
production defaults unchanged).

## Paper-test: 15:45 flatten

Replay a session (or backfill) comparing **baseline** exits vs closing any open
size at **15:45 ET**, net of **$0.01/share each side**:

```bash
PYTHONPATH=. python3 -m tlc.papertest                  # latest completed session
PYTHONPATH=. python3 -m tlc.papertest --date 2026-11-14
PYTHONPATH=. python3 -m tlc.papertest --backfill 5      # last N sessions
```

Appends idempotent rows to `logs/papertest_1545.csv` (key: date + ticker + entry)
and prints daily + cumulative totals for baseline vs test (and Δ R).

## Tests

```bash
python3 -m pytest tests/ -q
```

Parity caveats: see `docs/PARITY.md`.

## Chart companion (optional)

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8765
```

Open `http://127.0.0.1:8765` for a minimal candlestick view of engine signals.

### Market-wide pre-market screen (added 2026-12-16)

`python -m tlc.scan` also screens all US-listed common stocks for pre-market
gap-ups, gap-downs and unusual pre-market volume (Alpaca SIP: assets list,
15-min PM bars, daily bars). Turn it off with `--no-pm-screen`.

- Universe: active, tradable NYSE/NASDAQ/Arca/BZX/NYSE American common stocks;
  OTC, preferreds, warrants, units, rights, ETFs/ETNs/funds excluded.
- Liquidity: price >= $5, 20-day avg daily $ volume >= $50M, PM $ volume >= $2M,
  PM shares >= 25K.
- Market cap >= $5B: Yahoo shares outstanding (yfinance, cached 7 days in
  `data/cache/pm_screen_shares.json`) x pre-market last price. Unknown market
  cap = excluded and listed in the report.
- Gapper: |PM last vs prior close| >= 3%. Unusual volume: PM $ volume >= 5% of
  the 20-day avg daily $ volume.
- Shown: top 5 gap-ups + top 5 gap-downs + top 5 unusual-volume (max 12), ranked
  by |gap|/3 + ratio/5%. Candidates are run through the TLC scan (tiers/plans).
- Output: "Market-wide pre-market screen" section in the markdown and a
  `pm_screen` object in the JSON. If the screen fails, the watchlist scan still
  completes and the report says the screen failed.
