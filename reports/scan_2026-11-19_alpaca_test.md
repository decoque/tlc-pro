# TLC Pre-Market Scan — 2026-11-19

**RTH live context @ 2026-11-19 09:33 EST (not pre-market)**

_Mode: `rth` · MTF threshold 0.60 · break exceed 0.1 ATR · stop/T1/T2 = 1.5/2.0/3.5 ATR_

> **Live reminder:** TLC entries still need **RVOL ≥ 1.5** and the first **15 minutes** of RTH excluded. This scan is context only.

**Pre-market data source: Alpaca SIP** (1-min bars, PM 2026-11-19 through 09:17 ET). SIP is delayed 15 min on the free plan: PM data ends 09:17 ET (request end = now - 16 min); PM RVOL compares the same clock window.

## Ranked watchlist

| Rank | Ticker | Tier | Ready | Bias | Setup | MTF | ATR↑ | Gap% | PM Vol | PM RVOL | PM src | Dist(ATR) | Primary |
|---:|---|:---:|---:|:---:|:---:|---:|:---:|---:|---:|---:|---|---:|---|
| 1 | SPY | B | 68.6 | short | Y | -0.80 | Y | -0.22 | 1.03M | 0.80 | alpaca-sip | 1.14 | prior_low |
| 2 | TSLA | B | 66.9 | long | Y | 0.80 | Y | -0.15 | 688K | 0.59 | alpaca-sip | 1.10 | prior_high |
| 3 | AAPL | B | 63.7 | neutral | — | -0.10 | Y | 0.05 | 2.59M | 2.29 | alpaca-sip | 0.03 | pm_low |
| 4 | NVDA | B | 61.8 | short | — | -0.80 | Y | -1.39 | 13.37M | 0.98 | alpaca-sip | 4.48 | prior_low |
| 5 | META | B | 56.6 | short | — | -0.80 | Y | -0.40 | 321K | 0.46 | alpaca-sip | 2.38 | prior_low |
| 6 | QQQ | B | 52.5 | neutral | — | -0.10 | Y | -0.42 | 2.24M | 1.02 | alpaca-sip | 0.17 | prior_high |
| 7 | MSFT | C | 46.2 | neutral | — | 0.00 | Y | -0.10 | 760K | 1.41 | alpaca-sip | 0.79 | prior_low |
| 8 | AMD | C | 44.4 | long | — | 0.20 | Y | 0.03 | 1.15M | 0.72 | alpaca-sip | 1.08 | prior_high |

## A-tier plans

_No A-tier tickers this run._

## B-tier notes

- **SPY** (69): bias short, MTF -0.80, primary prior_low.
  - **TEST: 15:45 flatten** — under the paper-test variant, any open position would be closed at 15:45 ET (not a production default).
- **TSLA** (67): bias long, MTF 0.80, primary prior_high.
  - **TEST: 15:45 flatten** — under the paper-test variant, any open position would be closed at 15:45 ET (not a production default).
- **AAPL** (64): bias neutral, MTF -0.10, primary pm_low.
  - **TEST: 15:45 flatten** — under the paper-test variant, any open position would be closed at 15:45 ET (not a production default).
- **NVDA** (62): bias short, MTF -0.80, primary prior_low.
  - **TEST: 15:45 flatten** — under the paper-test variant, any open position would be closed at 15:45 ET (not a production default).
- **META** (57): bias short, MTF -0.80, primary prior_low.
  - **TEST: 15:45 flatten** — under the paper-test variant, any open position would be closed at 15:45 ET (not a production default).
- **QQQ** (52): bias neutral, MTF -0.10, primary prior_high.
  - **TEST: 15:45 flatten** — under the paper-test variant, any open position would be closed at 15:45 ET (not a production default).

## Readiness score

40% MTF |align| + 20% ATR expansion + 20% PM RVOL (capped at 2.0) + 20% proximity to level (full credit within 0 ATR, zero at ≥2 ATR). A≥70, B≥50, else C.
