# Pine ↔ Python parity notes

The Python package `tlc` mirrors `pine/tlc_pro_phase1.pine` as closely as practical on bar-close logic. Places that cannot match TradingView exactly:

| Area | Pine | Python | Impact |
|------|------|--------|--------|
| Data feed | TradingView symbol feed | yfinance / CSV | OHLC and volume differ; signals will not tick-match |
| `request.security` | Native HTF on the symbol | Resample base TF → 15m/60m/D, EMA align, **shift(1)** then ffill | Matches `lookahead_off` intent; bar alignment can differ near session edges |
| EMA / RSI / ATR seed | Pine’s internal seeding | pandas `ewm` | First ~2× length bars can diverge slightly |
| `ta.vwap` | Chart/session settings | Reset each America/New_York calendar day | Intraday RTH CSVs should align; 24h feeds differ |
| `barstate.isconfirmed` | Realtime vs historical | Every historical bar treated as confirmed | Live streaming not modeled |
| Pivot plot offset | `plotshape(..., offset=-3)` | Value stored on confirmation bar (Pine series behavior) | Visual offset only; level logic matches confirmation timing |
| Scoring | “Approximate TLC Scoring” in Pine | Same formulas | Intentionally approximate in both |
| Min target filter | Compares input `t1_atr` vs `min_t1_atr` | Same (config-level, not live ATR$) | With defaults (2.0 ≥ 2.0) the filter is always on/pass |
| Alerts | `alertcondition` | `bull_break` / `bear_break` / `entry_signal` columns | READY alert timing: Python exposes retest as `entry_signal` |

**No lookahead:** pivots confirm only after `pivot_right` bars; HTF features use completed bars only (`shift(1)`).
