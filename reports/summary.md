# TLC Pro Phase 1 — Backtest Summary

## Trade rules

- Entry on **retest confirmation** after a filtered breakout (not raw B-BO/S-BO).
- Stop 1.5 ATR / T1 2.0 ATR / T2 3.5 ATR from breakout bar (Pine levels).
- **50% off at T1**, stop → breakeven, remainder to T2 or stop.
- Same-bar ambiguity: **stop first**.
- One position per ticker; no fees/slippage; results in **R-multiples**.

## Overall

- Trades: **136**
- Win rate: **45.6%**
- Avg R / expectancy: **0.132**
- Profit factor: **1.245**
- Max drawdown (R): **-15.841**
- Long / short: **120** / **16**
- Total R: **17.899**

## Per ticker

```
ticker  trades  win_rate     avg_r  expectancy_r  profit_factor  max_dd_r  long_trades  short_trades  long_avg_r  short_avg_r   total_r  t1_hits  t2_hits  stops
   SPY      15  0.333333 -0.222222     -0.222222       0.666667 -9.156188           12             3   -0.500000     0.888889 -3.333333        2        2     13
   QQQ      13  0.384615  1.021049      1.021049       2.659205 -6.207444            9             4    1.514969    -0.090269 13.273643        4        2     11
  AAPL      21  0.476190  0.019326      0.019326       1.036894 -5.614196           21             0    0.019326          NaN  0.405839        8        4     17
  NVDA      12  0.333333 -0.222222     -0.222222       0.666667 -5.607557            7             5   -0.071429    -0.433333 -2.666667        3        2     10
  TSLA      31  0.709677  0.564767      0.564767       3.149117 -5.268388           31             0    0.564767          NaN 17.507787        3        3     28
   AMD      12  0.333333 -0.222222     -0.222222       0.666667 -5.441901           10             2   -0.066667    -1.000000 -2.666667        3        2     10
  META      23  0.434783  0.045433      0.045433       1.080382 -6.007228           21             2   -0.198757     2.609430  1.044965        6        3     20
  MSFT       9  0.222222 -0.629630     -0.629630       0.190476 -6.673198            9             0   -0.629630          NaN -5.666667        2        0      9
```

## Options filter ablation

```
         scenario  trades  win_rate    avg_r  expectancy_r  profit_factor   max_dd_r  long_trades  short_trades  long_avg_r  short_avg_r   total_r  t1_hits  t2_hits  stops
         baseline     136  0.455882 0.131610      0.131610       1.244699 -15.840826          120            16    0.121176     0.209861 17.898902       31       18    118
 no_atr_expansion     239  0.405858 0.009901      0.009901       1.017047 -25.166167          187            52    0.011384     0.004566  2.366246       67       42    197
    no_tod_filter     285  0.417544 0.064312      0.064312       1.114010 -18.942869          230            55    0.137714    -0.242641 18.329035       67       45    240
    no_min_target     136  0.455882 0.131610      0.131610       1.244699 -15.840826          120            16    0.121176     0.209861 17.898902       31       18    118
           no_mtf     427  0.494145 0.188256      0.188256       1.378397 -23.484043          222           205    0.052310     0.335476 80.385524      122       73    354
stricter_mtf_0.75      89  0.471910 0.200156      0.200156       1.379020 -12.597632           80             9    0.241929    -0.171152 17.813917       19       11     78
```

## Caveats

- yfinance 5m history is capped near ~60 days — small sample.
- Resampled MTF EMAs approximate `request.security` (no lookahead via HTF shift).
- Indicator warm-up and Yahoo gaps can differ from TradingView feeds.
- No costs; intraday OHLC pathing is incomplete — stop-first is conservative.
- Filter ablation on a short window risks overfitting noise.
