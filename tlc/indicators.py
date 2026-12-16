from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, length: int) -> pd.Series:
    """Pine-compatible EMA (ewm span=length, adjust=False)."""
    return series.ewm(span=length, adjust=False).mean()


def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    """RSI using Wilder / Pine RMA smoothing (alpha = 1/length)."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    """ATR via RMA of true range (Pine ta.atr)."""
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def session_vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    index: pd.DatetimeIndex,
    tz: str = "America/New_York",
) -> pd.Series:
    """VWAP reset each calendar day in `tz` (Pine ta.vwap session behavior)."""
    typical = (high + low + close) / 3.0
    pv = typical * volume
    if getattr(index, "tz", None) is not None:
        day_key = pd.Series(index.tz_convert(tz).date, index=index)
    else:
        day_key = pd.Series(index.date, index=index)
    cum_pv = pv.groupby(day_key.values).cumsum()
    cum_vol = volume.groupby(day_key.values).cumsum().replace(0, np.nan)
    return cum_pv / cum_vol


def rvol(volume: pd.Series, length: int = 20) -> pd.Series:
    """Relative volume vs SMA(volume, length)."""
    avg = volume.rolling(length, min_periods=1).mean()
    return volume / avg.replace(0, np.nan)


def pivot_high(high: pd.Series, left: int = 3, right: int = 3) -> pd.Series:
    """
    Pine ta.pivothigh: value appears on the confirmation bar (index i),
    equal to high[i - right], only after `right` bars have closed.
    No lookahead into future bars beyond the confirmation point.
    """
    n = len(high)
    out = np.full(n, np.nan)
    values = high.to_numpy(dtype=float)
    for i in range(left + right, n):
        pivot_i = i - right
        window = values[pivot_i - left : pivot_i + right + 1]
        center = values[pivot_i]
        if np.isnan(center):
            continue
        if center >= np.nanmax(window):
            out[i] = center
    return pd.Series(out, index=high.index, name="pivot_high")


def pivot_low(low: pd.Series, left: int = 3, right: int = 3) -> pd.Series:
    """Pine ta.pivotlow — confirmed after `right` bars, no lookahead."""
    n = len(low)
    out = np.full(n, np.nan)
    values = low.to_numpy(dtype=float)
    for i in range(left + right, n):
        pivot_i = i - right
        window = values[pivot_i - left : pivot_i + right + 1]
        center = values[pivot_i]
        if np.isnan(center):
            continue
        if center <= np.nanmin(window):
            out[i] = center
    return pd.Series(out, index=low.index, name="pivot_low")


def align_emas(e5: float, e10: float, e20: float) -> int:
    """Pine f_align: +1 bull stack, -1 bear stack, else 0."""
    if any(x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x) for x in (e5, e10, e20)):
        return 0
    if e5 > e10 and e10 > e20:
        return 1
    if e5 < e10 and e10 < e20:
        return -1
    return 0


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample OHLCV to a higher timeframe (label = right edge / bar close)."""
    ohlc = df.resample(rule, label="right", closed="right").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    return ohlc.dropna(subset=["close"])
