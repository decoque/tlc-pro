from __future__ import annotations

import numpy as np
import pandas as pd

from tlc.indicators import align_emas, atr, ema, pivot_high, pivot_low, rsi, rvol


def _series(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02 14:30", periods=n, freq="5min", tz="UTC")
    close = 100 + np.cumsum(rng.normal(0, 0.4, n))
    high = close + rng.uniform(0.05, 0.5, n)
    low = close - rng.uniform(0.05, 0.5, n)
    open_ = close + rng.normal(0, 0.1, n)
    volume = rng.integers(100_000, 500_000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def test_ema_tracks_level():
    s = pd.Series([1.0] * 30)
    assert abs(ema(s, 5).iloc[-1] - 1.0) < 1e-9


def test_rsi_bounds():
    df = _series()
    r = rsi(df["close"], 14)
    valid = r.dropna()
    assert valid.min() >= 0
    assert valid.max() <= 100


def test_atr_positive():
    df = _series()
    a = atr(df["high"], df["low"], df["close"], 14).dropna()
    assert (a > 0).all()


def test_rvol_mean_near_one_on_flat_volume():
    vol = pd.Series([1000.0] * 40)
    rv = rvol(vol, 20)
    assert abs(rv.iloc[-1] - 1.0) < 1e-9


def test_align_emas():
    assert align_emas(3, 2, 1) == 1
    assert align_emas(1, 2, 3) == -1
    assert align_emas(2, 3, 1) == 0
    assert align_emas(float("nan"), 2, 1) == 0


def test_pivot_high_no_lookahead():
    # Clear peak at index 10; confirm only at index 13 (right=3) — no lookahead
    high = pd.Series([1, 1, 1, 1, 1, 1, 1, 2, 3, 5, 10, 4, 3, 2, 1, 1, 1], dtype=float)
    ph = pivot_high(high, 3, 3)
    assert np.isnan(ph.iloc[10]), "pivot must not appear on the peak bar itself"
    assert ph.iloc[13] == 10.0
    assert not (ph.iloc[:13] == 10.0).any()


def test_pivot_low_confirms_after_right_bars():
    low = pd.Series([5, 5, 5, 5, 4, 3, 1, 3, 4, 5, 5, 5], dtype=float)
    pl = pivot_low(low, 3, 3)
    # pivot at index 6 (value 1), confirms at 9
    assert pl.iloc[9] == 1.0
    assert np.isnan(pl.iloc[6])
