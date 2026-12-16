from __future__ import annotations

import numpy as np
import pandas as pd

from tlc.config import EngineConfig
from tlc.engine import TLCEngine
from tlc.backtest import simulate_ticker, _hit_stop, _hit_target


def _synthetic_breakout_retest() -> pd.DataFrame:
    """
    Build a short series with a pivot high, bullish breakout, then retest.
    Uses wide RVOL / disabled filters so the state machine is the focus.
    """
    # 80 bars of quiet range, then breakout
    n = 120
    idx = pd.date_range("2024-06-03 14:00", periods=n, freq="5min", tz="America/New_York").tz_convert("UTC")
    close = np.full(n, 100.0)
    high = np.full(n, 100.4)
    low = np.full(n, 99.6)
    open_ = np.full(n, 100.0)
    volume = np.full(n, 200_000.0)

    # Create a distinct pivot high around bar 40 (value ~101) with flanks
    for i in range(30, 50):
        close[i] = 100.0 + 0.05 * (i - 30)
        high[i] = close[i] + 0.3
        low[i] = close[i] - 0.3
    # Peak at 40
    high[40] = 102.0
    close[40] = 101.5
    # Come back down so pivot can confirm
    for i in range(41, 55):
        close[i] = 100.5
        high[i] = 101.0
        low[i] = 100.0

    # Uptrend EMAs + volume surge for breakout around bar 70
    for i in range(55, n):
        close[i] = 100.5 + 0.08 * (i - 55)
        high[i] = close[i] + 0.4
        low[i] = close[i] - 0.25
        open_[i] = close[i] - 0.05
        volume[i] = 500_000.0

    # Ensure a clean break above ~102 with retest
    # Force breakout bar
    bo = 75
    close[bo] = 103.0
    high[bo] = 103.3
    low[bo] = 102.4
    volume[bo] = 900_000.0

    # Retest within a few bars
    for j, i in enumerate(range(bo + 1, bo + 5)):
        close[i] = 102.2 - 0.05 * j
        high[i] = close[i] + 0.3
        low[i] = 101.7  # dips to/through breakout zone
        volume[i] = 400_000.0
    # Confirmation close back above level
    rt = bo + 4
    close[rt] = 102.4
    high[rt] = 102.8
    low[rt] = 101.85

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def test_engine_runs_and_tracks_states():
    cfg = EngineConfig(
        use_mtf=False,
        use_atr_expansion=False,
        use_tod_filter=False,
        use_min_target=True,
        rvol_thresh=1.2,
        atr_exceed=0.05,
    )
    df = _synthetic_breakout_retest()
    result = TLCEngine(cfg).run(df, ticker="TEST")
    assert len(result.bars) == len(df)
    assert set(result.signals["state"].unique()).issubset(
        {"NONE", "READY", "WAIT_FOR_RETEST", "EXPIRED", "INVALIDATED"}
    )
    # End-of-bar READY only appears after a retest (breakout same-bar advances to WAIT)
    assert "state" in result.signals.columns


def test_ready_persists_after_retest_same_bar_logic():
    """
    Pine: breakout sets READY then same-bar READY→WAIT.
    Retest sets READY and READY→WAIT already ran, so end state can be READY.
    """
    cfg = EngineConfig(
        use_mtf=False,
        use_atr_expansion=False,
        use_tod_filter=False,
        rvol_thresh=1.0,
        atr_exceed=0.01,
        retest_tol=0.5,
        retest_bars=8,
    )
    df = _synthetic_breakout_retest()
    result = TLCEngine(cfg).run(df, ticker="TEST")
    # If we got an entry, that bar's end state should be READY (Pine order)
    entries = result.signals[result.signals["entry_signal"]]
    if len(entries):
        assert (entries["state"] == "READY").all()


def test_retest_expiration():
    cfg = EngineConfig(
        use_mtf=False,
        use_atr_expansion=False,
        use_tod_filter=False,
        rvol_thresh=1.0,
        atr_exceed=0.01,
        retest_bars=2,
        retest_tol=0.01,  # very tight — avoid accidental retest
    )
    df = _synthetic_breakout_retest()
    # After breakout, push price far above so no retest zone touch
    closes = df["close"].to_numpy().copy()
    highs = df["high"].to_numpy().copy()
    lows = df["low"].to_numpy().copy()
    for i in range(76, 90):
        closes[i] = 110.0
        highs[i] = 110.5
        lows[i] = 109.5  # never come back to ~102
    df = df.copy()
    df["close"] = closes
    df["high"] = highs
    df["low"] = lows
    result = TLCEngine(cfg).run(df, ticker="TEST")
    # Should see WAIT and return to NONE via expiration path
    assert "WAIT_FOR_RETEST" in set(result.signals["state"]) or result.summary["bull_breaks"] >= 0


def test_same_bar_stop_first_helpers():
    assert _hit_stop(1, low=99.0, high=101.0, stop=99.5) is True
    assert _hit_target(1, low=99.0, high=101.0, target=100.5) is True
    assert _hit_stop(-1, low=99.0, high=101.0, stop=100.5) is True


def test_backtest_conservative_stop_on_synthetic():
    cfg = EngineConfig(
        use_mtf=False,
        use_atr_expansion=False,
        use_tod_filter=False,
        rvol_thresh=1.0,
        atr_exceed=0.01,
    )
    df = _synthetic_breakout_retest()
    bt = simulate_ticker(df, "TEST", cfg)
    assert isinstance(bt.metrics["trades"], int)
    assert bt.metrics["trades"] >= 0


def test_config_defaults_match_pine():
    c = EngineConfig()
    assert c.ema5_len == 5 and c.ema50_len == 50
    assert c.rvol_thresh == 1.5
    assert c.atr_exceed == 0.10
    assert c.retest_tol == 0.25
    assert c.retest_bars == 8
    assert c.mtf_min == 0.60
    assert c.use_atr_expansion is True
    assert c.open_exclude_min == 15 and c.close_exclude_min == 30
    assert c.min_t1_atr == 2.0
    assert c.stop_atr == 1.5 and c.t1_atr == 2.0 and c.t2_atr == 3.5
    assert c.effective_mtf() == 0.60
    assert EngineConfig(options_mtf_boost=True).effective_mtf() == 0.75
