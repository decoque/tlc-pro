from __future__ import annotations

from pathlib import Path

import pandas as pd

from tlc.backtest import Trade
from tlc.papertest import (
    LOG_COLUMNS,
    _pair_trades,
    _trade_key,
    format_summary,
    summarize,
    upsert_rows,
)
from tlc.scan import TEST_1545_NOTE, _plan_blurb, build_break_plan


def test_scan_plan_includes_1545_test_note():
    plans = [build_break_plan("long", 100.0, 1.0, level_name="prior_high")]
    blurb = _plan_blurb("SPY", "long", "prior_high", plans, setup_today=True)
    assert "TEST: 15:45 flatten" in blurb
    assert "15:45 ET" in TEST_1545_NOTE


def test_pair_trades_matches_entry():
    ts = pd.Timestamp("2026-11-14 15:00:00", tz="UTC")
    b = Trade(
        ticker="SPY",
        direction=1,
        entry_time=ts,
        entry_price=100.0,
        stop=98.0,
        t1=102.0,
        t2=104.0,
        risk=2.0,
        exit_time=ts + pd.Timedelta(minutes=30),
        exit_price=101.0,
        pnl_r=0.5,
        outcome="t2",
    )
    t = Trade(
        ticker="SPY",
        direction=1,
        entry_time=ts,
        entry_price=100.0,
        stop=98.0,
        t1=102.0,
        t2=104.0,
        risk=2.0,
        exit_time=ts + pd.Timedelta(minutes=15),
        exit_price=100.5,
        pnl_r=0.25,
        outcome="time_stop",
    )
    pairs = _pair_trades([b], [t])
    assert len(pairs) == 1
    assert pairs[0][1].outcome == "time_stop"


def test_upsert_idempotent(tmp_path: Path):
    path = tmp_path / "papertest_1545.csv"
    row = {c: None for c in LOG_COLUMNS}
    row.update(
        {
            "session_date": "2026-11-14",
            "ticker": "SPY",
            "direction": "long",
            "entry_time": "2026-11-14T15:00:00+00:00",
            "entry_price": 100.0,
            "base_exit_time": "2026-11-14T16:00:00+00:00",
            "base_exit_price": 101.0,
            "base_exit_reason": "t2",
            "base_r": 0.5,
            "test_exit_time": "2026-11-14T15:45:00+00:00",
            "test_exit_price": 100.5,
            "test_exit_reason": "time_stop",
            "test_r": 0.25,
            "delta_r": -0.25,
        }
    )
    upsert_rows(path, [row])
    upsert_rows(path, [{**row, "test_r": 0.3, "delta_r": -0.2}])
    df = pd.read_csv(path)
    assert len(df) == 1
    assert abs(float(df.iloc[0]["test_r"]) - 0.3) < 1e-9


def test_summarize_and_format():
    df = pd.DataFrame(
        [
            {"base_r": 1.0, "test_r": 1.2, "delta_r": 0.2},
            {"base_r": -0.5, "test_r": -0.2, "delta_r": 0.3},
        ]
    )
    s = summarize(df, "day")
    assert s["trades"] == 2
    assert abs(s["delta_total_r"] - 0.5) < 1e-9
    text = format_summary(s, s, "2026-11-14")
    assert "Paper-test 15:45 flatten" in text
    assert "2026-11-14" in text


def test_trade_key_stable():
    k1 = _trade_key("2026-11-14", "AAPL", pd.Timestamp("2026-11-14 14:30:00+00:00"))
    k2 = _trade_key("2026-11-14", "AAPL", pd.Timestamp("2026-11-14 14:30:00+00:00"))
    assert k1 == k2
