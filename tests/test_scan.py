from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from tlc.scan import (
    BreakPlan,
    build_break_plan,
    classify_bias,
    load_watchlist,
    nearest_level,
    readiness_score,
    resolve_as_of,
    tier_from_score,
)

NY = ZoneInfo("America/New_York")


def test_long_break_plan_math():
    plan = build_break_plan("long", level=100.0, atr=2.0, level_name="prior_high")
    assert plan.entry == pytest.approx(100.0 + 0.10 * 2.0)
    assert plan.stop == pytest.approx(plan.entry - 1.5 * 2.0)
    assert plan.t1 == pytest.approx(plan.entry + 2.0 * 2.0)
    assert plan.t2 == pytest.approx(plan.entry + 3.5 * 2.0)
    assert plan.risk == pytest.approx(3.0)
    assert plan.rr_t1 == pytest.approx(2.0 / 1.5)
    assert plan.rr_t2 == pytest.approx(3.5 / 1.5)
    assert plan.min_target_ok is True


def test_short_break_plan_mirrored():
    plan = build_break_plan("short", level=50.0, atr=1.0, level_name="pm_low")
    assert plan.entry == pytest.approx(50.0 - 0.10)
    assert plan.stop == pytest.approx(plan.entry + 1.5)
    assert plan.t1 == pytest.approx(plan.entry - 2.0)
    assert plan.t2 == pytest.approx(plan.entry - 3.5)
    assert plan.rr_t1 == pytest.approx(2.0 / 1.5)


def test_min_target_fail_when_t1_below_threshold():
    plan = build_break_plan(
        "long",
        level=10.0,
        atr=1.0,
        t1_atr=1.5,
        min_t1_atr=2.0,
        use_min_target=True,
    )
    assert plan.min_target_ok is False


def test_readiness_score_bounds_and_weights():
    # Full credit: |align|=1, expanding, rvol>=2, dist=0
    s = readiness_score(1.0, True, 2.0, 0.0)
    assert s == pytest.approx(100.0)
    # Zero-ish
    s0 = readiness_score(0.0, False, 0.0, 2.0)
    assert s0 == pytest.approx(0.0)
    # Half MTF only
    s_mtf = readiness_score(0.5, False, 0.0, 2.0)
    assert s_mtf == pytest.approx(20.0)


def test_tier_and_bias():
    assert tier_from_score(70) == "A"
    assert tier_from_score(50) == "B"
    assert tier_from_score(49.9) == "C"
    assert classify_bias(0.7) == "long"
    assert classify_bias(-0.7) == "short"
    assert classify_bias(0.1) == "neutral"
    assert classify_bias(0.2, dir5=1) == "long"


def test_nearest_level():
    name, lvl, dist = nearest_level(100.0, {"prior_high": 102.0, "prior_low": 97.0})
    assert name == "prior_high"
    assert lvl == 102.0
    assert dist == pytest.approx(2.0)


def test_resolve_as_of_modes():
    pre = resolve_as_of(datetime(2024, 6, 3, 8, 45, tzinfo=NY))
    assert pre["mode"] == "premarket"
    assert pre["is_premarket_window"] is True
    closed = resolve_as_of(datetime(2024, 6, 8, 19, 0, tzinfo=NY))  # Saturday
    assert closed["mode"] == "closed"
    rth = resolve_as_of(datetime(2024, 6, 3, 11, 0, tzinfo=NY))
    assert rth["mode"] == "rth"


def test_load_watchlist_file(tmp_path):
    f = tmp_path / "wl.txt"
    f.write_text("# comment\nSPY, QQQ\nAAPL\n", encoding="utf-8")
    assert load_watchlist(None, str(f)) == ["SPY", "QQQ", "AAPL"]
    assert load_watchlist(["MSFT"], str(f)) == ["SPY", "QQQ", "AAPL", "MSFT"]


def test_break_plan_rejects_bad_atr():
    with pytest.raises(ValueError):
        build_break_plan("long", 100.0, atr=0.0)


def test_format_markdown_mentions_1545_test():
    from tlc.scan import TEST_1545_NOTE, format_markdown

    payload = {
        "meta": {
            "session_date": "2026-11-16",
            "label": "test",
            "mode": "closed",
        },
        "config": {
            "mtf_min": 0.6,
            "atr_exceed": 0.1,
            "stop_atr": 1.5,
            "t1_atr": 2.0,
            "t2_atr": 3.5,
            "rvol_thresh_live": 1.5,
            "open_exclude_min": 15,
        },
        "results": [
            {
                "ticker": "AMD",
                "tier": "A",
                "readiness": 80.0,
                "bias": "short",
                "setup_today": True,
                "align_score": -1.0,
                "atr_expanding": True,
                "gap_pct": 0.0,
                "pm_rvol": None,
                "dist_atr": 1.0,
                "primary_level": "prior_low",
                "note": "",
                "plan_blurb": "AMD plan. " + TEST_1545_NOTE,
            }
        ],
        "skipped": [],
    }
    md = format_markdown(payload)
    assert "TEST: 15:45 flatten" in md
