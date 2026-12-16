from __future__ import annotations

import pandas as pd
import pytest

from tlc.scan import (
    A_TIER_MAX_DIST_ATR,
    BIG_GAP_UP_PCT,
    _daily_session_index,
    apply_tier_rules,
    build_break_plan,
    is_big_gap_up,
    resolve_prior_session,
)

TZ = "America/New_York"


def _d(x: str) -> pd.Timestamp:
    return pd.Timestamp(x).tz_localize(TZ)


def test_a_tier_downgraded_when_level_far():
    # Dec 15 MSFT: A-tier with dist 6.36
    tier, note = apply_tier_rules("A", 6.364)
    assert tier == "B"
    assert "6.36" in note
    assert apply_tier_rules("A", A_TIER_MAX_DIST_ATR) == ("A", None)
    assert apply_tier_rules("A", 1.0) == ("A", None)
    assert apply_tier_rules("B", 6.0) == ("B", None)
    assert apply_tier_rules("A", None) == ("A", None)


def test_big_gap_up_dec16_amd():
    # Dec 16 AMD pre-market: 443.50 vs prior close 415.79 (+6.66%), prior high 426.25
    assert is_big_gap_up(443.50, 415.79, 426.25)
    # Dec 16 NVDA +1.99%, below prior high
    assert not is_big_gap_up(121.59, 119.22, 123.57)
    # big % but not above prior high
    assert not is_big_gap_up(100.0 * 1.05, 100.0, 106.0)
    # above prior high but small gap
    assert not is_big_gap_up(102.0, 100.0, 101.0)
    assert BIG_GAP_UP_PCT == 3.0


def test_daily_index_utc_midnight_keeps_session_date():
    idx = pd.DatetimeIndex(["2026-12-14", "2026-12-15", "2026-12-16"], tz="UTC")
    df = pd.DataFrame({"open": [1, 2, 3], "high": [1, 2, 3], "low": [1, 2, 3], "close": [1, 2, 3]}, index=idx)
    out = _daily_session_index(df, TZ)
    assert [t.date().isoformat() for t in out.index] == ["2026-12-14", "2026-12-15", "2026-12-16"]
    naive = df.copy()
    naive.index = naive.index.tz_localize(None)
    out2 = _daily_session_index(naive, TZ)
    assert [t.date().isoformat() for t in out2.index] == ["2026-12-14", "2026-12-15", "2026-12-16"]


def test_prior_session_by_mode():
    dates = pd.DatetimeIndex([_d(x) for x in ["2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16"]])
    # pre-market Wed: latest RTH day is Tue 15 -> prior session Tue 15
    prior, up = resolve_prior_session(dates[:-1], _d("2026-12-15"), [_d("2026-12-16")], None, TZ, "premarket")
    assert up and prior == _d("2026-12-15")
    # RTH Wed: prior session Tue 15 (not today)
    prior, up = resolve_prior_session(dates, _d("2026-12-16"), [_d("2026-12-16")], None, TZ, "rth")
    assert not up and prior == _d("2026-12-15")
    # weekend: prior session is the last completed session, Wed 16
    prior, up = resolve_prior_session(dates, _d("2026-12-16"), [_d("2026-12-16")], None, TZ, "closed")
    assert up and prior == _d("2026-12-16")


def test_plan_rules_unchanged():
    p = build_break_plan("long", 448.87, 2.411, "pm_high")
    assert p.entry == pytest.approx(448.87 + 0.1 * 2.411)
    assert p.stop == pytest.approx(p.entry - 1.5 * 2.411)
    assert p.t1 == pytest.approx(p.entry + 2.0 * 2.411)
    assert p.t2 == pytest.approx(p.entry + 3.5 * 2.411)
