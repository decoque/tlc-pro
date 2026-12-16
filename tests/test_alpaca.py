from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from tlc import alpaca as al
from tlc.scan import format_markdown, run_scan

NY = ZoneInfo("America/New_York")


class FakeResp:
    def __init__(self, status=200, payload=None, headers=None):
        self.status_code = status
        self._p = payload or {}
        self.headers = headers or {}

    def json(self):
        return self._p


class FakeSession:
    """Scripted responses; records params (never headers/secrets)."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append(dict(params))
        assert headers and "APCA-API-KEY-ID" in headers
        item = self.script.pop(0)
        return item(params) if callable(item) else item


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY_ID", "k")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "s")
    monkeypatch.setattr(al.time, "sleep", lambda *_: None)


def _bar(day: str, hm: str, v: float, price=100.0):
    # day/hm are NY wall-clock
    ts = pd.Timestamp(f"{day} {hm}", tz=NY).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"t": ts, "o": price, "h": price + 1, "l": price - 1, "c": price + 0.5, "v": v}


def _hist_days(n=6, start=2):
    """n prior weekdays (Nov 2026) with 3 PM bars of 100 vol each, one post-cutoff bar of 1000."""
    out = []
    for d in range(start, start + n):
        day = f"2026-11-{d:02d}"
        out += [_bar(day, "04:00", 100), _bar(day, "05:00", 100), _bar(day, "08:00", 100), _bar(day, "09:00", 1000)]
    return out


def test_pagination_and_multi_symbol():
    p1 = {"bars": {"A": [_bar("2026-11-19", "04:00", 5)]}, "next_page_token": "tok"}
    p2 = {"bars": {"A": [_bar("2026-11-19", "04:01", 7)], "B": [_bar("2026-11-19", "04:00", 1)]}, "next_page_token": None}
    s = FakeSession([FakeResp(200, p1), FakeResp(200, p2)])
    out = al.fetch_bars(["A", "B"], datetime(2026, 11, 19, 4, tzinfo=NY), datetime(2026, 11, 19, 9, tzinfo=NY), session=s)
    assert len(s.calls) == 2
    assert s.calls[0]["symbols"] == "A,B" and "page_token" not in s.calls[0]
    assert s.calls[1]["page_token"] == "tok"
    assert list(out["A"]["volume"]) == [5.0, 7.0]
    assert out["B"]["volume"].iloc[0] == 1.0


def test_retry_on_429_then_ok():
    s = FakeSession([FakeResp(429), FakeResp(200, {"bars": {"A": [_bar("2026-11-19", "04:00", 5)]}})])
    out = al.fetch_bars(["A"], datetime(2026, 11, 19, 4, tzinfo=NY), datetime(2026, 11, 19, 9, tzinfo=NY), session=s)
    assert len(s.calls) == 2 and "A" in out


def test_http_error_raises_without_secrets():
    s = FakeSession([FakeResp(403, {"message": "subscription does not permit querying recent SIP data"})])
    with pytest.raises(al.AlpacaError) as e:
        al.fetch_bars(["A"], datetime(2026, 11, 19, 4, tzinfo=NY), datetime(2026, 11, 19, 9, tzinfo=NY), session=s)
    assert "403" in str(e.value) and "s" != str(e.value)


def test_compute_pm_stats_same_clock_window():
    rows = _hist_days() + [_bar("2026-11-19", "04:00", 300, 50), _bar("2026-11-19", "06:00", 300, 52),
                           _bar("2026-11-19", "09:20", 9999, 60)]
    df = pd.DataFrame(rows)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("t"), utc=True))
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    # cutoff 08:34 -> hist = 04:00,05:00,08:00 = 300/day; the 09:00 bar is excluded
    st = al.compute_pm_stats("X", df, date(2026, 11, 19), 8 * 60 + 34)
    assert st.volume == 600  # 09:20 bar excluded by cutoff
    assert st.avg_hist_volume == 300 and st.hist_days == 6
    assert st.rvol == pytest.approx(2.0)
    assert st.high == 53 and st.low == 49 and st.last == pytest.approx(52.5)
    # cutoff clamps at 09:30 and includes 09:20 + 09:00 bars
    st2 = al.compute_pm_stats("X", df, date(2026, 11, 19), 11 * 60)
    assert st2.volume == 600 + 9999 and st2.avg_hist_volume == 1300


def test_rvol_none_with_short_history():
    rows = _hist_days(n=2) + [_bar("2026-11-19", "04:00", 300)]
    df = pd.DataFrame(rows)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("t"), utc=True))
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    st = al.compute_pm_stats("X", df, date(2026, 11, 19), 9 * 60)
    assert st.rvol is None and st.volume == 300


def test_fetch_pm_batch_sip_end_is_delayed():
    now = datetime(2026, 11, 19, 8, 50, tzinfo=NY)
    bars = _hist_days() + [_bar("2026-11-19", "04:30", 250)]
    s = FakeSession([FakeResp(200, {"bars": {"X": bars}})])
    b = al.fetch_pm_batch(["X"], now=now, session=s)
    assert b.source == "alpaca-sip" and s.calls[0]["feed"] == "sip"
    assert s.calls[0]["end"] == "2026-11-19T13:34:00Z"  # 08:34 ET
    assert b.cutoff_ny == "08:34" and b.delayed and b.notes
    assert b.stats["X"].volume == 250


def test_fetch_pm_batch_falls_back_to_iex():
    now = datetime(2026, 11, 19, 8, 50, tzinfo=NY)
    bars = _hist_days() + [_bar("2026-11-19", "04:30", 250)]
    s = FakeSession([FakeResp(403, {"message": "no sip"}), FakeResp(200, {"bars": {"X": bars}})])
    b = al.fetch_pm_batch(["X"], now=now, session=s)
    assert b.source == "alpaca-iex" and [c["feed"] for c in s.calls] == ["sip", "iex"]
    assert "sip: HTTP 403" in b.error


def test_fetch_pm_batch_all_fail_returns_empty_not_raise():
    s = FakeSession([FakeResp(403, {"message": "x"}), FakeResp(401, {"message": "y"})])
    b = al.fetch_pm_batch(["X"], now=datetime(2026, 11, 19, 8, 50, tzinfo=NY), session=s)
    assert b.stats == {} and b.source == "" and "iex" in b.error


def test_no_keys(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY_ID")
    b = al.fetch_pm_batch(["X"], now=datetime(2026, 11, 19, 8, 50, tzinfo=NY))
    assert b.stats == {} and "not set" in b.error


def test_run_scan_uses_yahoo_fallback_when_alpaca_empty(monkeypatch):
    import tlc.scan as sc

    seen = {}

    def fake_scan_ticker(t, cfg=None, pm=None, **kw):
        seen[t] = pm
        return sc.ScanRow(ticker=t, ok=True, pm_source="yahoo" if pm is None else pm.source)

    monkeypatch.setattr(sc, "scan_ticker", fake_scan_ticker)
    monkeypatch.setattr(sc, "fetch_pm_batch", lambda *a, **k: al.PMBatch(error="sip: HTTP 403; iex: HTTP 500"))
    payload = run_scan(["AAA"], now=datetime(2026, 11, 19, 8, 50, tzinfo=NY))
    assert seen["AAA"] is None
    assert payload["pm_data"]["source"] == "yahoo (fallback)"
    md = format_markdown(payload)
    assert "Yahoo (fallback)" in md and "HTTP 403" in md


def test_run_scan_passes_alpaca_stats_and_reports_source(monkeypatch):
    import tlc.scan as sc

    st = al.PMStats("AAA", "2026-11-19", 1000.0, 11.0, 9.0, 10.0, 5, "08:34", 500.0, 10, 2.0)
    batch = al.PMBatch(stats={"AAA": st}, source="alpaca-sip", feed="sip", cutoff_ny="08:34",
                       session_date="2026-11-19", delayed=True, notes=["SIP is delayed 15 min"])
    monkeypatch.setattr(sc, "fetch_pm_batch", lambda *a, **k: batch)
    monkeypatch.setattr(
        sc, "scan_ticker",
        lambda t, cfg=None, pm=None, **kw: sc.ScanRow(ticker=t, ok=True, pm_source=pm.source, pm_rvol=pm.rvol, pm_volume=pm.volume),
    )
    payload = run_scan(["AAA"], now=datetime(2026, 11, 19, 8, 50, tzinfo=NY))
    assert payload["results"][0]["pm_rvol"] == 2.0
    md = format_markdown(payload)
    assert "Alpaca SIP" in md and "through 08:34 ET" in md and "alpaca-sip" in md
