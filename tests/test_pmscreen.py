from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from tlc import pmscreen as ps
from tlc import scan

NY = ZoneInfo("America/New_York")


def _asset(sym, name, exch="NASDAQ", tradable=True, status="active"):
    return {"symbol": sym, "name": name, "exchange": exch, "tradable": tradable, "status": status}


def test_universe_filters_funds_preferreds_otc():
    assets = [
        _asset("AMD", "Advanced Micro Devices, Inc. Common Stock"),
        _asset("XENE", "Xenon Pharmaceuticals Inc. Common Shares"),
        _asset("ARM", "Arm Holdings plc American Depositary Shares"),
        _asset("BRK.B", "BERKSHIRE HATHAWAY Class B", "NYSE"),
        _asset("DLR", "Digital Realty Trust, Inc.", "NYSE"),
        _asset("SOXL", "Direxion Daily Semiconductor Bull 3X ETF", "ARCA"),
        _asset("SPY", "State Street SPDR S&P 500 ETF Trust", "ARCA"),
        _asset("GLD", "SPDR Gold Trust, SPDR Gold Shares", "ARCA"),
        _asset("PHYS", "Sprott Physical Gold Trust", "ARCA"),
        _asset("XYZ.PRA", "Some Corp 7% Series A Preferred Stock", "NYSE"),
        _asset("ABCW", "Abc Corp Warrant", "NASDAQ"),
        _asset("OTCX", "OTC Co Common Stock", "OTC"),
        _asset("NOTR", "Not Tradable Common Stock", tradable=False),
    ]
    u = ps.filter_universe(assets)
    assert set(u) == {"AMD", "XENE", "ARM", "BRK.B", "DLR"}


def test_screen_window():
    # 08:50 ET weekday -> today, through 08:34
    w = ps.resolve_screen_window(datetime(2026, 12, 16, 8, 50, tzinfo=NY))
    assert w["target_date"] == date(2026, 12, 16) and w["cutoff_min"] == 8 * 60 + 34 and w["live_premarket"]
    # mid-session -> full pre-market to 09:30
    w = ps.resolve_screen_window(datetime(2026, 12, 16, 11, 15, tzinfo=NY))
    assert w["cutoff_min"] == 9 * 60 + 30 and not w["live_premarket"]
    # Saturday -> Friday full PM
    w = ps.resolve_screen_window(datetime(2026, 12, 19, 10, 0, tzinfo=NY))
    assert w["target_date"] == date(2026, 12, 18) and w["cutoff_min"] == 9 * 60 + 30
    # weekday 03:00 -> previous weekday
    w = ps.resolve_screen_window(datetime(2026, 12, 14, 3, 0, tzinfo=NY))
    assert w["target_date"] == date(2026, 12, 11)


def _daily(sym_close, vol, days=("2026-12-11", "2026-12-14", "2026-12-15"), high=None):
    return [
        {"t": f"{d}T05:00:00Z", "o": c, "h": high or c * 1.01, "l": c * 0.99, "c": c, "v": vol, "vw": c}
        for d, c in zip(days, sym_close)
    ]


def _pm(prices_vols, day="2026-12-16"):
    out = []
    for i, (p, v) in enumerate(prices_vols):
        hh = 9 + (i * 15) // 60  # 04:00 ET = 09:00 UTC (EST)
        mm = (i * 15) % 60
        out.append({"t": f"{day}T{hh:02d}:{mm:02d}:00Z", "o": p, "h": p * 1.005, "l": p * 0.995, "c": p, "v": v, "vw": p})
    return out


def test_compute_rows_gap_and_volume_ratio():
    universe = {"AAA": "AAA Inc"}
    pm = {"AAA": _pm([(104.0, 10000), (105.0, 20000)])}
    daily = {"AAA": _daily([100.0, 100.0, 100.0], 1_000_000)}
    rows = ps.compute_screen_rows(universe, pm, daily, date(2026, 12, 16), 9 * 60 + 30)
    assert len(rows) == 1
    r = rows[0]
    assert r["gap_pct"] == pytest.approx(5.0)
    assert r["pm_volume"] == 30000
    assert r["prior_close"] == 100.0
    assert r["adv_dollar"] == pytest.approx(100_000_000)
    assert r["pm_dollar_vs_adv"] == pytest.approx((104 * 10000 + 105 * 20000) / 100_000_000)


def test_compute_rows_respects_cutoff_and_ignores_rth_bars():
    universe = {"AAA": "AAA Inc"}
    # bars at 04:00, 04:15, ... ; add a 09:30 ET bar (14:30 UTC) that must be ignored
    bars = _pm([(100.0, 1000)] * 4 + [(110.0, 1000)])
    bars.append({"t": "2026-12-16T14:30:00Z", "o": 90, "h": 90, "l": 90, "c": 90.0, "v": 5_000_000, "vw": 90})
    daily = {"AAA": _daily([100.0, 100.0, 100.0], 1_000_000)}
    full = ps.compute_screen_rows(universe, {"AAA": bars}, daily, date(2026, 12, 16), 9 * 60 + 30)[0]
    assert full["price"] == 110.0 and full["pm_volume"] == 5000
    early = ps.compute_screen_rows(universe, {"AAA": bars}, daily, date(2026, 12, 16), 5 * 60)[0]
    assert early["price"] == 100.0 and early["pm_volume"] == 4000


def _row(t, price, gap, pm_dollar, adv=100e6):
    return {
        "ticker": t, "name": t, "price": price, "prior_close": price / (1 + gap / 100), "gap_pct": gap,
        "pm_volume": pm_dollar / price, "pm_dollar_volume": pm_dollar, "adv_dollar": adv,
        "pm_dollar_vs_adv": pm_dollar / adv,
    }


def test_select_candidates_filters_and_ranks():
    cfg = ps.ScreenConfig()
    rows = [
        _row("UP1", 50, 12.0, 5e6),
        _row("UP2", 50, 6.0, 2e6),
        _row("DN1", 50, -8.0, 3e6),
        _row("VOL", 50, 0.5, 9e6),          # unusual: 9% of ADV
        _row("PENNY", 2.0, 40.0, 5e6),       # price < $5
        _row("ILLIQ", 50, 30.0, 5e6, adv=30e6),  # ADV $ < $50M
        _row("THINPM2", 50, 25.0, 1.5e6),     # PM $ < $2M
        _row("HEILIKE", 340, -5.0, 2.7e6),    # PM $ OK but only ~8K PM shares
        _row("THINPM", 50, 25.0, 0.2e6),     # PM $ < $1M
        _row("MEH", 50, 1.0, 1.5e6),         # nothing qualifies
    ]
    cands, counts = ps.select_candidates(rows, cfg)
    names = [c["ticker"] for c in cands]
    assert names == ["UP1", "DN1", "UP2", "VOL"]
    assert counts["passed_liquidity"] == 4
    assert counts["gap_ups"] == 2 and counts["gap_downs"] == 1 and counts["unusual_volume"] == 2  # VOL and UP1 (5.0% of ADV)
    tags = {c["ticker"]: c["tags"] for c in cands}
    assert tags["VOL"] == ["unusual_volume"]
    assert tags["DN1"] == ["gap_down"]


def test_select_candidates_caps_total():
    cfg = ps.ScreenConfig(top_gap_up=5, top_gap_down=5, top_unusual=5, max_candidates=12)
    rows = [_row(f"U{i}", 50, 4 + i, 3e6) for i in range(7)]
    rows += [_row(f"D{i}", 50, -4 - i, 3e6) for i in range(7)]
    rows += [_row(f"V{i}", 50, 0.2, 6e6 + i * 1e6) for i in range(7)]
    cands, counts = ps.select_candidates(rows, cfg)
    assert counts["picked"] == 15
    assert len(cands) == 12
    assert [c["screen_rank"] for c in cands] == list(range(1, 13))
    scores = [c["screen_score"] for c in cands]
    assert scores == sorted(scores, reverse=True)


def test_run_pm_screen_never_raises(monkeypatch):
    monkeypatch.setattr(ps, "have_keys", lambda: True)

    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setattr(ps, "fetch_assets", boom)
    res = ps.run_pm_screen(now=datetime(2026, 12, 16, 8, 50, tzinfo=NY))
    assert res["ok"] is False and "RuntimeError" in res["error"]


# ---------------------------------------------------------------- scan integration


def _payload_stub(tickers):
    return {
        "meta": {"session_date": "2026-12-16", "label": "t", "mode": "premarket"},
        "config": {"mtf_min": 0.6, "atr_exceed": 0.1, "stop_atr": 1.5, "t1_atr": 2.0, "t2_atr": 3.5,
                   "rvol_thresh_live": 1.5, "open_exclude_min": 15},
        "results": [
            {"ticker": t, "ok": True, "tier": "B", "readiness": 60.0 - i, "bias": "long", "setup_today": False,
             "align_score": 0.5, "atr_expanding": False, "gap_pct": 0.0, "pm_rvol": 1.0, "dist_atr": 1.0,
             "primary_level": "pm_high", "note": "", "plan_blurb": f"{t} plan", "rule_notes": []}
            for i, t in enumerate(tickers)
        ],
        "skipped": [],
    }


def test_attach_screen_adds_tlc_results_without_touching_watchlist(monkeypatch):
    calls = []

    def fake_run_scan(tickers, **kw):
        calls.append(list(tickers))
        p = _payload_stub(tickers)
        p["results"][0]["tier"] = "A"
        return p

    monkeypatch.setattr(scan, "run_scan", fake_run_scan)
    wl_rows = [scan.ScanRow(ticker="AMD", ok=True, tier="C", readiness=20.0, plan_blurb="AMD plan")]
    screen = {"ok": True, "candidates": [
        dict(_row("XYZ", 50, 10.0, 5e6), tags=["gap_up"], screen_rank=1),
        dict(_row("AMD", 50, 6.0, 5e6), tags=["gap_up"], screen_rank=2),
    ]}
    info = scan._attach_screen(screen, ["AMD"], wl_rows, None, None, True, {})
    assert calls == [["XYZ"]]  # watchlist name reused, not rescanned
    c = {x["ticker"]: x for x in info["candidates"]}
    assert c["XYZ"]["tlc"]["tier"] == "A" and c["XYZ"]["in_watchlist"] is False
    assert c["AMD"]["tlc"]["tier"] == "C" and c["AMD"]["in_watchlist"] is True


def test_markdown_screen_section_and_failure():
    p = _payload_stub(["SPY", "QQQ"])
    p["pm_screen"] = {
        "ok": True, "source": "Alpaca SIP", "session_date": "2026-12-16", "data_through_ny": "08:34",
        "filters": ps.ScreenConfig().to_dict(),
        "counts": {"universe": 5000, "with_pm_data": 3000, "passed_liquidity": 300, "gap_ups": 10,
                   "gap_downs": 3, "unusual_volume": 5},
        "candidates": [dict(_row("XYZ", 50, 10.0, 5e6), tags=["gap_up", "unusual_volume"], screen_rank=1,
                            in_watchlist=False,
                            tlc={"ok": True, "tier": "A", "readiness": 75.0, "bias": "long", "pm_rvol": 3.2,
                                 "primary_level": "pm_high", "plan_blurb": "XYZ plan text", "rule_notes": []})],
    }
    md = scan.format_markdown(p)
    assert "## Market-wide pre-market screen" in md
    assert "| 1 | XYZ | gap up, unusual vol | +10.00% |" in md
    assert "XYZ plan text" in md
    # watchlist table still present and ordered
    assert md.index("| 1 | SPY |") < md.index("| 2 | QQQ |") < md.index("## Market-wide pre-market screen")

    p["pm_screen"] = {"ok": False, "error": "market-wide screen failed: HTTP 500", "candidates": []}
    md = scan.format_markdown(p)
    assert "Screen failed:" in md and "HTTP 500" in md
    assert "| 1 | SPY |" in md

    del p["pm_screen"]
    assert "Market-wide pre-market screen" not in scan.format_markdown(p)


def test_main_screen_default_on_and_flag(monkeypatch, tmp_path):
    seen = []

    def fake_run_scan(tickers, **kw):
        seen.append(kw.get("pm_screen"))
        return _payload_stub(tickers)

    monkeypatch.setattr(scan, "run_scan", fake_run_scan)
    scan.main(["--out", str(tmp_path), "--suffix", "_t"])
    scan.main(["--out", str(tmp_path), "--suffix", "_t", "--no-pm-screen"])
    assert seen == [True, False]


def test_liquidity_tightened_thresholds():
    cfg = ps.ScreenConfig()
    assert cfg.min_price == 5.0
    assert cfg.min_adv_dollar == 50e6
    assert cfg.min_pm_dollar == 2e6
    assert cfg.min_pm_shares == 25_000
    assert cfg.min_market_cap == 5e9
    rows = [
        _row("OK", 50, 5.0, 5e6, adv=60e6),
        _row("HEILIKE", 340, -5.0, 2.7e6, adv=160e6),  # ~7.9K shares
        _row("LOWADV", 50, 5.0, 5e6, adv=30e6),
    ]
    kept = {r["ticker"] for r in ps.apply_liquidity_filters(rows, cfg)}
    assert kept == {"OK"}


def test_market_cap_filter_excludes_small_and_unknown():
    cfg = ps.ScreenConfig()
    rows = [_row("BIG", 100, 5.0, 5e6), _row("SMALL", 10, 5.0, 5e6), _row("NOCAP", 50, 5.0, 5e6), _row("EDGE", 50, 5.0, 5e6)]
    shares = {"BIG": 100e6, "SMALL": 100e6, "NOCAP": None, "EDGE": 100e6}  # 10B, 1B, ?, 5B
    kept, small, unknown = ps.apply_market_cap_filter(rows, shares, cfg)
    assert [r["ticker"] for r in kept] == ["BIG", "EDGE"]
    assert [r["ticker"] for r in small] == ["SMALL"]
    assert [r["ticker"] for r in unknown] == ["NOCAP"]
    assert kept[0]["market_cap"] == pytest.approx(10e9)


def test_market_cap_uses_pm_price():
    # XENE-like: prior close 42.33 -> ~4.16B, PM price 53.11 -> ~5.22B
    cfg = ps.ScreenConfig()
    row = _row("XENE", 53.11, 25.47, 57e6)
    kept, small, unknown = ps.apply_market_cap_filter([row], {"XENE": 98_284_734}, cfg)
    assert [r["ticker"] for r in kept] == ["XENE"]
    assert kept[0]["market_cap"] == pytest.approx(98_284_734 * 53.11)


def test_shares_cache(tmp_path):
    calls = []

    def fake(sym):
        calls.append(sym)
        return {"AAA": 10e6, "BBB": None}.get(sym)

    cache = tmp_path / "shares.json"
    out, info = ps.get_shares_outstanding(["AAA", "BBB"], today=date(2026, 12, 16), cache_path=cache, fetcher=fake)
    assert out == {"AAA": 10e6, "BBB": None}
    assert info["missing"] == ["BBB"]
    calls.clear()
    out2, info2 = ps.get_shares_outstanding(["AAA", "BBB"], today=date(2026, 12, 17), cache_path=cache, fetcher=fake)
    assert out2["AAA"] == 10e6 and calls == ["BBB"] and info2["cache_hits"] == 1
    calls.clear()
    ps.get_shares_outstanding(["AAA"], today=date(2026, 12, 30), cache_path=cache, fetcher=fake)
    assert calls == ["AAA"]  # older than 7 days -> refetch


def test_shares_fetch_error_is_unknown(tmp_path):
    def boom(sym):
        raise RuntimeError("yahoo down")

    out, info = ps.get_shares_outstanding(["AAA"], today=date(2026, 12, 16), cache_path=tmp_path / "c.json", fetcher=boom)
    assert out["AAA"] is None and info["missing"] == ["AAA"]


def test_markdown_shows_market_cap_and_exclusions():
    p = _payload_stub(["SPY"])
    p["pm_screen"] = {
        "ok": True, "source": "Alpaca SIP", "session_date": "2026-12-16", "data_through_ny": "08:34",
        "filters": ps.ScreenConfig().to_dict(),
        "counts": {"universe": 5000, "with_pm_data": 3000, "passed_liquidity": 200, "qualified_before_mcap": 80,
                   "passed_market_cap": 50, "excluded_market_cap_below_min": 29, "excluded_market_cap_unknown": 1,
                   "gap_ups": 10, "gap_downs": 3, "unusual_volume": 5},
        "market_cap": {"source": "Yahoo Finance shares outstanding", "basis": "shares outstanding x pre-market last price",
                       "min_market_cap": 5e9,
                       "excluded_below_min": [{"ticker": "CRTO", "market_cap": 1.3e9}],
                       "excluded_unknown": ["ZZZZ"]},
        "candidates": [dict(_row("XYZ", 50, 10.0, 5e6), market_cap=12.3e9, tags=["gap_up"], screen_rank=1,
                            in_watchlist=False,
                            tlc={"ok": True, "tier": "B", "readiness": 55.0, "bias": "long", "pm_rvol": 3.2,
                                 "primary_level": "pm_high", "plan_blurb": "XYZ plan", "rule_notes": []})],
    }
    md = scan.format_markdown(p)
    assert "| Mkt cap |" in md and "$12.30B" in md
    assert "market cap ≥ $5B" in md and "PM shares ≥ 25K" in md
    assert "Excluded, market cap under $5B (1): CRTO ($1.30B)" in md
    assert "market cap could not be determined (1): ZZZZ" in md
