"""
TLC Pro Phase 1 — pre-market scanner.

Intended use: ~08:30–09:15 America/New_York on a watchlist.
When run outside that window (evenings, weekends, holidays), uses the latest
available session data and labels the report accordingly.

Readiness score (0–100), documented weights
-------------------------------------------
- MTF strength (40): 100 * min(1, |align_score| / 1.0)  → scaled by 0.40
- ATR expansion (20): 20 if 5m ATR expanding vs lookback, else 0
- Pre-market / recent RVOL (20): 20 * min(1, rvol / 2.0)
- Proximity to key level (20): 20 * max(0, 1 - dist_atr / 2.0)
  where dist_atr is distance from last price to nearest watch level in ATR units

Tier: A >= 70, B >= 50, C otherwise.

Live reminder: actual TLC entries still need RVOL >= 1.5 and the first
15 minutes of RTH excluded (engine TOD filter).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tlc import indicators as ind
from tlc.alpaca import PMBatch, PMStats, fetch_pm_batch, have_keys
from tlc.pmscreen import run_pm_screen
from tlc.config import EngineConfig
from tlc.data import (
    DEFAULT_TICKERS,
    fetch_daily,
    fetch_yfinance,
    filter_regular_session,
    split_session_parts,
)

NY = ZoneInfo("America/New_York")

# Paper-test banner (research variant — does not change production defaults)
# Rule constants (Obinna, 2026-11-23): a primary level more than about 2 ATR from
# price cannot be an A-tier plan (2.2 ATR cutoff used in the manual reviews).
A_TIER_MAX_DIST_ATR = 2.2
# "Big gap-up": current price >= this % above the prior session close AND above the
# prior session high. Then the pre-market high becomes the main level.
BIG_GAP_UP_PCT = 3.0

TEST_1545_NOTE = (
    "**TEST: 15:45 flatten** — under the paper-test variant, any open position "
    "would be closed at 15:45 ET (not a production default)."
)


# ---------------------------------------------------------------------------
# Pure plan / score helpers (unit-tested)
# ---------------------------------------------------------------------------


@dataclass
class BreakPlan:
    side: str  # "long" | "short"
    level_name: str
    level: float
    atr: float
    entry: float
    stop: float
    t1: float
    t2: float
    risk: float
    reward_t1: float
    reward_t2: float
    rr_t1: float
    rr_t2: float
    min_target_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_break_plan(
    side: str,
    level: float,
    atr: float,
    level_name: str = "level",
    atr_exceed: float = 0.10,
    stop_atr: float = 1.5,
    t1_atr: float = 2.0,
    t2_atr: float = 3.5,
    min_t1_atr: float = 2.0,
    use_min_target: bool = True,
) -> BreakPlan:
    """
    Pre-compute a TLC-style breakout plan from level L.

    Long:  entry = L + atr_exceed*ATR, stop = entry - stop_atr*ATR,
           T1/T2 = entry + t1/t2 * ATR
    Short: mirrored below L.
    """
    if atr <= 0 or np.isnan(atr):
        raise ValueError("atr must be positive")
    side = side.lower()
    if side not in ("long", "short"):
        raise ValueError("side must be long or short")

    if side == "long":
        entry = level + atr_exceed * atr
        stop = entry - stop_atr * atr
        t1 = entry + t1_atr * atr
        t2 = entry + t2_atr * atr
    else:
        entry = level - atr_exceed * atr
        stop = entry + stop_atr * atr
        t1 = entry - t1_atr * atr
        t2 = entry - t2_atr * atr

    risk = abs(entry - stop)
    reward_t1 = abs(t1 - entry)
    reward_t2 = abs(t2 - entry)
    rr_t1 = reward_t1 / risk if risk > 0 else float("nan")
    rr_t2 = reward_t2 / risk if risk > 0 else float("nan")
    min_target_ok = (not use_min_target) or (t1_atr >= min_t1_atr)

    return BreakPlan(
        side=side,
        level_name=level_name,
        level=float(level),
        atr=float(atr),
        entry=float(entry),
        stop=float(stop),
        t1=float(t1),
        t2=float(t2),
        risk=float(risk),
        reward_t1=float(reward_t1),
        reward_t2=float(reward_t2),
        rr_t1=float(rr_t1),
        rr_t2=float(rr_t2),
        min_target_ok=bool(min_target_ok),
    )


def readiness_score(
    align_score: float,
    atr_expanding: bool,
    rvol: float,
    dist_atr: float,
) -> float:
    """Return 0–100 readiness score using documented weights."""
    mtf = 40.0 * min(1.0, abs(float(align_score)) / 1.0)
    atr_pts = 20.0 if atr_expanding else 0.0
    rvol_pts = 20.0 * min(1.0, max(0.0, float(rvol)) / 2.0)
    if dist_atr is None or (isinstance(dist_atr, float) and np.isnan(dist_atr)):
        prox = 0.0
    else:
        prox = 20.0 * max(0.0, 1.0 - float(dist_atr) / 2.0)
    return float(round(mtf + atr_pts + rvol_pts + prox, 2))


def tier_from_score(score: float) -> str:
    if score >= 70:
        return "A"
    if score >= 50:
        return "B"
    return "C"


def classify_bias(align_score: float, mtf_min: float = 0.60, dir5: int = 0) -> str:
    """long / short / neutral from MTF alignment (5m stack as tie-break)."""
    if align_score >= mtf_min:
        return "long"
    if align_score <= -mtf_min:
        return "short"
    if dir5 == 1 and align_score > 0:
        return "long"
    if dir5 == -1 and align_score < 0:
        return "short"
    return "neutral"


def nearest_level(
    price: float,
    levels: dict[str, float],
) -> tuple[str | None, float | None, float | None]:
    """Return (name, level, abs distance) for nearest finite level."""
    best_name = None
    best_lvl = None
    best_dist = None
    for name, lvl in levels.items():
        if lvl is None or (isinstance(lvl, float) and np.isnan(lvl)):
            continue
        dist = abs(price - float(lvl))
        if best_dist is None or dist < best_dist:
            best_name, best_lvl, best_dist = name, float(lvl), dist
    return best_name, best_lvl, best_dist


# ---------------------------------------------------------------------------
# Session / watchlist helpers
# ---------------------------------------------------------------------------


def resolve_as_of(now: datetime | None = None) -> dict[str, Any]:
    """
    Label the scan relative to the NY cash session.

    Modes:
      - premarket: weekday 04:00–09:29
      - rth: weekday 09:30–15:59
      - after_hours: weekday 16:00–19:59
      - closed: nights / weekends — use last session data
    """
    now = now or datetime.now(tz=NY)
    if now.tzinfo is None:
        now = now.replace(tzinfo=NY)
    else:
        now = now.astimezone(NY)

    weekday = now.weekday()  # Mon=0
    mins = now.hour * 60 + now.minute
    is_weekday = weekday < 5

    if is_weekday and 4 * 60 <= mins < 9 * 60 + 30:
        mode = "premarket"
        label = f"Pre-market scan @ {now.strftime('%Y-%m-%d %H:%M %Z')}"
    elif is_weekday and 9 * 60 + 30 <= mins < 16 * 60:
        mode = "rth"
        label = f"RTH live context @ {now.strftime('%Y-%m-%d %H:%M %Z')} (not pre-market)"
    elif is_weekday and 16 * 60 <= mins < 20 * 60:
        mode = "after_hours"
        label = f"After-hours / post-close scan @ {now.strftime('%Y-%m-%d %H:%M %Z')} — using latest session"
    else:
        mode = "closed"
        label = f"Market closed @ {now.strftime('%Y-%m-%d %H:%M %Z')} — using latest session data"

    return {
        "now_ny": now.isoformat(),
        "session_date": now.date().isoformat(),
        "mode": mode,
        "label": label,
        "is_premarket_window": mode == "premarket",
    }


def load_watchlist(tickers: list[str] | None, watchlist_file: str | None) -> list[str]:
    names: list[str] = []
    if watchlist_file:
        text = Path(watchlist_file).read_text(encoding="utf-8")
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for part in line.replace(",", " ").split():
                names.append(part.strip().upper())
    if tickers:
        names.extend(t.upper() for t in tickers)
    if not names:
        names = list(DEFAULT_TICKERS)
    # de-dupe preserve order
    seen: set[str] = set()
    out: list[str] = []
    for t in names:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


# ---------------------------------------------------------------------------
# Per-ticker context
# ---------------------------------------------------------------------------


@dataclass
class ScanRow:
    ticker: str
    ok: bool
    note: str = ""
    bias: str = "neutral"
    setup_today: bool = False
    tier: str = "C"
    readiness: float = 0.0
    align_score: float | None = None
    mtf_pass: bool = False
    dir5: int | None = None
    dir15: int | None = None
    dir60: int | None = None
    dird: int | None = None
    rsi_5m: float | None = None
    atr_5m: float | None = None
    atr_daily: float | None = None
    atr_expanding: bool = False
    prior_high: float | None = None
    prior_low: float | None = None
    prior_close: float | None = None
    pm_high: float | None = None
    pm_low: float | None = None
    last_price: float | None = None
    gap_pct: float | None = None
    pm_rvol: float | None = None
    pm_volume: float | None = None
    pm_last: float | None = None
    pm_source: str = "none"          # alpaca-sip | alpaca-iex | yahoo | none
    pm_avg_hist_volume: float | None = None
    pm_hist_days: int = 0
    pivot_high: float | None = None
    pivot_low: float | None = None
    watch_levels: dict[str, float] = field(default_factory=dict)
    primary_level: str | None = None
    dist_atr: float | None = None
    plans: list[dict[str, Any]] = field(default_factory=list)
    plan_blurb: str = ""
    gap_pct_legacy: float | None = None   # old gap_pct (prior-session open vs prior close), for comparison
    big_gap_up: bool = False
    bias_before_gap_rule: str | None = None
    tier_before_rules: str | None = None
    rule_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _last_completed_rth_date(rth: pd.DataFrame, tz: str = "America/New_York") -> pd.Timestamp | None:
    if rth.empty:
        return None
    ny = rth.index.tz_convert(tz)
    # Use calendar dates that have any RTH bars
    dates = pd.Index(ny.normalize().unique()).sort_values()
    return dates[-1]


def _slice_day(df: pd.DataFrame, day: pd.Timestamp, tz: str = "America/New_York") -> pd.DataFrame:
    if df.empty:
        return df.iloc[0:0]
    ny = df.index.tz_convert(tz)
    day = pd.Timestamp(day)
    if day.tzinfo is None:
        day = day.tz_localize(tz)
    else:
        day = day.tz_convert(tz)
    day = day.normalize()
    mask = ny.normalize() == day
    return df.loc[mask]


def _htf_align_from_rth(rth: pd.DataFrame, cfg: EngineConfig) -> dict[str, Any]:
    """Compute dir5/15/60/D and align_score from RTH 5m bars (no lookahead)."""
    if len(rth) < 60:
        # still compute what we can
        pass
    e5 = ind.ema(rth["close"], cfg.ema5_len)
    e10 = ind.ema(rth["close"], cfg.ema10_len)
    e20 = ind.ema(rth["close"], cfg.ema20_len)
    dir5 = ind.align_emas(float(e5.iloc[-1]), float(e10.iloc[-1]), float(e20.iloc[-1]))

    def htf_dir(rule: str, lens: tuple[int, int, int]) -> int:
        htf = ind.resample_ohlcv(rth[["open", "high", "low", "close", "volume"]], rule)
        if len(htf) < max(lens) + 2:
            return 0
        a = ind.ema(htf["close"], lens[0])
        b = ind.ema(htf["close"], lens[1])
        c = ind.ema(htf["close"], lens[2])
        # completed bar only
        return ind.align_emas(float(a.iloc[-2]), float(b.iloc[-2]), float(c.iloc[-2]))

    dir15 = htf_dir("15min", (5, 10, 20))
    dir60 = htf_dir("60min", (5, 10, 20))
    dird = htf_dir("1D", (9, 21, 50))
    align = (dir5 * 1 + dir15 * 2 + dir60 * 3 + dird * 4) / 10.0
    return {
        "dir5": dir5,
        "dir15": dir15,
        "dir60": dir60,
        "dird": dird,
        "align_score": float(align),
        "ema5": float(e5.iloc[-1]),
        "ema10": float(e10.iloc[-1]),
        "ema20": float(e20.iloc[-1]),
        "ema50": float(ind.ema(rth["close"], cfg.ema50_len).iloc[-1]),
    }


def _daily_session_index(daily: pd.DataFrame, tz: str = "America/New_York") -> pd.DataFrame:
    """
    Daily bars indexed by NY-midnight session date.

    Yahoo daily bars are labelled midnight *UTC* of the session date (tz-aware UTC,
    or tz-naive). Converting those to NY moves them to the prior evening, i.e. the
    prior session date, which made the prior-day lookup pick the wrong bar in RTH.
    """
    d = daily.copy()
    idx = pd.DatetimeIndex(d.index)
    if idx.tz is None:
        dates = idx.normalize()
    else:
        utc = idx.tz_convert("UTC")
        midnight_utc = bool(((utc.hour == 0) & (utc.minute == 0) & (utc.second == 0)).all())
        dates = utc.normalize().tz_localize(None) if midnight_utc else utc.tz_convert(tz).normalize().tz_localize(None)
    d.index = pd.DatetimeIndex(dates).tz_localize(tz)
    return d[~d.index.duplicated(keep="last")].sort_index()


def _as_session_date(day: pd.Timestamp | None, tz: str) -> pd.Timestamp | None:
    if day is None:
        return None
    t = pd.Timestamp(day)
    t = t.tz_localize(tz) if t.tzinfo is None else t.tz_convert(tz)
    return t.normalize()


def resolve_prior_session(
    rth_dates: pd.Index,
    last_rth_day: pd.Timestamp,
    pm_dates: list[pd.Timestamp],
    daily_dates: pd.Index | None,
    tz: str = "America/New_York",
    mode: str | None = None,
) -> tuple[pd.Timestamp | None, bool]:
    """
    Prior session = the trading day before the session being scanned.

    Returns (prior_session_date, upcoming): upcoming=True when the scanned session
    has not opened yet (pre-market, or closed/weekend/holiday/overnight before the
    next open), so the prior session is the latest RTH day in the data. Otherwise
    (RTH or after-hours of the latest RTH day) the prior session is the RTH day
    before it. The clock mode decides when known; data is the fallback.
    """
    last = _as_session_date(last_rth_day, tz)
    pm_later = any(_as_session_date(d, tz) > last for d in pm_dates)
    if pm_later or mode in ("premarket", "closed"):
        upcoming = True
    elif mode in ("rth", "after_hours"):
        upcoming = False
    else:
        upcoming = False
    if upcoming:
        return last, True
    earlier = [d for d in rth_dates if _as_session_date(d, tz) < last]
    return (_as_session_date(earlier[-1], tz) if earlier else None), False


def is_big_gap_up(price: float, prior_close: float, prior_high: float, pct: float = BIG_GAP_UP_PCT) -> bool:
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in (price, prior_close, prior_high)):
        return False
    if prior_close <= 0:
        return False
    return (price / prior_close - 1.0) * 100.0 >= pct and price > prior_high


def apply_tier_rules(tier: str, dist_atr: float | None, max_dist: float = A_TIER_MAX_DIST_ATR) -> tuple[str, str | None]:
    """A-tier requires the primary level within max_dist ATR of price; otherwise downgrade to B."""
    if tier == "A" and dist_atr is not None and not np.isnan(dist_atr) and dist_atr > max_dist:
        return "B", f"Downgraded A→B: primary level is {dist_atr:.2f} ATR from price (> {max_dist} ATR limit for A-tier)"
    return tier, None


def scan_ticker(
    ticker: str,
    cfg: EngineConfig | None = None,
    lookback_5m: int = 59,
    lookback_daily: int = 120,
    pm: PMStats | None = None,
    mode: str | None = None,
) -> ScanRow:
    cfg = cfg or EngineConfig()
    try:
        daily = fetch_daily(ticker, lookback_days=lookback_daily)
        ext = fetch_yfinance(
            ticker,
            interval="5m",
            lookback_days=lookback_5m,
            regular_session_only=False,
            prepost=True,
        )
    except Exception as exc:  # noqa: BLE001
        return ScanRow(ticker=ticker, ok=False, note=f"data error: {exc}")

    if daily.empty or ext.empty:
        return ScanRow(ticker=ticker, ok=False, note="empty yfinance frames")

    pre, rth, _ah = split_session_parts(ext, cfg.timezone)
    if rth.empty:
        # fall back: treat all as possible RTH filter failure
        rth = filter_regular_session(ext, cfg.timezone)
    if rth.empty:
        return ScanRow(ticker=ticker, ok=False, note="no RTH 5m bars")

    last_rth_day = _last_completed_rth_date(rth, cfg.timezone)
    if last_rth_day is None:
        return ScanRow(ticker=ticker, ok=False, note="could not resolve session date")

    rth_day = _slice_day(rth, last_rth_day, cfg.timezone)
    rth_dates = pd.Index(rth.index.tz_convert(cfg.timezone).normalize().unique()).sort_values()

    # Pre-market for "today" relative to last_rth_day:
    # If we have pre bars on a date AFTER last RTH day, that's the upcoming session's PM.
    # Else if PM exists on last_rth_day, use that (same-day morning / historical).
    # Else no PM.
    pre_dates = (
        pd.Index(pre.index.tz_convert(cfg.timezone).normalize().unique()).sort_values()
        if not pre.empty
        else pd.Index([])
    )
    pm_slice = pre.iloc[0:0]
    later: list = []
    if len(pre_dates):
        later = [d for d in pre_dates if d > last_rth_day]
        if later:
            pm_slice = _slice_day(pre, later[-1], cfg.timezone)
        elif last_rth_day in set(pre_dates):
            pm_slice = _slice_day(pre, last_rth_day, cfg.timezone)
        else:
            pm_slice = _slice_day(pre, pre_dates[-1], cfg.timezone)

    # Prior session = trading day before the session being scanned (fixed 2026-12-16).
    try:
        dny = _daily_session_index(daily, cfg.timezone)
    except Exception:  # noqa: BLE001
        dny = daily.iloc[0:0]
    pm_dates_all: list = list(later)
    if pm is not None and getattr(pm, "date", None):
        try:
            pm_dates_all.append(pd.Timestamp(pm.date))
        except Exception:  # noqa: BLE001
            pass
    prior_day, upcoming_session = resolve_prior_session(
        rth_dates, last_rth_day, pm_dates_all, dny.index if len(dny) else None, cfg.timezone,
        mode=mode,
    )
    prior_slice = _slice_day(rth, prior_day, cfg.timezone) if prior_day is not None else rth_day.iloc[0:0]

    # Prior session H/L/C from daily if possible (cleaner), else from 5m prior slice
    try:
        if len(dny) == 0:
            raise ValueError("no daily bars")
        if prior_day is not None and prior_day in dny.index:
            prow = dny.loc[prior_day]
        elif prior_day is not None and (dny.index <= prior_day).any():
            prow = dny.loc[dny.index <= prior_day].iloc[-1]
        else:
            prow = dny.iloc[-1]
        prior_high = float(prow["high"])
        prior_low = float(prow["low"])
        prior_close = float(prow["close"])
        atr_daily = float(ind.atr(dny["high"], dny["low"], dny["close"], cfg.atr_len).iloc[-1])
    except Exception:
        if prior_slice.empty:
            return ScanRow(ticker=ticker, ok=False, note="missing prior-day bars")
        prior_high = float(prior_slice["high"].max())
        prior_low = float(prior_slice["low"].min())
        prior_close = float(prior_slice["close"].iloc[-1])
        atr_daily = float("nan")

    # 5m indicators on full RTH history
    mtf = _htf_align_from_rth(rth, cfg)
    atr_5m_s = ind.atr(rth["high"], rth["low"], rth["close"], cfg.atr_len)
    atr_5m = float(atr_5m_s.iloc[-1])
    atr_expanding = bool(atr_5m > float(atr_5m_s.iloc[-1 - cfg.atr_expansion_bars])) if len(atr_5m_s) > cfg.atr_expansion_bars else False
    rsi_5m = float(ind.rsi(rth["close"], cfg.rsi_len).iloc[-1])

    ph = ind.pivot_high(rth["high"], cfg.pivot_left, cfg.pivot_right)
    pl = ind.pivot_low(rth["low"], cfg.pivot_left, cfg.pivot_right)
    pivot_hi = float(ph.dropna().iloc[-1]) if ph.dropna().size else float("nan")
    pivot_lo = float(pl.dropna().iloc[-1]) if pl.dropna().size else float("nan")

    # Session last price: prefer latest print on/after last_rth_day (AH > RTH > PM)
    ah_day = _slice_day(_ah, last_rth_day, cfg.timezone) if not _ah.empty else _ah.iloc[0:0]
    if not ah_day.empty:
        last_price = float(ah_day["close"].iloc[-1])
    elif not rth_day.empty:
        last_price = float(rth_day["close"].iloc[-1])
    else:
        last_price = float(rth["close"].iloc[-1])

    pm_source = "none"
    pm_volume = float("nan")
    pm_last = float("nan")
    pm_avg_hist = None
    pm_hist_days = 0
    if pm is not None:
        # Alpaca pre-market 1-min bars (authoritative when available)
        pm_source = pm.source
        pm_high = float(pm.high)
        pm_low = float(pm.low)
        pm_volume = float(pm.volume)
        pm_last = float(pm.last)
        pm_avg_hist = pm.avg_hist_volume
        pm_hist_days = pm.hist_days
        pm_rvol = float(pm.rvol) if pm.rvol is not None else float("nan")
        if not rth_day.empty:
            gap_ref = float(rth_day["open"].iloc[0])
        else:
            gap_ref = pm_last
        gap_pct = ((gap_ref - prior_close) / prior_close) * 100.0 if prior_close else float("nan")
        # Morning scan (no RTH bar for the PM date yet): current price is the PM last print
        if str(last_rth_day.date()) < pm.date:
            last_price = pm_last
    elif not pm_slice.empty:
        pm_source = "yahoo"
        pm_high = float(pm_slice["high"].max())
        pm_low = float(pm_slice["low"].min())
        pm_vol = float(pm_slice["volume"].sum())
        pm_volume = pm_vol
        pm_last = float(pm_slice["close"].iloc[-1])
        # Typical pre-market volume: median of prior days' PM totals
        typical = _typical_pm_volume(pre, pm_slice, cfg.timezone)
        # Yahoo often reports 0 pre-market volume — only trust when both sides positive
        if pm_vol > 0 and typical and typical > 0:
            pm_rvol = pm_vol / typical
        else:
            pm_rvol = float("nan")
        # Gap vs prior close: use PM last if scanning morning; else RTH open of last session
        if not rth_day.empty:
            gap_ref = float(rth_day["open"].iloc[0])
        else:
            gap_ref = float(pm_slice["close"].iloc[-1])
        gap_pct = ((gap_ref - prior_close) / prior_close) * 100.0 if prior_close else float("nan")
    else:
        pm_high = float("nan")
        pm_low = float("nan")
        pm_rvol = float("nan")
        if not rth_day.empty and prior_close:
            gap_pct = ((float(rth_day["open"].iloc[0]) - prior_close) / prior_close) * 100.0
        else:
            gap_pct = float("nan")

    # Gap % = current price vs the prior session close (fixed 2026-12-16). The old value
    # used the prior session's RTH open whenever RTH bars existed, i.e. yesterday's
    # open vs the day-before close. Kept as gap_pct_legacy for comparison.
    gap_pct_legacy = gap_pct
    gap_ref_px = last_price
    if upcoming_session and not np.isnan(pm_last):
        gap_ref_px = pm_last
    gap_pct = ((gap_ref_px - prior_close) / prior_close) * 100.0 if prior_close else float("nan")

    # Trailing RTH RVOL always available as live/score fallback when PM volume is missing
    rvol_rth = float(ind.rvol(rth["volume"], 20).iloc[-1])

    watch: dict[str, float] = {}
    if not np.isnan(pm_high):
        watch["pm_high"] = pm_high
    if not np.isnan(pm_low):
        watch["pm_low"] = pm_low
    watch["prior_high"] = prior_high
    watch["prior_low"] = prior_low
    if not np.isnan(pivot_hi):
        watch["pivot_high"] = pivot_hi
    if not np.isnan(pivot_lo):
        watch["pivot_low"] = pivot_lo

    align_score = float(mtf["align_score"])
    bias = classify_bias(align_score, cfg.effective_mtf(), int(mtf["dir5"]))
    mtf_pass = abs(align_score) >= cfg.effective_mtf()

    # Primary level: nearest level in the bias direction (resistance for long, support for short)
    primary_name, primary_lvl, dist = _pick_primary_level(bias, last_price, watch)
    dist_atr = (dist / atr_5m) if (dist is not None and atr_5m > 0) else float("nan")

    # Setup today: MTF aligned + a tradeable level within 2 ATR + (ATR expanding or strong vol)
    near = (not np.isnan(dist_atr)) and dist_atr <= 2.0
    vol_ok = (
        (not np.isnan(pm_rvol) and pm_rvol >= 1.0)
        or (not np.isnan(rvol_rth) and rvol_rth >= 1.0)
        or atr_expanding
    )
    setup_today = bool(mtf_pass and near and bias != "neutral" and vol_ok)

    # Plans for key breakout levels
    plans: list[BreakPlan] = []
    if atr_5m > 0:
        if bias in ("long", "neutral"):
            for name in ("pm_high", "prior_high", "pivot_high"):
                if name in watch:
                    plans.append(
                        build_break_plan(
                            "long",
                            watch[name],
                            atr_5m,
                            level_name=name,
                            atr_exceed=cfg.atr_exceed,
                            stop_atr=cfg.stop_atr,
                            t1_atr=cfg.t1_atr,
                            t2_atr=cfg.t2_atr,
                            min_t1_atr=cfg.min_t1_atr,
                            use_min_target=cfg.use_min_target,
                        )
                    )
        if bias in ("short", "neutral"):
            for name in ("pm_low", "prior_low", "pivot_low"):
                if name in watch:
                    plans.append(
                        build_break_plan(
                            "short",
                            watch[name],
                            atr_5m,
                            level_name=name,
                            atr_exceed=cfg.atr_exceed,
                            stop_atr=cfg.stop_atr,
                            t1_atr=cfg.t1_atr,
                            t2_atr=cfg.t2_atr,
                            min_t1_atr=cfg.min_t1_atr,
                            use_min_target=cfg.use_min_target,
                        )
                    )

    # Prefer plan matching primary level
    plan_dicts = [p.to_dict() for p in plans]
    blurb = _plan_blurb(ticker, bias, primary_name, plans, setup_today)

    rvol_for_score = pm_rvol if not np.isnan(pm_rvol) else rvol_rth
    score = readiness_score(
        align_score,
        atr_expanding,
        rvol_for_score if not np.isnan(rvol_for_score) else 0.5,
        dist_atr if not np.isnan(dist_atr) else 2.0,
    )
    note = ""
    if np.isnan(pm_rvol):
        if pm_source.startswith("alpaca"):
            note = f"PM RVOL unavailable ({pm_source}: too little PM history); readiness uses trailing RTH RVOL"
        else:
            note = "PM volume unavailable from Yahoo; readiness uses trailing RTH RVOL"

    # --- Rule (2026-11-23): big gap-up -> pre-market high is the main level ---
    rule_notes: list[str] = []
    big_gap_up = False
    bias_before = None
    gap_plans: list[BreakPlan] = []
    if (
        not np.isnan(gap_pct)
        and not np.isnan(pm_high)
        and atr_5m > 0
        and is_big_gap_up(gap_ref_px, prior_close, prior_high)
    ):
        big_gap_up = True
        bias_before = bias
        old_primary, old_dist = primary_name, dist_atr
        primary_name = "pm_high"
        primary_lvl = pm_high
        dist_atr = abs(last_price - pm_high) / atr_5m
        bias = "long"
        long_pmh = build_break_plan(
            "long", pm_high, atr_5m, level_name="pm_high",
            atr_exceed=cfg.atr_exceed, stop_atr=cfg.stop_atr, t1_atr=cfg.t1_atr, t2_atr=cfg.t2_atr,
            min_t1_atr=cfg.min_t1_atr, use_min_target=cfg.use_min_target,
        )
        fail_pmh = build_break_plan(
            "short", pm_high, atr_5m, level_name="pm_high_failed_breakout",
            atr_exceed=cfg.atr_exceed, stop_atr=cfg.stop_atr, t1_atr=cfg.t1_atr, t2_atr=cfg.t2_atr,
            min_t1_atr=cfg.min_t1_atr, use_min_target=cfg.use_min_target,
        )
        gap_plans = [long_pmh, fail_pmh]
        plan_dicts = [p.to_dict() for p in gap_plans] + [
            pd_ for pd_ in plan_dicts if not (pd_["side"] == "long" and pd_["level_name"] == "pm_high")
        ]
        where = "above" if last_price > pm_high else ("below" if last_price < pm_high else "at")
        rule_notes.append(
            f"Big gap-up: {gap_pct:+.2f}% vs prior close {prior_close:.2f} and above prior high {prior_high:.2f} "
            f"(threshold ≥{BIG_GAP_UP_PCT:.1f}% and above prior high). Main level = pre-market high {pm_high:.2f} "
            f"(price {last_price:.2f} is {dist_atr:.2f} ATR {where} it); was {old_primary} "
            f"({old_dist:.2f} ATR), bias was {bias_before}."
            if old_dist is not None and not np.isnan(old_dist)
            else f"Big gap-up: main level = pre-market high {pm_high:.2f}; bias was {bias_before}."
        )
        setup_txt = "Setup flagged" if setup_today else "Watch only"
        blurb = (
            f"{ticker} {setup_txt} (big gap-up, PM high {pm_high:.2f} is the main level): "
            f"breakout long above {pm_high:.2f} → trigger {long_pmh.entry:.2f}, stop {long_pmh.stop:.2f}, "
            f"T1 {long_pmh.t1:.2f}, T2 {long_pmh.t2:.2f}; retest long if price breaks out, pulls back to "
            f"{pm_high:.2f} and holds; failed-breakout short if price breaks above and falls back below "
            f"{pm_high:.2f} → trigger {fail_pmh.entry:.2f}, stop {fail_pmh.stop:.2f}, T1 {fail_pmh.t1:.2f}, "
            f"T2 {fail_pmh.t2:.2f}. {TEST_1545_NOTE}"
        )
        # Re-score proximity with the new primary-level distance
        score = readiness_score(
            align_score,
            atr_expanding,
            rvol_for_score if not np.isnan(rvol_for_score) else 0.5,
            dist_atr if not np.isnan(dist_atr) else 2.0,
        )
        near = (not np.isnan(dist_atr)) and dist_atr <= 2.0
        setup_today = bool(mtf_pass and near and vol_ok)

    tier = tier_from_score(score)
    tier_before = tier
    # --- Rule (2026-11-23): primary level > 2.2 ATR away cannot be A-tier ---
    tier, dn_note = apply_tier_rules(tier, None if np.isnan(dist_atr) else float(dist_atr))
    if dn_note:
        rule_notes.append(dn_note + f" (primary {primary_name})")

    return ScanRow(
        ticker=ticker,
        ok=True,
        note=note,
        bias=bias,
        setup_today=setup_today,
        tier=tier,
        readiness=score,
        align_score=align_score,
        mtf_pass=mtf_pass,
        dir5=int(mtf["dir5"]),
        dir15=int(mtf["dir15"]),
        dir60=int(mtf["dir60"]),
        dird=int(mtf["dird"]),
        rsi_5m=rsi_5m,
        atr_5m=atr_5m,
        atr_daily=atr_daily if not np.isnan(atr_daily) else None,
        atr_expanding=atr_expanding,
        prior_high=prior_high,
        prior_low=prior_low,
        prior_close=prior_close,
        pm_high=None if np.isnan(pm_high) else pm_high,
        pm_low=None if np.isnan(pm_low) else pm_low,
        last_price=last_price,
        gap_pct=None if np.isnan(gap_pct) else float(gap_pct),
        pm_rvol=None if np.isnan(pm_rvol) else float(pm_rvol),
        pm_volume=None if np.isnan(pm_volume) else float(pm_volume),
        pm_last=None if np.isnan(pm_last) else float(pm_last),
        pm_source=pm_source,
        pm_avg_hist_volume=pm_avg_hist,
        pm_hist_days=pm_hist_days,
        pivot_high=None if np.isnan(pivot_hi) else pivot_hi,
        pivot_low=None if np.isnan(pivot_lo) else pivot_lo,
        watch_levels=watch,
        primary_level=primary_name,
        dist_atr=None if np.isnan(dist_atr) else float(dist_atr),
        plans=plan_dicts,
        plan_blurb=blurb,
        gap_pct_legacy=None if (gap_pct_legacy is None or np.isnan(gap_pct_legacy)) else float(gap_pct_legacy),
        big_gap_up=big_gap_up,
        bias_before_gap_rule=bias_before,
        tier_before_rules=tier_before,
        rule_notes=rule_notes,
    )


def _typical_pm_volume(pre_all: pd.DataFrame, today_pm: pd.DataFrame, tz: str) -> float:
    if pre_all.empty or today_pm.empty:
        return float("nan")
    ny = pre_all.index.tz_convert(tz)
    days = pd.Series(ny.normalize(), index=pre_all.index)
    totals = pre_all["volume"].groupby(days.values).sum()
    today = today_pm.index.tz_convert(tz).normalize()[0]
    hist = totals.drop(labels=[today], errors="ignore")
    if hist.empty:
        return float(totals.median()) if len(totals) else float("nan")
    return float(hist.median())


def _pick_primary_level(
    bias: str,
    price: float,
    watch: dict[str, float],
) -> tuple[str | None, float | None, float | None]:
    if bias == "long":
        # nearest resistance above (or nearest resistance overall)
        cands = {k: v for k, v in watch.items() if k in ("pm_high", "prior_high", "pivot_high")}
        above = {k: v for k, v in cands.items() if v >= price}
        pool = above or cands
    elif bias == "short":
        cands = {k: v for k, v in watch.items() if k in ("pm_low", "prior_low", "pivot_low")}
        below = {k: v for k, v in cands.items() if v <= price}
        pool = below or cands
    else:
        pool = watch
    return nearest_level(price, pool)


def _plan_blurb(
    ticker: str,
    bias: str,
    primary_name: str | None,
    plans: list[BreakPlan],
    setup_today: bool,
) -> str:
    if not plans:
        return f"{ticker}: no plan levels available."
    # Prefer plan matching primary level + bias
    chosen = None
    for p in plans:
        if primary_name and p.level_name == primary_name and (bias == "neutral" or p.side == ("long" if bias == "long" else "short") or bias == "neutral"):
            if bias == "long" and p.side == "long":
                chosen = p
                break
            if bias == "short" and p.side == "short":
                chosen = p
                break
            if bias == "neutral":
                chosen = p
                break
    if chosen is None:
        # fallback: first plan matching bias, else first
        for p in plans:
            if bias == "long" and p.side == "long":
                chosen = p
                break
            if bias == "short" and p.side == "short":
                chosen = p
                break
        if chosen is None:
            chosen = plans[0]

    setup_txt = "Setup flagged" if setup_today else "Watch only"
    plan = (
        f"{ticker} {setup_txt}: {chosen.side} break of {chosen.level_name} {chosen.level:.2f} → "
        f"trigger {chosen.entry:.2f}, stop {chosen.stop:.2f}, T1 {chosen.t1:.2f} (R:R {chosen.rr_t1:.2f}), "
        f"T2 {chosen.t2:.2f} (R:R {chosen.rr_t2:.2f}); min-target {'OK' if chosen.min_target_ok else 'FAIL'}."
    )
    return f"{plan} {TEST_1545_NOTE}"


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def run_scan(
    tickers: list[str],
    cfg: EngineConfig | None = None,
    now: datetime | None = None,
    use_alpaca: bool = True,
    pm_batch: PMBatch | None = None,
    pm_screen: bool = False,
    screen_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = cfg or EngineConfig()
    meta = resolve_as_of(now)
    if pm_batch is None:
        if use_alpaca and have_keys():
            try:
                pm_batch = fetch_pm_batch(list(tickers), now=now)
            except Exception as exc:  # noqa: BLE001 - never let Alpaca break the scan
                pm_batch = PMBatch(error=f"alpaca unexpected error: {type(exc).__name__}")
        else:
            pm_batch = PMBatch(error="Alpaca disabled" if not use_alpaca else "Alpaca keys not set")
    rows: list[ScanRow] = []
    for t in tickers:
        try:
            rows.append(scan_ticker(t, cfg=cfg, pm=pm_batch.stats.get(t), mode=meta.get("mode")))
        except Exception as exc:  # noqa: BLE001
            rows.append(ScanRow(ticker=t, ok=False, note=f"unhandled: {exc}"))

    ok_rows = [r for r in rows if r.ok]
    ok_rows.sort(key=lambda r: r.readiness, reverse=True)
    skipped = [r for r in rows if not r.ok]

    pm_info = {
        "source": pm_batch.source or "yahoo (fallback)",
        "feed": pm_batch.feed or None,
        "session_date": pm_batch.session_date or None,
        "data_through_ny": pm_batch.cutoff_ny or None,
        "sip_delayed": pm_batch.delayed,
        "error": pm_batch.error or None,
        "notes": pm_batch.notes,
        "tickers_with_alpaca_pm": sorted(pm_batch.stats),
    }
    screen_info: dict[str, Any] | None = None
    if pm_screen or screen_result is not None:
        screen_info = _attach_screen(
            screen_result, tickers, rows, cfg, now, use_alpaca, meta
        )

    payload = {
        "meta": meta,
        "pm_data": pm_info,
        "config": {
            "mtf_min": cfg.effective_mtf(),
            "atr_exceed": cfg.atr_exceed,
            "stop_atr": cfg.stop_atr,
            "t1_atr": cfg.t1_atr,
            "t2_atr": cfg.t2_atr,
            "min_t1_atr": cfg.min_t1_atr,
            "rvol_thresh_live": cfg.rvol_thresh,
            "open_exclude_min": cfg.open_exclude_min,
        },
        "readiness_weights": {
            "mtf": 40,
            "atr_expansion": 20,
            "rvol": 20,
            "proximity": 20,
            "tier_A": 70,
            "tier_B": 50,
        },
        "results": [r.to_dict() for r in ok_rows],
        "skipped": [r.to_dict() for r in skipped],
    }
    if screen_info is not None:
        payload["pm_screen"] = screen_info
    return payload


def _attach_screen(
    screen_result: dict[str, Any] | None,
    watchlist: list[str],
    watch_rows: list[ScanRow],
    cfg: EngineConfig,
    now: datetime | None,
    use_alpaca: bool,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """
    Run (or accept) the market-wide pre-market screen and run the TLC scan on its
    candidates. Never raises; never touches the watchlist rows.
    """
    if screen_result is None:
        if not use_alpaca:
            screen_result = {
                "enabled": True,
                "ok": False,
                "error": "market-wide screen failed: Alpaca disabled (--no-alpaca)",
                "candidates": [],
            }
        else:
            try:
                screen_result = run_pm_screen(now=now)
            except Exception as exc:  # noqa: BLE001
                screen_result = {
                    "enabled": True,
                    "ok": False,
                    "error": f"market-wide screen failed: {type(exc).__name__}",
                    "candidates": [],
                }
    info = dict(screen_result)
    cands = [dict(c) for c in info.get("candidates") or []]
    if not info.get("ok") or not cands:
        info["candidates"] = cands
        return info

    by_ticker = {r.ticker: r for r in watch_rows}
    extra = [c["ticker"] for c in cands if c["ticker"] not in by_ticker]
    extra_rows: dict[str, ScanRow] = {}
    if extra:
        try:
            sub = run_scan(extra, cfg=cfg, now=now, use_alpaca=use_alpaca)
            for d in sub["results"] + sub["skipped"]:
                extra_rows[d["ticker"]] = d
            info["candidate_pm_source"] = (sub.get("pm_data") or {}).get("source")
        except Exception as exc:  # noqa: BLE001
            info["candidate_scan_error"] = f"TLC scan of screen candidates failed: {type(exc).__name__}"
    wl = set(watchlist)
    for c in cands:
        t = c["ticker"]
        c["in_watchlist"] = t in wl
        row = by_ticker.get(t)
        d = row.to_dict() if row is not None else extra_rows.get(t)
        if d and d.get("ok"):
            c["tlc"] = {
                "ok": True,
                "tier": d.get("tier"),
                "readiness": d.get("readiness"),
                "bias": d.get("bias"),
                "setup_today": d.get("setup_today"),
                "primary_level": d.get("primary_level"),
                "dist_atr": d.get("dist_atr"),
                "gap_pct": d.get("gap_pct"),
                "pm_rvol": d.get("pm_rvol"),
                "pm_volume": d.get("pm_volume"),
                "big_gap_up": d.get("big_gap_up"),
                "plan_blurb": d.get("plan_blurb"),
                "rule_notes": d.get("rule_notes") or [],
            }
        else:
            c["tlc"] = {"ok": False, "note": (d or {}).get("note") or "not scanned"}
    info["candidates"] = cands
    return info


def format_markdown(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    cfg = payload["config"]
    results = payload["results"]
    skipped = payload["skipped"]

    lines: list[str] = []
    lines.append(f"# TLC Pre-Market Scan — {meta['session_date']}")
    lines.append("")
    lines.append(f"**{meta['label']}**")
    lines.append("")
    lines.append(
        f"_Mode: `{meta['mode']}` · MTF threshold {cfg['mtf_min']:.2f} · "
        f"break exceed {cfg['atr_exceed']} ATR · stop/T1/T2 = "
        f"{cfg['stop_atr']}/{cfg['t1_atr']}/{cfg['t2_atr']} ATR_"
    )
    lines.append("")
    lines.append(
        "> **Live reminder:** TLC entries still need **RVOL ≥ "
        f"{cfg['rvol_thresh_live']}** and the first **{cfg['open_exclude_min']} minutes** "
        "of RTH excluded. This scan is context only."
    )
    lines.append("")
    pmi = payload.get("pm_data") or {}
    if pmi.get("feed"):
        src_line = (
            f"**Pre-market data source: Alpaca {pmi['feed'].upper()}** "
            f"(1-min bars, PM {pmi.get('session_date')} through {pmi.get('data_through_ny')} ET)."
        )
        for n in pmi.get("notes") or []:
            src_line += f" {n}"
        if pmi.get("error"):
            src_line += f" _Feed fallback: {pmi['error']}_"
    else:
        src_line = (
            "**Pre-market data source: Yahoo (fallback)** — Alpaca not used"
            + (f" ({pmi['error']})" if pmi.get("error") else "")
            + "; Yahoo reports no PM volume, so readiness uses trailing RTH RVOL."
        )
    lines.append(src_line)
    lines.append("")
    lines.append("## Ranked watchlist")
    lines.append("")
    lines.append(
        "| Rank | Ticker | Tier | Ready | Bias | Setup | MTF | ATR↑ | Gap% | PM Vol | PM RVOL | PM src | Dist(ATR) | Primary |"
    )
    lines.append("|---:|---|:---:|---:|:---:|:---:|---:|:---:|---:|---:|---:|---|---:|---|")

    for i, r in enumerate(results, 1):
        rvol_cell = _fmt(r.get("pm_rvol"), 2)
        if rvol_cell == "—" and r.get("note"):
            rvol_cell = "n/a*"
        lines.append(
            "| {rank} | {t} | {tier} | {ready:.1f} | {bias} | {setup} | {mtf} | {atr} | {gap} | {pmv} | {rvol} | {src} | {dist} | {prim} |".format(
                rank=i,
                t=r["ticker"],
                tier=r["tier"],
                ready=r["readiness"],
                bias=r["bias"],
                setup="Y" if r["setup_today"] else "—",
                mtf=_fmt(r.get("align_score"), 2),
                atr="Y" if r.get("atr_expanding") else "—",
                gap=_fmt(r.get("gap_pct"), 2),
                pmv=_fmt_vol(r.get("pm_volume")),
                rvol=rvol_cell,
                src=r.get("pm_source") or "none",
                dist=_fmt(r.get("dist_atr"), 2),
                prim=r.get("primary_level") or "—",
            )
        )

    lines.append("")
    lines.append("## A-tier plans")
    lines.append("")
    a_tiers = [r for r in results if r["tier"] == "A"]
    if not a_tiers:
        lines.append("_No A-tier tickers this run._")
    else:
        for r in a_tiers:
            lines.append(f"- {r['plan_blurb']}")
            if TEST_1545_NOTE not in (r.get("plan_blurb") or ""):
                lines.append(f"  - {TEST_1545_NOTE}")
    lines.append("")
    lines.append("## B-tier notes")
    lines.append("")
    b_tiers = [r for r in results if r["tier"] == "B"]
    if not b_tiers:
        lines.append("_None._")
    else:
        for r in b_tiers:
            lines.append(
                f"- **{r['ticker']}** ({r['readiness']:.0f}): bias {r['bias']}, "
                f"MTF {_fmt(r.get('align_score'), 2)}, primary {r.get('primary_level') or '—'}."
            )
            lines.append(f"  - {TEST_1545_NOTE}")
    screen = payload.get("pm_screen")
    if screen is not None:
        lines.extend(_format_screen_section(screen))

    ruled = [r for r in results if r.get("rule_notes")]
    if ruled:
        lines.append("")
        lines.append("## Rule notes")
        lines.append("")
        for r in ruled:
            for n in r["rule_notes"]:
                lines.append(f"- **{r['ticker']}**: {n}")
    lines.append("")
    if skipped:
        lines.append("## Skipped")
        lines.append("")
        for r in skipped:
            lines.append(f"- **{r['ticker']}**: {r.get('note') or 'missing data'}")
        lines.append("")

    lines.append("## Readiness score")
    lines.append("")
    lines.append(
        "40% MTF |align| + 20% ATR expansion + 20% PM RVOL (capped at 2.0) + "
        "20% proximity to level (full credit within 0 ATR, zero at ≥2 ATR). "
        "A≥70, B≥50, else C. Gap% = current price vs prior session close. "
        f"Rules: A-tier requires the primary level within {A_TIER_MAX_DIST_ATR} ATR of price; "
        f"big gap-up (≥{BIG_GAP_UP_PCT:.1f}% vs prior close and above prior high) → pre-market high is the main level."
    )
    lines.append("")
    if any(r.get("note") for r in results):
        lines.append(
            "\\* `n/a` PM RVOL: no usable PM volume/history for that ticker from the PM source; "
            "readiness used trailing RTH RVOL instead."
        )
        lines.append("")
    return "\n".join(lines)


TAG_LABELS = {"gap_up": "gap up", "gap_down": "gap down", "unusual_volume": "unusual vol"}


def _fmt_pct(v: Any, decimals: int = 2, signed: bool = True) -> str:
    if v is None:
        return "—"
    try:
        f = float(v)
    except Exception:  # noqa: BLE001
        return "—"
    if np.isnan(f):
        return "—"
    return f"{f:+.{decimals}f}%" if signed else f"{f:.{decimals}f}%"


def _format_screen_section(screen: dict[str, Any]) -> list[str]:
    lines: list[str] = ["", "## Market-wide pre-market screen", ""]
    if not screen.get("ok"):
        lines.append(
            f"**Screen failed:** {screen.get('error') or 'unknown error'}. "
            "The watchlist scan above is unaffected."
        )
        lines.append("")
        return lines
    f = screen.get("filters") or {}
    cnt = screen.get("counts") or {}
    when = (
        f"pre-market {screen.get('session_date')} through {screen.get('data_through_ny')} ET"
    )
    lines.append(
        f"Source: {screen.get('source')} — {when}. "
        f"Universe {cnt.get('universe', '—')} listed common stocks (no ETFs/funds/preferreds/warrants); "
        f"{cnt.get('with_pm_data', '—')} traded pre-market; {cnt.get('passed_liquidity', '—')} passed liquidity filters; "
        f"{cnt.get('qualified_before_mcap', '—')} qualified as gapper/unusual volume before the market-cap check; "
        f"{cnt.get('passed_market_cap', '—')} have market cap ≥ "
        f"${(f.get('min_market_cap') or 5e9) / 1e9:.0f}B "
        f"({cnt.get('excluded_market_cap_below_min', '—')} below, {cnt.get('excluded_market_cap_unknown', '—')} unknown); "
        f"of those, {cnt.get('gap_ups', '—')} gap-ups, {cnt.get('gap_downs', '—')} gap-downs, "
        f"{cnt.get('unusual_volume', '—')} unusual-volume."
    )
    mc = screen.get("market_cap") or {}
    if mc:
        lines.append(
            f"Market cap: {mc.get('source', 'Yahoo shares outstanding')} — {mc.get('basis', '')}."
        )
    if f:
        lines.append(
            f"Filters: price ≥ ${f.get('min_price', 0):.0f}, 20-day avg daily $ volume ≥ "
            f"${f.get('min_adv_dollar', 0) / 1e6:.0f}M, PM $ volume ≥ ${f.get('min_pm_dollar', 0) / 1e6:.0f}M, "
            f"PM shares ≥ {(f.get('min_pm_shares') or 0) / 1e3:.0f}K, "
            f"market cap ≥ ${(f.get('min_market_cap') or 0) / 1e9:.0f}B (unknown market cap = excluded). "
            f"Gapper: |gap| ≥ {f.get('gap_min_pct', 0):.1f}% (PM last vs prior close). "
            f"Unusual volume: PM $ volume ≥ {f.get('unusual_min_ratio', 0) * 100:.0f}% of 20-day avg daily $ volume. "
            f"Shown: top {f.get('top_gap_up')} gap-ups, top {f.get('top_gap_down')} gap-downs, "
            f"top {f.get('top_unusual')} unusual-volume (max {f.get('max_candidates')}), ranked by "
            "|gap|/gap threshold + volume ratio/unusual threshold."
        )
    for n in screen.get("notes") or []:
        lines.append(f"_{n}_")
    lines.append("")
    cands = screen.get("candidates") or []
    excl_lines = _format_mcap_exclusions(screen)
    if not cands:
        lines.append("_No market-wide candidates passed the filters this run._")
        lines.append("")
        lines.extend(excl_lines)
        return lines
    lines.append(
        "| # | Ticker | Why | Gap% | Price | Mkt cap | Prior close | PM Vol | PM $ Vol | PM $/ADV | PM RVOL | TLC tier | Ready | Bias | Primary | In watchlist |"
    )
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|:---:|---|:---:|")
    for c in cands:
        t = c.get("tlc") or {}
        ok = t.get("ok")
        lines.append(
            "| {i} | {t} | {why} | {gap} | {px} | {mc} | {pc} | {pv} | {pdv} | {ratio} | {rv} | {tier} | {ready} | {bias} | {prim} | {wl} |".format(
                i=c.get("screen_rank", ""),
                t=c["ticker"],
                why=", ".join(TAG_LABELS.get(x, x) for x in c.get("tags") or []),
                gap=_fmt_pct(c.get("gap_pct")),
                px=_fmt(c.get("price")),
                mc=_fmt_cap(c.get("market_cap")),
                pc=_fmt(c.get("prior_close")),
                pv=_fmt_vol(c.get("pm_volume")),
                pdv=("$" + _fmt_vol(c.get("pm_dollar_volume"))) if c.get("pm_dollar_volume") is not None else "—",
                ratio=_fmt_pct((c.get("pm_dollar_vs_adv") or 0) * 100 if c.get("pm_dollar_vs_adv") is not None else None, 1, signed=False),
                rv=_fmt(t.get("pm_rvol"), 2) if ok else "—",
                tier=t.get("tier") if ok else "n/a",
                ready=_fmt(t.get("readiness"), 1) if ok else "—",
                bias=t.get("bias") if ok else "—",
                prim=(t.get("primary_level") or "—") if ok else "—",
                wl="Y" if c.get("in_watchlist") else "—",
            )
        )
    lines.append("")
    lines.append("**Screen candidate plans (TLC rules)**")
    lines.append("")
    for c in cands:
        t = c.get("tlc") or {}
        if t.get("ok"):
            lines.append(f"- [{t.get('tier')}] {t.get('plan_blurb')}")
            for n in t.get("rule_notes") or []:
                lines.append(f"  - Rule: {n}")
        else:
            lines.append(f"- **{c['ticker']}**: TLC scan unavailable ({t.get('note') or 'not scanned'}).")
    if screen.get("candidate_scan_error"):
        lines.append(f"- _{screen['candidate_scan_error']}_")
    lines.append("")
    lines.extend(excl_lines)
    lines.append(
        "_Screen gap% is the pre-market last price vs the prior close; the TLC Gap% for the same ticker "
        "uses current price, so they differ once the session is open. PM RVOL is the TLC scanner's "
        "pre-market relative volume (vs the prior sessions' PM volume over the same clock window). Screen finds are "
        "watch ideas only; the watchlist ranking above is unchanged._"
    )
    lines.append("")
    return lines


def _fmt_cap(v: Any) -> str:
    if v is None:
        return "—"
    try:
        v = float(v)
    except Exception:  # noqa: BLE001
        return "—"
    if v >= 1e12:
        return f"${v / 1e12:.2f}T"
    return f"${v / 1e9:.2f}B"


def _format_mcap_exclusions(screen: dict[str, Any]) -> list[str]:
    mc = screen.get("market_cap") or {}
    if not mc:
        return []
    out: list[str] = []
    small = mc.get("excluded_below_min") or []
    unknown = mc.get("excluded_unknown") or []
    minb = (mc.get("min_market_cap") or 5e9) / 1e9
    if small:
        shown = small[:15]
        txt = ", ".join(f"{e['ticker']} ({_fmt_cap(e.get('market_cap'))})" for e in shown)
        more = f" and {len(small) - len(shown)} more" if len(small) > len(shown) else ""
        out.append(f"_Excluded, market cap under ${minb:.0f}B ({len(small)}): {txt}{more}._")
    if unknown:
        out.append(
            f"_Excluded, market cap could not be determined ({len(unknown)}): {', '.join(unknown)}._"
        )
    if out:
        out.append("")
    return out


def _fmt_vol(v: Any) -> str:
    if v is None:
        return "—"
    try:
        v = float(v)
    except Exception:
        return "—"
    if not np.isfinite(v):
        return "—"
    if v >= 1e6:
        return f"{v/1e6:.2f}M"
    if v >= 1e3:
        return f"{v/1e3:.0f}K"
    return f"{v:.0f}"


def _fmt(v: Any, decimals: int = 2) -> str:
    if v is None:
        return "—"
    try:
        if isinstance(v, float) and (np.isnan(v) or not np.isfinite(v)):
            return "—"
        return f"{float(v):.{decimals}f}"
    except Exception:
        return "—"


def write_outputs(payload: dict[str, Any], out_dir: Path, suffix: str = "") -> tuple[Path, Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    date = payload["meta"]["session_date"]
    md = format_markdown(payload)
    md_path = out_dir / f"scan_{date}{suffix}.md"
    json_path = out_dir / f"scan_{date}{suffix}.json"
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return md_path, json_path, md


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TLC Pro Phase 1 pre-market scanner")
    parser.add_argument("--tickers", nargs="*", default=None)
    parser.add_argument("--watchlist", default=None, help="Text file of tickers (comma/space/# comments)")
    parser.add_argument("--out", default="reports")
    parser.add_argument("--stricter-mtf", action="store_true")
    parser.add_argument("--no-alpaca", action="store_true", help="Skip Alpaca; use Yahoo only")
    parser.add_argument("--suffix", default="", help="Filename suffix, e.g. _alpaca_test (avoids overwriting)")
    parser.add_argument(
        "--no-pm-screen",
        action="store_true",
        help="Skip the market-wide pre-market screen (gappers / unusual PM volume); on by default",
    )
    args = parser.parse_args(argv)

    tickers = load_watchlist(args.tickers, args.watchlist)
    cfg = EngineConfig(options_mtf_boost=args.stricter_mtf)
    payload = run_scan(tickers, cfg=cfg, use_alpaca=not args.no_alpaca, pm_screen=not args.no_pm_screen)
    md_path, json_path, md = write_outputs(payload, Path(args.out), suffix=args.suffix)
    print(md)
    print(f"\nWrote {md_path}")
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
