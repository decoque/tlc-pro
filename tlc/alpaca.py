"""
Alpaca Market Data helpers for the TLC pre-market scanner.

Pulls 1-minute bars (extended hours included) for many symbols, then derives
pre-market (04:00-09:30 ET) stats: volume, high/low/last and PM RVOL.

Credentials come from env vars ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY and are
never logged. Feed preference is SIP (free plan: data older than 15 min) with an
automatic fall-back to IEX.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
SIP_DELAY_MIN = 16  # free plan: SIP only for data older than 15 min; 1 min margin
PM_START_MIN = 4 * 60
PM_END_MIN = 9 * 60 + 30


class AlpacaError(RuntimeError):
    pass


def have_keys() -> bool:
    return bool(os.environ.get("ALPACA_API_KEY_ID") and os.environ.get("ALPACA_API_SECRET_KEY"))


def _headers() -> dict[str, str]:
    return {
        "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY_ID"],
        "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET_KEY"],
    }


def _get(session: Any, params: dict[str, Any], retries: int = 4, timeout: int = 60) -> dict[str, Any]:
    """GET one page with retry on 429/5xx. Raises AlpacaError (no secrets in message)."""
    last = ""
    for attempt in range(retries):
        try:
            r = session.get(BARS_URL, headers=_headers(), params=params, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - network error
            last = f"network error: {type(exc).__name__}"
            time.sleep(min(2 ** attempt, 8))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            last = f"HTTP {r.status_code}"
            ra = r.headers.get("Retry-After") if getattr(r, "headers", None) else None
            try:
                wait = float(ra) if ra else min(2 ** attempt, 8)
            except ValueError:
                wait = 2.0
            time.sleep(wait)
            continue
        body = ""
        try:
            body = str(r.json().get("message", ""))[:200]
        except Exception:  # noqa: BLE001
            pass
        raise AlpacaError(f"HTTP {r.status_code} {body}".strip())
    raise AlpacaError(f"gave up after {retries} tries ({last})")


def fetch_bars(
    symbols: list[str],
    start: datetime,
    end: datetime,
    timeframe: str = "1Min",
    feed: str = "sip",
    adjustment: str = "raw",
    session: Any = None,
    limit: int = 10000,
) -> dict[str, pd.DataFrame]:
    """Multi-symbol bars with next_page_token pagination. Index = UTC bar start."""
    if session is None:
        import requests

        session = requests.Session()
    rows: dict[str, list[tuple]] = {s: [] for s in symbols}
    token: str | None = None
    pages = 0
    while True:
        params: dict[str, Any] = {
            "symbols": ",".join(symbols),
            "timeframe": timeframe,
            "start": start.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": end.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "feed": feed,
            "adjustment": adjustment,
            "limit": limit,
            "sort": "asc",
        }
        if token:
            params["page_token"] = token
        j = _get(session, params)
        pages += 1
        for sym, bars in (j.get("bars") or {}).items():
            rows.setdefault(sym, []).extend((b["t"], b["o"], b["h"], b["l"], b["c"], b["v"]) for b in bars)
        token = j.get("next_page_token")
        if not token:
            break
        if pages > 500:
            raise AlpacaError("pagination runaway")
    out: dict[str, pd.DataFrame] = {}
    for sym, r in rows.items():
        if not r:
            continue
        df = pd.DataFrame(r, columns=["t", "open", "high", "low", "close", "volume"])
        df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("t"), utc=True), name="datetime")
        out[sym] = df.sort_index().astype(float)
    return out


# ---------------------------------------------------------------------------
# Pre-market stats
# ---------------------------------------------------------------------------


@dataclass
class PMStats:
    symbol: str
    date: str
    volume: float
    high: float
    low: float
    last: float
    bars: int
    cutoff_ny: str
    avg_hist_volume: float | None = None
    hist_days: int = 0
    rvol: float | None = None
    source: str = "alpaca-sip"

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class PMBatch:
    stats: dict[str, PMStats] = field(default_factory=dict)
    source: str = ""            # "alpaca-sip" | "alpaca-iex" | ""
    feed: str = ""
    cutoff_ny: str = ""
    session_date: str = ""
    delayed: bool = False       # True when end was clamped for the SIP delay
    error: str = ""             # why Alpaca was not used / feed fell back
    notes: list[str] = field(default_factory=list)


def _pm_mask(index: pd.DatetimeIndex) -> tuple[pd.Series, np.ndarray]:
    ny = index.tz_convert(NY)
    mins = ny.hour * 60 + ny.minute
    return pd.Series(ny.date, index=index), np.asarray(mins)


def compute_pm_stats(
    symbol: str,
    bars: pd.DataFrame,
    target_date,
    cutoff_min: int,
    max_hist_days: int = 20,
    min_hist_days: int = 5,
    source: str = "alpaca-sip",
) -> PMStats | None:
    """
    PM stats for `target_date` using minutes [04:00, cutoff) and RVOL vs the mean PM volume of
    the previous `max_hist_days` sessions over the same clock window.
    `cutoff_min` = minutes after midnight ET, clamped to 09:30.
    """
    if bars is None or bars.empty:
        return None
    cutoff_min = min(int(cutoff_min), PM_END_MIN)
    days, mins = _pm_mask(bars.index)
    in_pm = (mins >= PM_START_MIN) & (mins < cutoff_min)
    pm = bars.loc[in_pm]
    pm_days = days.loc[in_pm]
    today = pm.loc[(pm_days == target_date).values]
    if today.empty:
        return None
    vol = float(today["volume"].sum())
    hist_dates = sorted({d for d in pm_days.unique() if d < target_date})[-max_hist_days:]
    totals = []
    for d in hist_dates:
        totals.append(float(pm.loc[(pm_days == d).values, "volume"].sum()))
    avg = float(np.mean(totals)) if totals else None
    rvol = None
    if vol > 0 and avg and avg > 0 and len(totals) >= min_hist_days:
        rvol = vol / avg
    cut_h, cut_m = divmod(cutoff_min, 60)
    return PMStats(
        symbol=symbol,
        date=str(target_date),
        volume=vol,
        high=float(today["high"].max()),
        low=float(today["low"].min()),
        last=float(today["close"].iloc[-1]),
        bars=int(len(today)),
        cutoff_ny=f"{cut_h:02d}:{cut_m:02d}",
        avg_hist_volume=avg,
        hist_days=len(totals),
        rvol=rvol,
        source=source,
    )


def fetch_pm_batch(
    symbols: list[str],
    now: datetime | None = None,
    hist_sessions: int = 20,
    session: Any = None,
) -> PMBatch:
    """
    Fetch 1-min bars (SIP, fall back to IEX) and compute PM stats per symbol.
    Never raises: on failure returns an empty batch with `.error` set.
    """
    batch = PMBatch()
    if not have_keys():
        batch.error = "Alpaca keys not set"
        return batch
    now = (now or datetime.now(tz=NY)).astimezone(NY)
    # Target PM date: today on a weekday after 04:00, otherwise latest date found in the data.
    is_today_pm = now.weekday() < 5 and now.hour * 60 + now.minute >= PM_START_MIN
    start = (now - timedelta(days=int(hist_sessions * 1.6) + 6)).replace(hour=4, minute=0, second=0, microsecond=0)
    errors: list[str] = []
    for feed in ("sip", "iex"):
        end = now - timedelta(minutes=SIP_DELAY_MIN) if feed == "sip" else now
        try:
            data = fetch_bars(symbols, start, end, "1Min", feed=feed, adjustment="raw", session=session)
        except AlpacaError as exc:
            errors.append(f"{feed}: {exc}")
            continue
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{feed}: {type(exc).__name__}")
            continue
        if not data:
            errors.append(f"{feed}: no bars returned")
            continue
        # clock cutoff for "same time" comparison = end time-of-day, clamped to 09:30
        end_ny = end.astimezone(NY)
        end_min = end_ny.hour * 60 + end_ny.minute
        newest = max(df.index.max() for df in data.values()).tz_convert(NY).date()
        if is_today_pm and newest == now.date():
            target = now.date()
            cutoff = min(end_min, PM_END_MIN)
        else:
            target = newest
            cutoff = PM_END_MIN
        source = f"alpaca-{feed}"
        for sym, df in data.items():
            st = compute_pm_stats(sym, df, target, cutoff, max_hist_days=hist_sessions, source=source)
            if st is not None:
                batch.stats[sym] = st
        if not batch.stats:
            errors.append(f"{feed}: no pre-market bars for {target}")
            continue
        batch.source = source
        batch.feed = feed
        batch.session_date = str(target)
        ch, cm = divmod(cutoff, 60)
        batch.cutoff_ny = f"{ch:02d}:{cm:02d}"
        batch.delayed = feed == "sip" and cutoff < PM_END_MIN
        if feed == "sip" and cutoff < PM_END_MIN:
            batch.notes.append(
                f"SIP is delayed 15 min on the free plan: PM data ends {batch.cutoff_ny} ET "
                f"(request end = now - {SIP_DELAY_MIN} min); PM RVOL compares the same clock window."
            )
        break
    if errors:
        batch.error = "; ".join(errors)
    return batch
