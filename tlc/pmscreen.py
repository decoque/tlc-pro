"""
Market-wide pre-market screen for the TLC scanner (added 2026-12-16).

Looks across all US-listed stocks (not just the watchlist) for pre-market
gap-ups, gap-downs and unusual pre-market volume, then hands the strongest
candidates to the existing TLC scan so they get tiers and plans.

Data (Alpaca, free plan):
- Universe: Alpaca assets list (active, tradable US equities on NYSE / NASDAQ /
  NYSE Arca / Cboe BZX / NYSE American), minus OTC, preferreds, warrants, units,
  rights, and ETFs/ETNs/closed-end & commodity funds (by name).
- Today's pre-market: SIP 15-minute bars from 04:00 ET to the data cutoff
  (min(now - 16 min, 09:30 ET); SIP is 15 min delayed on the free plan).
- History: SIP daily bars for the prior ~20 sessions (prior close, 20-day average
  daily dollar volume).
The Alpaca "movers" screener is NOT used: for stocks it resets at the open and
shows the previous day's movers until then, so it is useless pre-market.

Unusual-volume measure: PM $ volume so far / 20-day average daily $ volume.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from tlc.alpaca import SIP_DELAY_MIN, AlpacaError, _get, _headers, fetch_bars, have_keys

NY = ZoneInfo("America/New_York")
ASSETS_URLS = (
    "https://paper-api.alpaca.markets/v2/assets",
    "https://api.alpaca.markets/v2/assets",
)
LISTED_EXCHANGES = {"NASDAQ", "NYSE", "ARCA", "BATS", "AMEX"}
EXCLUDED_SUFFIXES = {"PR", "WS", "U", "RT", "WI", "R"}

PM_START_MIN = 4 * 60
PM_END_MIN = 9 * 60 + 30

# ---- Filters (defaults) -----------------------------------------------------
MIN_PRICE = 5.0                 # PM last price >= $5 (no penny stocks)
MIN_ADV_DOLLAR = 50_000_000.0   # 20-day average daily dollar volume >= $50M (was $20M; large caps trade far more)
MIN_PM_DOLLAR = 2_000_000.0     # pre-market dollar volume so far >= $2M (was $1M)
MIN_PM_SHARES = 25_000.0        # pre-market shares so far >= 25K (drops thin high-priced prints, e.g. HEI 8K)
MIN_MARKET_CAP = 5_000_000_000.0  # market cap >= $5B (Obinna, 2026-12-16)
GAP_MIN_PCT = 3.0               # |gap| >= 3% counts as a gapper (same 3% as the big-gap-up rule)
UNUSUAL_MIN_RATIO = 0.05        # PM $ volume >= 5% of the 20-day average daily $ volume
TOP_GAP_UP = 5
TOP_GAP_DOWN = 5
TOP_UNUSUAL = 5
MAX_CANDIDATES = 12             # cap on names sent through the TLC scan


@dataclass
class ScreenConfig:
    min_price: float = MIN_PRICE
    min_adv_dollar: float = MIN_ADV_DOLLAR
    min_pm_dollar: float = MIN_PM_DOLLAR
    min_pm_shares: float = MIN_PM_SHARES
    min_market_cap: float = MIN_MARKET_CAP
    gap_min_pct: float = GAP_MIN_PCT
    unusual_min_ratio: float = UNUSUAL_MIN_RATIO
    top_gap_up: int = TOP_GAP_UP
    top_gap_down: int = TOP_GAP_DOWN
    top_unusual: int = TOP_UNUSUAL
    max_candidates: int = MAX_CANDIDATES
    chunk_size: int = 2000
    workers: int = 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_FUND_RE = re.compile(
    r"\bETFs?\b|\bETNs?\b|Exchange[- ]Traded|\bFund\b|ProShares|Direxion|iShares|WisdomTree|"
    r"\bUltra(?:Short|Pro)?\b|\b[123](?:\.\d)?X\b|Leveraged|\bInverse\b|GraniteShares|\bTradr\b|"
    r"T-REX|YieldMax|MicroSectors|\bETP\b|Physical (?:Gold|Silver|Platinum|Palladium)|"
    r"(?:Gold|Silver|Bitcoin|Ether|Ethereum|Solana) Trust|MiniShares",
    re.I,
)
_NONCOMMON_RE = re.compile(
    r"\bPreferred\b|\bPreference\b|\bWarrants?\b|\bRights?\b|\bUnits?\b|\bNotes? Due\b|\bDebentures?\b|"
    r"Depositary Shares representing|Trust Preferred|\bBonds?\b",
    re.I,
)


def is_fund_like(name: str) -> bool:
    return bool(_FUND_RE.search(name or ""))


def is_common_symbol(symbol: str) -> bool:
    if "." in symbol:
        suffix = symbol.split(".", 1)[1].upper()
        if suffix[:2] in EXCLUDED_SUFFIXES or suffix in EXCLUDED_SUFFIXES:
            return False
    if not re.fullmatch(r"[A-Z]+(\.[A-Z])?", symbol):
        return False
    return True


def filter_universe(assets: list[dict[str, Any]]) -> dict[str, str]:
    """Return {symbol: name} of listed, tradable common stocks (no funds/preferreds/etc.)."""
    out: dict[str, str] = {}
    for a in assets:
        sym = str(a.get("symbol") or "").upper()
        name = str(a.get("name") or "")
        if a.get("status", "active") != "active" or not a.get("tradable", True):
            continue
        if a.get("exchange") not in LISTED_EXCHANGES:
            continue
        if not is_common_symbol(sym):
            continue
        if is_fund_like(name) or _NONCOMMON_RE.search(name):
            continue
        out[sym] = name
    return out


# ---------------------------------------------------------------------------
# Session / window
# ---------------------------------------------------------------------------


def resolve_screen_window(now: datetime | None = None) -> dict[str, Any]:
    """
    Which session's pre-market to screen and the data cutoff.

    - Weekday at/after 04:16 ET: today's pre-market, data through min(now-16min, 09:30) ET.
    - Otherwise (overnight before 04:16, weekends): the latest prior weekday's full
      pre-market (04:00-09:30). Holidays are handled by the caller (no PM bars ->
      step back a weekday).
    """
    now = (now or datetime.now(tz=NY)).astimezone(NY)
    mins = now.hour * 60 + now.minute
    sip_end = now - timedelta(minutes=SIP_DELAY_MIN)
    if now.weekday() < 5 and mins >= PM_START_MIN + SIP_DELAY_MIN:
        target = now.date()
        end_min = sip_end.hour * 60 + sip_end.minute if sip_end.date() == target else PM_END_MIN
        cutoff = min(end_min, PM_END_MIN)
        live = cutoff < PM_END_MIN
    else:
        d = now.date() - timedelta(days=1)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
        target = d
        cutoff = PM_END_MIN
        live = False
    return {"target_date": target, "cutoff_min": cutoff, "live_premarket": live, "now": now}


def _prev_weekday(d: date) -> date:
    d = d - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _et(d: date, minutes: int) -> datetime:
    return datetime(d.year, d.month, d.day, minutes // 60, minutes % 60, tzinfo=NY)


def _hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------


def fetch_assets(session: Any = None) -> list[dict[str, Any]]:
    if session is None:
        import requests

        session = requests.Session()
    errors = []
    for url in ASSETS_URLS:
        try:
            r = session.get(
                url, headers=_headers(), params={"status": "active", "asset_class": "us_equity"}, timeout=60
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url.split('/')[2]}: {type(exc).__name__}")
            continue
        if r.status_code == 200:
            return r.json()
        errors.append(f"{url.split('/')[2]}: HTTP {r.status_code}")
    raise AlpacaError("assets list unavailable (" + "; ".join(errors) + ")")


def fetch_bars_raw(
    symbols: list[str],
    start: datetime,
    end: datetime,
    timeframe: str,
    feed: str = "sip",
    session: Any = None,
) -> dict[str, list[dict[str, Any]]]:
    """Like alpaca.fetch_bars but keeps raw bar dicts (incl. vw) and pages."""
    if session is None:
        import requests

        session = requests.Session()
    out: dict[str, list[dict[str, Any]]] = {}
    token = None
    pages = 0
    while True:
        params: dict[str, Any] = {
            "symbols": ",".join(symbols),
            "timeframe": timeframe,
            "start": start.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": end.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "feed": feed,
            "adjustment": "raw",
            "limit": 10000,
            "sort": "asc",
        }
        if token:
            params["page_token"] = token
        j = _get(session, params)
        pages += 1
        for sym, bars in (j.get("bars") or {}).items():
            out.setdefault(sym, []).extend(bars)
        token = j.get("next_page_token")
        if not token or pages > 500:
            break
    return out


def _fetch_chunks(
    symbols: list[str], fn: Callable[[list[str]], dict[str, Any]], chunk: int, workers: int
) -> dict[str, Any]:
    chunks = [symbols[i : i + chunk] for i in range(0, len(symbols), chunk)]
    out: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for part in ex.map(fn, chunks):
            out.update(part)
    return out


# ---------------------------------------------------------------------------
# Metrics / filtering / ranking (pure, unit-tested)
# ---------------------------------------------------------------------------


def _bar_ny(b: dict[str, Any]) -> datetime:
    t = datetime.fromisoformat(str(b["t"]).replace("Z", "+00:00"))
    return t.astimezone(NY)


def compute_screen_rows(
    universe: dict[str, str],
    pm_bars: dict[str, list[dict[str, Any]]],
    daily_bars: dict[str, list[dict[str, Any]]],
    target: date,
    cutoff_min: int,
    adv_days: int = 20,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sym, bars in pm_bars.items():
        if sym not in universe:
            continue
        pm = []
        for b in bars:
            ny = _bar_ny(b)
            m = ny.hour * 60 + ny.minute
            if ny.date() == target and PM_START_MIN <= m < min(cutoff_min, PM_END_MIN):
                pm.append(b)
        if not pm:
            continue
        dd = [b for b in daily_bars.get(sym, []) if _bar_ny(b).date() < target]
        if not dd:
            continue
        dd.sort(key=_bar_ny)
        prior = dd[-1]
        pc = float(prior["c"])
        if pc <= 0:
            continue
        hist = dd[-adv_days:]
        adv_dollar = sum(float(b["v"]) * float(b.get("vw") or b["c"]) for b in hist) / len(hist)
        vol = float(sum(float(b["v"]) for b in pm))
        dollar = float(sum(float(b["v"]) * float(b.get("vw") or b["c"]) for b in pm))
        last = float(pm[-1]["c"])
        rows.append(
            {
                "ticker": sym,
                "name": universe[sym],
                "price": last,
                "prior_close": pc,
                "prior_high": float(prior["h"]),
                "prior_low": float(prior["l"]),
                "prior_date": _bar_ny(prior).date().isoformat(),
                "gap_pct": (last / pc - 1.0) * 100.0,
                "pm_volume": vol,
                "pm_dollar_volume": dollar,
                "pm_high": float(max(float(b["h"]) for b in pm)),
                "pm_low": float(min(float(b["l"]) for b in pm)),
                "adv_dollar": adv_dollar,
                "adv_days": len(hist),
                "pm_dollar_vs_adv": (dollar / adv_dollar) if adv_dollar > 0 else None,
            }
        )
    return rows


def apply_liquidity_filters(rows: list[dict[str, Any]], cfg: ScreenConfig) -> list[dict[str, Any]]:
    return [
        r
        for r in rows
        if r["price"] >= cfg.min_price
        and r["adv_dollar"] >= cfg.min_adv_dollar
        and r["pm_dollar_volume"] >= cfg.min_pm_dollar
        and r["pm_volume"] >= cfg.min_pm_shares
    ]


def qualifying_rows(rows: list[dict[str, Any]], cfg: ScreenConfig) -> list[dict[str, Any]]:
    """Liquid rows that are a gapper or unusual-volume name (the pool market cap is checked for)."""
    return [
        r
        for r in apply_liquidity_filters(rows, cfg)
        if abs(r["gap_pct"]) >= cfg.gap_min_pct or (r.get("pm_dollar_vs_adv") or 0.0) >= cfg.unusual_min_ratio
    ]


def apply_market_cap_filter(
    rows: list[dict[str, Any]],
    shares: dict[str, float | None],
    cfg: ScreenConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Market cap = Yahoo shares outstanding x the screen's pre-market last price.

    Returns (kept, excluded_below_min, excluded_unknown). Unknown market cap is
    excluded, never let through.
    """
    kept, small, unknown = [], [], []
    for r in rows:
        sh = shares.get(r["ticker"])
        e = dict(r)
        if sh is None or not (sh > 0):
            e["shares_outstanding"] = None
            e["market_cap"] = None
            unknown.append(e)
            continue
        e["shares_outstanding"] = float(sh)
        e["market_cap"] = float(sh) * float(r["price"])
        (kept if e["market_cap"] >= cfg.min_market_cap else small).append(e)
    return kept, small, unknown


def screen_score(r: dict[str, Any], cfg: ScreenConfig) -> float:
    """|gap| in units of the gap threshold + PM $-volume ratio in units of the unusual threshold."""
    ratio = r.get("pm_dollar_vs_adv") or 0.0
    return abs(r["gap_pct"]) / cfg.gap_min_pct + ratio / cfg.unusual_min_ratio


def select_candidates(
    rows: list[dict[str, Any]], cfg: ScreenConfig
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Pick top gap-ups, gap-downs and unusual-volume names; merge, score, rank."""
    liquid = apply_liquidity_filters(rows, cfg)
    ups = sorted([r for r in liquid if r["gap_pct"] >= cfg.gap_min_pct], key=lambda r: -r["gap_pct"])
    downs = sorted([r for r in liquid if r["gap_pct"] <= -cfg.gap_min_pct], key=lambda r: r["gap_pct"])
    unusual = sorted(
        [r for r in liquid if (r.get("pm_dollar_vs_adv") or 0.0) >= cfg.unusual_min_ratio],
        key=lambda r: -(r.get("pm_dollar_vs_adv") or 0.0),
    )
    counts = {
        "with_pm_data": len(rows),
        "passed_liquidity": len(liquid),
        "gap_ups": len(ups),
        "gap_downs": len(downs),
        "unusual_volume": len(unusual),
    }
    picked: dict[str, dict[str, Any]] = {}

    def add(r: dict[str, Any], tag: str) -> None:
        e = picked.setdefault(r["ticker"], dict(r, tags=[]))
        if tag not in e["tags"]:
            e["tags"].append(tag)

    for r in ups[: cfg.top_gap_up]:
        add(r, "gap_up")
    for r in downs[: cfg.top_gap_down]:
        add(r, "gap_down")
    for r in unusual[: cfg.top_unusual]:
        add(r, "unusual_volume")
    # tag qualifying categories even if the name was picked via another list
    up_set = {r["ticker"] for r in ups}
    dn_set = {r["ticker"] for r in downs}
    un_set = {r["ticker"] for r in unusual}
    for t, e in picked.items():
        for tag, s in (("gap_up", up_set), ("gap_down", dn_set), ("unusual_volume", un_set)):
            if t in s and tag not in e["tags"]:
                e["tags"].append(tag)
        e["screen_score"] = round(screen_score(e, cfg), 3)
    ranked = sorted(picked.values(), key=lambda e: (-e["screen_score"], e["ticker"]))
    counts["picked"] = len(ranked)
    ranked = ranked[: cfg.max_candidates]
    for i, e in enumerate(ranked, 1):
        e["screen_rank"] = i
    return ranked, counts



# ---------------------------------------------------------------------------
# Market cap: Yahoo shares outstanding (cached) x pre-market price
# ---------------------------------------------------------------------------

SHARES_CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "cache" / "pm_screen_shares.json"
SHARES_MAX_AGE_DAYS = 7


def _yahoo_symbol(sym: str) -> str:
    return sym.replace(".", "-")


def _load_shares_cache(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - missing/corrupt cache -> refetch
        return {}


def _save_shares_cache(path: Path, data: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001 - cache is an optimization only
        pass


def _yahoo_shares(sym: str) -> float | None:
    import yfinance as yf

    fi = yf.Ticker(_yahoo_symbol(sym)).fast_info
    sh = fi.shares
    if sh is None:
        return None
    sh = float(sh)
    return sh if sh > 0 and math.isfinite(sh) else None


def get_shares_outstanding(
    symbols: list[str],
    today: date | None = None,
    cache_path: Path | None = None,
    fetcher: Callable[[str], float | None] | None = None,
    workers: int = 8,
    max_age_days: int = SHARES_MAX_AGE_DAYS,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """
    Shares outstanding per symbol from Yahoo (yfinance fast_info), cached on disk
    for `max_age_days`. Returns ({symbol: shares or None}, info). Never raises.
    """
    today = today or datetime.now(tz=NY).date()
    cache_path = cache_path or SHARES_CACHE_PATH
    fetcher = fetcher or _yahoo_shares
    cache = _load_shares_cache(cache_path)
    out: dict[str, float | None] = {}
    need: list[str] = []
    hits = 0
    for sym in symbols:
        ent = cache.get(sym)
        fresh = False
        if isinstance(ent, dict) and ent.get("shares"):
            try:
                fresh = (today - date.fromisoformat(ent["fetched"])).days <= max_age_days
            except Exception:  # noqa: BLE001
                fresh = False
        if fresh:
            out[sym] = float(ent["shares"])
            hits += 1
        else:
            need.append(sym)

    def one(sym: str) -> tuple[str, float | None]:
        for _ in range(2):
            try:
                return sym, fetcher(sym)
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        return sym, None

    fetched = 0
    if need:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for sym, sh in ex.map(one, need):
                out[sym] = sh
                if sh:
                    cache[sym] = {"shares": sh, "fetched": today.isoformat()}
                    fetched += 1
        if fetched:
            _save_shares_cache(cache_path, cache)
    info = {
        "source": "Yahoo Finance shares outstanding (yfinance fast_info), cached",
        "requested": len(symbols),
        "cache_hits": hits,
        "fetched": fetched,
        "missing": sorted(s for s in symbols if not out.get(s)),
    }
    return out, info

# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_pm_screen(
    now: datetime | None = None,
    cfg: ScreenConfig | None = None,
    session: Any = None,
) -> dict[str, Any]:
    """
    Run the market-wide screen. Never raises: returns a dict with ok=False and
    an error message on failure.
    """
    cfg = cfg or ScreenConfig()
    t0 = time.time()
    res: dict[str, Any] = {
        "enabled": True,
        "ok": False,
        "error": None,
        "source": "Alpaca SIP (assets list + 15-min PM bars + daily bars)",
        "filters": cfg.to_dict(),
        "candidates": [],
    }
    try:
        if not have_keys():
            raise AlpacaError("Alpaca keys not set")
        win = resolve_screen_window(now)
        target: date = win["target_date"]
        cutoff: int = win["cutoff_min"]
        assets = fetch_assets(session)
        universe = filter_universe(assets)
        syms = sorted(universe)
        notes: list[str] = []
        pm: dict[str, list[dict[str, Any]]] = {}
        for _ in range(5):
            start = _et(target, PM_START_MIN)
            end = _et(target, cutoff) if cutoff < 24 * 60 else _et(target, PM_END_MIN)
            pm = _fetch_chunks(
                syms,
                lambda c: fetch_bars_raw(c, start, end, "15Min", "sip", session),
                cfg.chunk_size,
                cfg.workers,
            )
            n_pm = sum(
                1
                for bars in pm.values()
                if any(_bar_ny(b).date() == target and _bar_ny(b).hour * 60 + _bar_ny(b).minute < PM_END_MIN for b in bars)
            )
            if n_pm > 0:
                break
            notes.append(f"no pre-market bars for {target} (holiday?) - stepped back one weekday")
            target = _prev_weekday(target)
            cutoff = PM_END_MIN
        d_start = _et(target - timedelta(days=int(20 * 1.6) + 8), 0)
        d_end = _et(target, 0)
        daily = _fetch_chunks(
            syms,
            lambda c: fetch_bars_raw(c, d_start, d_end, "1Day", "sip", session),
            cfg.chunk_size,
            cfg.workers,
        )
        rows = compute_screen_rows(universe, pm, daily, target, cutoff)
        pool = qualifying_rows(rows, cfg)
        shares, mc_info = get_shares_outstanding([r["ticker"] for r in pool])
        kept, small, unknown = apply_market_cap_filter(pool, shares, cfg)
        cands, counts = select_candidates(kept, cfg)
        counts["passed_liquidity"] = len(apply_liquidity_filters(rows, cfg))
        counts["with_pm_data"] = len(rows)
        counts["qualified_before_mcap"] = len(pool)
        counts["excluded_market_cap_below_min"] = len(small)
        counts["excluded_market_cap_unknown"] = len(unknown)
        counts["passed_market_cap"] = len(kept)
        counts["universe"] = len(universe)
        counts["assets_total"] = len(assets)
        res.update(
            ok=True,
            session_date=target.isoformat(),
            data_through_ny=_hhmm(cutoff),
            live_premarket=bool(win["live_premarket"] and target == win["target_date"]),
            counts=counts,
            candidates=cands,
            notes=notes,
            market_cap=dict(
                mc_info,
                basis="shares outstanding x pre-market last price",
                min_market_cap=cfg.min_market_cap,
                excluded_below_min=[
                    {"ticker": e["ticker"], "market_cap": e["market_cap"], "gap_pct": e["gap_pct"]}
                    for e in sorted(small, key=lambda e: -screen_score(e, cfg))
                ],
                excluded_unknown=[e["ticker"] for e in unknown],
            ),
        )
        if win["live_premarket"] and target == win["target_date"]:
            notes.append(
                f"SIP is delayed 15 min on the free plan: pre-market data through {_hhmm(cutoff)} ET."
            )
    except Exception as exc:  # noqa: BLE001 - the screen must never break the scan
        msg = str(exc) if isinstance(exc, AlpacaError) else type(exc).__name__
        res["error"] = f"market-wide screen failed: {msg}"
    res["elapsed_sec"] = round(time.time() - t0, 2)
    return res
