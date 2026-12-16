"""Minimal FastAPI chart companion for TLC Pro Phase 1."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from tlc.config import EngineConfig
from tlc.data import DEFAULT_TICKERS, load_tickers
from tlc.engine import TLCEngine

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="TLC Pro Phase 1", version="1.0.0")
if STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

_cache: dict[str, pd.DataFrame] = {}


def _data(ticker: str) -> pd.DataFrame:
    t = ticker.upper()
    if t not in _cache:
        try:
            loaded = load_tickers([t], interval="5m", lookback_days=59)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        _cache.update(loaded)
    if t not in _cache:
        raise HTTPException(status_code=404, detail=f"No data for {t}")
    return _cache[t]


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = STATIC / "index.html"
    if html.exists():
        return HTMLResponse(html.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>TLC Pro Phase 1</h1><p>API up. Add app/static/index.html for UI.</p>")


@app.get("/api/tickers")
def tickers() -> dict:
    return {"tickers": list(DEFAULT_TICKERS)}


@app.get("/api/analyze/{ticker}")
def analyze(
    ticker: str,
    use_mtf: bool = Query(True),
    use_atr_expansion: bool = Query(True),
    use_tod_filter: bool = Query(True),
    options_mtf_boost: bool = Query(False),
) -> dict:
    df = _data(ticker)
    cfg = EngineConfig(
        use_mtf=use_mtf,
        use_atr_expansion=use_atr_expansion,
        use_tod_filter=use_tod_filter,
        options_mtf_boost=options_mtf_boost,
    )
    result = TLCEngine(cfg).run(df, ticker=ticker.upper())
    # Tail for chart payload
    tail = result.bars.tail(400).copy()
    sig = result.signals.reindex(tail.index)
    payload_bars = []
    for ts, row in tail.iterrows():
        s = sig.loc[ts]
        payload_bars.append(
            {
                "time": int(ts.timestamp()),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "ema20": _f(row.get("ema20")),
                "ema50": _f(row.get("ema50")),
                "vwap": _f(row.get("vwap")),
                "bull_break": bool(s["bull_break"]),
                "bear_break": bool(s["bear_break"]),
                "entry": bool(s["entry_signal"]),
                "state": str(s["state"]),
            }
        )
    return {"ticker": ticker.upper(), "summary": result.summary, "bars": payload_bars}


def _f(x) -> float | None:
    try:
        v = float(x)
        if pd.isna(v):
            return None
        return v
    except Exception:
        return None


@app.get("/reports/{name}")
def report_file(name: str):
    path = ROOT / "reports" / name
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path)
