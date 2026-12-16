from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_TICKERS = ("SPY", "QQQ", "AAPL", "NVDA", "TSLA", "AMD", "META", "MSFT")


def load_csv(path: str | Path, tz: str = "America/New_York") -> pd.DataFrame:
    """
    Load OHLCV CSV. Accepts columns: datetime/timestamp/date + open/high/low/close/volume
    (case-insensitive). Index localized/converted to America/New_York then stored UTC.
    """
    path = Path(path)
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    time_col = next((c for c in ("datetime", "timestamp", "date", "time") if c in df.columns), None)
    if time_col is None:
        raise ValueError(f"{path}: need a datetime/timestamp/date column")
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    dt = pd.to_datetime(df[time_col], utc=False)
    if getattr(dt.dt, "tz", None) is None:
        dt = dt.dt.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
    else:
        dt = dt.dt.tz_convert(tz)
    out = df[required].copy()
    out.index = dt.dt.tz_convert("UTC")
    out.index.name = "datetime"
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out.astype(float)


def filter_regular_session(df: pd.DataFrame, tz: str = "America/New_York") -> pd.DataFrame:
    """Keep America/New_York regular session 09:30–16:00 (exclude 16:00 exact close bar optional)."""
    if df.empty:
        return df
    ny = df.index.tz_convert(tz)
    minutes = ny.hour * 60 + ny.minute
    # Include bars whose open is in [09:30, 16:00)
    mask = (minutes >= 9 * 60 + 30) & (minutes < 16 * 60)
    return df.loc[mask].copy()


def _normalize_yf(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.copy()
        raw.columns = [c[0] for c in raw.columns]
    raw = raw.rename(columns={c: str(c).lower() for c in raw.columns})
    cols = ["open", "high", "low", "close", "volume"]
    missing = [c for c in cols if c not in raw.columns]
    if missing:
        raise RuntimeError(f"{ticker}: missing columns {missing} in yfinance result")
    out = raw[cols].copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")
    out.index.name = "datetime"
    out = out.sort_index()
    return out[~out.index.duplicated(keep="last")].astype(float)


def fetch_yfinance(
    ticker: str,
    interval: str = "5m",
    lookback_days: int = 59,
    tz: str = "America/New_York",
    regular_session_only: bool = True,
    prepost: bool = False,
) -> pd.DataFrame:
    """
    Pull bars via yfinance.

    Note: Yahoo caps 5m history at ~60 calendar days. `lookback_days` defaults to 59.
    Set ``prepost=True`` to include pre/post-market bars on intraday intervals.
    """
    import yfinance as yf

    period = f"{int(lookback_days)}d"
    raw = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
        prepost=prepost,
    )
    out = _normalize_yf(raw, ticker)
    if regular_session_only and not prepost:
        out = filter_regular_session(out, tz=tz)
    elif regular_session_only and prepost:
        # Caller wants extended hours; do not strip to RTH
        pass
    return out


def fetch_daily(
    ticker: str,
    lookback_days: int = 120,
    tz: str = "America/New_York",
) -> pd.DataFrame:
    """Daily OHLCV via yfinance (period-based). Index in UTC."""
    import yfinance as yf

    period = f"{max(int(lookback_days), 5)}d"
    raw = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    out = _normalize_yf(raw, ticker)
    # Daily bars from Yahoo are often tz-naive midnight — treat as NY session dates
    if out.index.tz is None:
        out.index = out.index.tz_localize(tz).tz_convert("UTC")
    return out


def split_session_parts(
    df: pd.DataFrame,
    tz: str = "America/New_York",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split extended-hours intraday bars into pre-market / RTH / after-hours.
    Pre: [04:00, 09:30), RTH: [09:30, 16:00), AH: [16:00, 20:00].
    """
    if df.empty:
        empty = df.copy()
        return empty, empty, empty
    ny = df.index.tz_convert(tz)
    minutes = ny.hour * 60 + ny.minute
    pre = df.loc[(minutes >= 4 * 60) & (minutes < 9 * 60 + 30)]
    rth = df.loc[(minutes >= 9 * 60 + 30) & (minutes < 16 * 60)]
    ah = df.loc[(minutes >= 16 * 60) & (minutes < 20 * 60)]
    return pre.copy(), rth.copy(), ah.copy()


def load_tickers(
    tickers: list[str] | tuple[str, ...] | None = None,
    interval: str = "5m",
    lookback_days: int = 59,
    cache_dir: str | Path | None = None,
    prefer_cache: bool = True,
) -> dict[str, pd.DataFrame]:
    """Fetch (or cache) OHLCV for each ticker. Falls back to CSV cache on download failure."""
    tickers = tuple(tickers or DEFAULT_TICKERS)
    cache_path = Path(cache_dir) if cache_dir else Path("data/cache")
    cache_path.mkdir(parents=True, exist_ok=True)
    result: dict[str, pd.DataFrame] = {}
    errors: list[str] = []

    for t in tickers:
        csv_file = cache_path / f"{t}_{interval}.csv"
        df = None
        if prefer_cache and csv_file.exists():
            try:
                df = load_csv(csv_file)
                if interval.endswith("m") and len(df) > 0:
                    # Refresh if cache looks stale / tiny
                    pass
            except Exception:
                df = None
        if df is None or df.empty:
            try:
                df = fetch_yfinance(t, interval=interval, lookback_days=lookback_days)
                save = df.copy()
                save = save.copy()
                save.insert(0, "datetime", save.index.tz_convert("America/New_York").astype(str))
                save.to_csv(csv_file, index=False)
            except Exception as exc:  # noqa: BLE001
                if csv_file.exists():
                    df = load_csv(csv_file)
                else:
                    errors.append(f"{t}: {exc}")
                    continue
        result[t] = df

    if not result:
        raise RuntimeError("No ticker data loaded. Errors: " + "; ".join(errors))
    return result
