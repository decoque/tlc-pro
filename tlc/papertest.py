"""
Paper-test: baseline TLC exits vs 15:45 ET flatten (research variant).

Does **not** change production EngineConfig defaults. Costs: $0.01/share each side.
Log: logs/papertest_1545.csv (idempotent on session_date + ticker + entry_time).

Usage:
  PYTHONPATH=. python3 -m tlc.papertest
  PYTHONPATH=. python3 -m tlc.papertest --date 2026-11-14
  PYTHONPATH=. python3 -m tlc.papertest --backfill 5
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tlc.backtest import Trade
from tlc.config import EngineConfig
from tlc.data import DEFAULT_TICKERS, load_tickers
from tlc.scan import load_watchlist

# Reuse research simulator so the 15:45 variant matches optimization findings
from research.simulator import SimParams, clear_engine_cache, simulate

LOG_COLUMNS = [
    "session_date",
    "ticker",
    "direction",
    "entry_time",
    "entry_price",
    "base_exit_time",
    "base_exit_price",
    "base_exit_reason",
    "base_r",
    "test_exit_time",
    "test_exit_price",
    "test_exit_reason",
    "test_r",
    "delta_r",
]

SLIP = 0.01
TIME_STOP_HHMM = 1545


def _trade_key(session_date: str, ticker: str, entry_time: pd.Timestamp) -> str:
    return f"{session_date}|{ticker}|{pd.Timestamp(entry_time).isoformat()}"


def _session_dates(df: pd.DataFrame) -> list[pd.Timestamp]:
    ny = df.index.tz_convert("America/New_York").normalize()
    return sorted(pd.Index(ny.unique()))


def _trades_on_date(trades: list[Trade], session_day: pd.Timestamp) -> list[Trade]:
    day = pd.Timestamp(session_day)
    if day.tzinfo is None:
        day = day.tz_localize("America/New_York")
    else:
        day = day.tz_convert("America/New_York")
    day = day.normalize()
    out = []
    for t in trades:
        et = pd.Timestamp(t.entry_time).tz_convert("America/New_York").normalize()
        if et == day:
            out.append(t)
    return out


def _pair_trades(
    base: list[Trade],
    test: list[Trade],
) -> list[tuple[Trade, Trade]]:
    """Match by entry_time + direction (same engine entries)."""
    test_map: dict[tuple, Trade] = {}
    for t in test:
        key = (pd.Timestamp(t.entry_time).isoformat(), t.direction)
        test_map[key] = t
    pairs = []
    for b in base:
        key = (pd.Timestamp(b.entry_time).isoformat(), b.direction)
        if key in test_map:
            pairs.append((b, test_map[key]))
    return pairs


def run_day_compare(
    data: dict[str, pd.DataFrame],
    session_day: pd.Timestamp,
    slip: float = SLIP,
) -> list[dict[str, Any]]:
    """Replay full history; keep trades entered on session_day; compare exits."""
    clear_engine_cache()
    base_params = SimParams(name="baseline", slip_per_share=slip, engine=EngineConfig())
    test_params = SimParams(
        name="flatten_1545",
        slip_per_share=slip,
        engine=EngineConfig(),
        time_stop_hhmm=TIME_STOP_HHMM,
    )

    day = pd.Timestamp(session_day)
    if day.tzinfo is None:
        day = day.tz_localize("America/New_York")
    session_date = day.tz_convert("America/New_York").date().isoformat()

    rows: list[dict[str, Any]] = []
    for ticker, df in data.items():
        base_res = simulate(df, ticker, base_params)
        test_res = simulate(df, ticker, test_params)
        base_day = _trades_on_date(base_res.trades, day)
        test_day = _trades_on_date(test_res.trades, day)
        for b, t in _pair_trades(base_day, test_day):
            rows.append(
                {
                    "session_date": session_date,
                    "ticker": ticker,
                    "direction": "long" if b.direction > 0 else "short",
                    "entry_time": pd.Timestamp(b.entry_time).isoformat(),
                    "entry_price": float(b.entry_price),
                    "base_exit_time": pd.Timestamp(b.exit_time).isoformat() if b.exit_time is not None else "",
                    "base_exit_price": float(b.exit_price) if b.exit_price is not None else np.nan,
                    "base_exit_reason": b.outcome,
                    "base_r": float(b.pnl_r),
                    "test_exit_time": pd.Timestamp(t.exit_time).isoformat() if t.exit_time is not None else "",
                    "test_exit_price": float(t.exit_price) if t.exit_price is not None else np.nan,
                    "test_exit_reason": t.outcome,
                    "test_r": float(t.pnl_r),
                    "delta_r": float(t.pnl_r - b.pnl_r),
                }
            )
    return rows


def load_log(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)
    df = pd.read_csv(path)
    for c in LOG_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df[LOG_COLUMNS]


def upsert_rows(path: Path, new_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Append rows; drop duplicates on session_date+ticker+entry_time (keep new)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_log(path)
    incoming = pd.DataFrame(new_rows, columns=LOG_COLUMNS) if new_rows else pd.DataFrame(columns=LOG_COLUMNS)
    if incoming.empty and existing.empty:
        incoming.to_csv(path, index=False)
        return incoming
    if incoming.empty:
        return existing
    combined = pd.concat([existing, incoming], ignore_index=True)
    combined = combined.drop_duplicates(subset=["session_date", "ticker", "entry_time"], keep="last")
    combined = combined.sort_values(["session_date", "ticker", "entry_time"]).reset_index(drop=True)
    combined.to_csv(path, index=False)
    return combined


def summarize(df: pd.DataFrame, label: str = "") -> dict[str, Any]:
    if df is None or df.empty:
        return {
            "label": label,
            "trades": 0,
            "base_avg_r": np.nan,
            "test_avg_r": np.nan,
            "base_total_r": 0.0,
            "test_total_r": 0.0,
            "delta_total_r": 0.0,
            "delta_avg_r": np.nan,
        }
    return {
        "label": label,
        "trades": int(len(df)),
        "base_avg_r": float(df["base_r"].mean()),
        "test_avg_r": float(df["test_r"].mean()),
        "base_total_r": float(df["base_r"].sum()),
        "test_total_r": float(df["test_r"].sum()),
        "delta_total_r": float(df["delta_r"].sum()),
        "delta_avg_r": float(df["delta_r"].mean()),
    }


def format_summary(daily: dict[str, Any], cum: dict[str, Any], session_date: str) -> str:
    lines = [
        f"=== Paper-test 15:45 flatten — {session_date} ===",
        f"Daily  trades={daily['trades']}  "
        f"base avg R={_fmt(daily['base_avg_r'])} total={_fmt(daily['base_total_r'])}  |  "
        f"test avg R={_fmt(daily['test_avg_r'])} total={_fmt(daily['test_total_r'])}  |  "
        f"Δ total R={_fmt(daily['delta_total_r'])}",
        f"Cum    trades={cum['trades']}  "
        f"base avg R={_fmt(cum['base_avg_r'])} total={_fmt(cum['base_total_r'])}  |  "
        f"test avg R={_fmt(cum['test_avg_r'])} total={_fmt(cum['test_total_r'])}  |  "
        f"Δ total R={_fmt(cum['delta_total_r'])} (test − base)",
        "(Costs: $0.01/share each side. Production defaults unchanged.)",
    ]
    return "\n".join(lines)


def _fmt(x: Any) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or not np.isfinite(x))):
        return "n/a"
    return f"{float(x):+.3f}"


def resolve_session_date(
    data: dict[str, pd.DataFrame],
    date_str: str | None,
) -> pd.Timestamp:
    ref = next(iter(data.values()))
    days = _session_dates(ref)
    if not days:
        raise RuntimeError("No session dates in data")
    if date_str:
        target = pd.Timestamp(date_str).tz_localize("America/New_York").normalize()
        if target not in set(days):
            # allow date without exact match message
            closest = min(days, key=lambda d: abs((d - target).days))
            if abs((closest - target).days) > 0:
                raise ValueError(
                    f"Date {date_str} not in data; available "
                    f"{days[0].date()} … {days[-1].date()}"
                )
            return closest
        return target
    return days[-1]


def last_n_sessions(data: dict[str, pd.DataFrame], n: int) -> list[pd.Timestamp]:
    ref = next(iter(data.values()))
    days = _session_dates(ref)
    return days[-n:] if n > 0 else days


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TLC paper-test: baseline vs 15:45 flatten")
    parser.add_argument("--date", default=None, help="Session date YYYY-MM-DD (default: latest)")
    parser.add_argument("--backfill", type=int, default=0, help="Also process last N sessions")
    parser.add_argument("--tickers", nargs="*", default=None)
    parser.add_argument("--watchlist", default=None)
    parser.add_argument("--log", default="logs/papertest_1545.csv")
    parser.add_argument("--slip", type=float, default=SLIP)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download 5m bars from Yahoo (overwrites data/cache). Needed for daily runs: "
        "without it the CSV cache is reused and new sessions never appear.",
    )
    args = parser.parse_args(argv)

    tickers = load_watchlist(args.tickers, args.watchlist)
    data = load_tickers(tickers, prefer_cache=not args.refresh)

    if args.backfill and args.backfill > 0:
        days = last_n_sessions(data, args.backfill)
    else:
        days = [resolve_session_date(data, args.date)]

    log_path = Path(args.log)
    all_new: list[dict[str, Any]] = []
    texts: list[str] = []

    for day in days:
        rows = run_day_compare(data, day, slip=args.slip)
        all_new.extend(rows)
        combined = upsert_rows(log_path, rows)
        session_date = day.tz_convert("America/New_York").date().isoformat()
        daily_df = combined[combined["session_date"] == session_date] if not combined.empty else combined
        daily = summarize(daily_df, session_date)
        cum = summarize(combined, "cumulative")
        texts.append(format_summary(daily, cum, session_date))

    # If backfill, also print overall once at end
    if len(days) > 1:
        combined = load_log(log_path)
        cum = summarize(combined, "cumulative")
        texts.append(
            "=== Backfill complete ===\n"
            f"Sessions: {', '.join(d.tz_convert('America/New_York').date().isoformat() for d in days)}\n"
            f"Log: {log_path}\n"
            f"Cumulative trades={cum['trades']}  "
            f"base total R={_fmt(cum['base_total_r'])}  test total R={_fmt(cum['test_total_r'])}  "
            f"Δ={_fmt(cum['delta_total_r'])}"
        )

    print("\n\n".join(texts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
